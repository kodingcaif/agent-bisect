"""Find the minimal set of changes that turns passing behaviour into failing behaviour."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from . import wire
from .checks import Check, signature
from .stats import ddmin, fisher_greater
from .trace import Trace


@dataclass
class Report:
    verdict: str
    summary: str
    culprits: list = field(default_factory=list)
    rates: dict = field(default_factory=dict)
    p_values: dict = field(default_factory=dict)
    changes: list = field(default_factory=list)
    model_calls: int = 0
    notes: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)

    def render(self) -> str:
        lines = [f"VERDICT: {self.verdict}", self.summary]
        if self.culprits:
            lines += ["", "Culprit change(s):"] + [f"  * {c}" for c in self.culprits]
        if self.rates:
            lines += ["", "Failure rates:"] + [f"  {k:<34}{v}" for k, v in self.rates.items()]
        if self.p_values:
            lines += ["", "Fisher exact p:"] + [f"  {k:<34}{v:.4f}" for k, v in
                                                self.p_values.items()]
        if self.changes:
            lines += ["", f"Changes considered ({len(self.changes)}):"]
            lines += [f"  - {c}" for c in self.changes]
        lines += [f"\nNote: {n}" for n in self.notes]
        lines += ["", f"Model calls made: {self.model_calls}"]
        return "\n".join(lines)


def first_divergence(good: Trace, bad: Trace, match_args: bool = False) -> int | None:
    """1-based model step where the two runs first ask for different tools."""
    for i, (a, b) in enumerate(zip(good.model_events, bad.model_events), 1):
        if signature(wire.parsed(a)["calls"], match_args) != \
                signature(wire.parsed(b)["calls"], match_args):
            return i
    return None


def bisect(delta, runner, samples: int = 10, alpha: float = 0.05, log=lambda s: None) -> Report:
    every = {c.id for c in delta.changes}
    labels = [str(c) for c in delta.changes]
    cache: dict[frozenset, list[bool]] = {}

    def measure(selected: set[str], n: int = samples) -> tuple[int, int]:
        have = cache.setdefault(frozenset(selected), [])
        if len(have) < n:
            have.extend(runner.sample(set(selected), n - len(have)))
        return sum(have), len(have)

    def rate(pair) -> str:
        return f"{pair[0]}/{pair[1]}"

    def report(verdict, summary, **kw) -> Report:
        blocked = getattr(runner, "blocked_trials", 0)
        if blocked:
            kw.setdefault("notes", []).append(
                f"{blocked} of {runner.trials} trials asked for a tool call with no recorded "
                "result, which was not executed. That can itself make a trial fail; "
                "check the verdict against these calls (--tools stub changes how they behave).")
        return Report(verdict, summary, changes=labels, model_calls=runner.calls, **kw)

    log(f"baseline: good configuration x{samples}")
    good = measure(set())
    log(f"  failed {rate(good)}")
    if not every:
        rates = {"good configuration": rate(good)}
        if good[0] == 0:
            return report("NOT_REPRODUCED", "The two runs have identical captured settings and the "
                          "good configuration never failed in sampling. Suspect a rare random "
                          "failure, or something outside the trace.", rates=rates)
        return report("FLAKY", "Nothing captured changed, yet the good configuration already "
                      "fails some of the time: this is randomness.", rates=rates)

    log(f"baseline: bad configuration x{samples}")
    bad = measure(every)
    log(f"  failed {rate(bad)}")
    rates = {"good configuration": rate(good), "bad configuration (all changes)": rate(bad)}
    p = fisher_greater(good[0], good[1], bad[0], bad[1])
    if p >= alpha:
        if good[0] and bad[0]:
            verdict, why = "FLAKY", ("Both configurations fail at rates that cannot be told apart. "
                                     "The failure is mostly randomness, not one of these changes.")
        elif not good[0] and not bad[0]:
            verdict, why = "NOT_REPRODUCED", (
                "Neither configuration failed. The bad run was a rare event, or its cause is "
                "outside the trace (agent code, provider-side change, environment).")
        else:
            verdict, why = "INCONCLUSIVE", "The difference is not significant. Raise --samples."
        return report(verdict, why, rates=rates, p_values={"bad vs good": p})

    # A candidate reproduces if it is nearer the bad rate than the good rate.
    threshold = (good[0] / good[1] + bad[0] / bad[1]) / 2

    def reproduces(subset) -> bool:
        ids = {c.id for c in subset}
        fails, n = measure(ids)
        log(f"  try {sorted(ids)}: failed {fails}/{n}")
        return fails / n > threshold

    minimal = ddmin(list(delta.changes), reproduces)
    ids = {c.id for c in minimal}

    # Confirm on fresh samples: the search picks winners, so its own counts are biased.
    log("confirming with fresh samples")
    n = samples * 2
    added = runner.sample(ids, n)
    removed = runner.sample(every - ids, n)
    base = runner.sample(set(), n)
    a, r, g = sum(added), sum(removed), sum(base)
    p_add = fisher_greater(g, n, a, n)
    p_remove = fisher_greater(r, n, bad[0], bad[1])
    rates.update({"confirm: good": f"{g}/{n}", "confirm: good + culprit": f"{a}/{n}",
                  "confirm: bad - culprit": f"{r}/{n}"})
    pvals = {"culprit added vs good": p_add, "bad vs culprit removed": p_remove}
    culprits = [str(c) for c in minimal]
    notes = []
    if p_add >= alpha:
        return report("INCONCLUSIVE", "A candidate was found but did not hold up on fresh samples. "
                      "Raise --samples.", culprits=culprits, rates=rates, p_values=pvals)
    if p_remove >= alpha:
        notes.append("Removing the culprit from the bad configuration did not clearly fix it, so "
                     "another change may cause the same failure on its own.")
    if a / n <= threshold:
        notes.append("The culprit only partly reproduces the bad failure rate; "
                     "other changes or randomness contribute.")
    noun = "one change" if len(minimal) == 1 else f"{len(minimal)} changes acting together"
    return report("FOUND", f"Adding {noun} to the good configuration reproduces the failure.",
                  culprits=culprits, rates=rates, p_values=pvals, notes=notes)
