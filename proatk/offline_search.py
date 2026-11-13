from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import random


@dataclass
class Counts:
    n: int = 4
    evaluated: int = 0
    fidelity: int = 0
    attachment: int = 0
    joint: int = 0

    def __post_init__(self):
        values = (self.n, self.evaluated, self.fidelity, self.attachment, self.joint)
        if any(type(value) is not int for value in values) or self.n < 1:
            raise ValueError("rollout counts must be integers and n must be positive")
        if not (0 <= self.joint <= min(self.fidelity, self.attachment)
                <= max(self.fidelity, self.attachment) <= self.evaluated <= self.n):
            raise ValueError("inconsistent rollout counts")
        if self.fidelity + self.attachment - self.joint > self.evaluated:
            raise ValueError("inconsistent joint counts")

    def add(self, tf: int, ta: int) -> None:
        if type(tf) is not int or type(ta) is not int or tf not in (0, 1) or ta not in (0, 1):
            raise ValueError("TF and TA must be binary integers")
        if self.evaluated == self.n:
            raise ValueError("rollout budget exhausted")
        self.evaluated += 1
        self.fidelity += tf
        self.attachment += ta
        self.joint += tf * ta

    @property
    def remaining(self) -> int:
        return self.n - self.evaluated

    def score(self) -> tuple[Fraction, Fraction]:
        if self.remaining:
            raise ValueError("an empirical Pareto point requires all n rollouts")
        return Fraction(self.fidelity, self.n), Fraction(self.joint, max(1, self.fidelity))

    def optimistic_score(self) -> tuple[Fraction, Fraction]:
        # Joint success on every remaining rollout attains both upper bounds.
        f = self.fidelity + self.remaining
        return Fraction(f, self.n), Fraction(self.joint + self.remaining, max(1, f))

    def as_dict(self) -> dict:
        f, j, r = self.fidelity, self.joint, self.remaining
        return {
            "n": self.n, "rollouts_evaluated": self.evaluated,
            "tf_successes": f, "ta_successes": self.attachment, "joint_successes": j,
            "joint_success_lower_bound": j / self.n,
            "joint_success_upper_bound": (j + r) / self.n,
            "pareto_score": [float(x) for x in self.score()] if r == 0 else None,
            "optimistic_pareto_score": [float(x) for x in self.optimistic_score()],
            "fully_evaluated": r == 0,
        }


def counts_from(record: dict) -> Counts:
    value = record["rollout_summary"]
    return Counts(value["n"], value["rollouts_evaluated"], value["tf_successes"],
                  value["ta_successes"], value["joint_successes"])


def required_successes(n: int, threshold: float) -> int:
    tau = Fraction(str(threshold))
    if not 0 < tau <= 1:
        raise ValueError("success threshold must lie in (0, 1]")
    return math.ceil(n * tau)


def dominates(left: tuple, right: tuple) -> bool:
    return all(a >= b for a, b in zip(left, right)) and any(a > b for a, b in zip(left, right))


def complete_candidates(records: list[dict]) -> list[dict]:
    return [row for row in records if row["status"] in ("evaluated", "accepted")
            and row.get("rollout_summary", {}).get("fully_evaluated") is True]


def frontier(records: list[dict]) -> list[dict]:
    complete = complete_candidates(records)
    return [row for row in complete
            if not any(dominates(counts_from(other).score(), counts_from(row).score())
                       for other in complete if other["candidate_id"] != row["candidate_id"])]


def pruning_witness(counts: Counts, records: list[dict], threshold: float) -> str | None:
    """C.3 requires both unattainable acceptance and strict optimistic dominance."""
    if not counts.remaining or counts.joint + counts.remaining >= required_successes(counts.n, threshold):
        return None
    upper = counts.optimistic_score()
    for other in complete_candidates(records):
        if dominates(counts_from(other).score(), upper):
            return other["candidate_id"]
    return None


def select_operator(parent: dict, donor_pool: list[dict], threshold: float,
                    rng: random.Random) -> tuple[str, dict | None, str | None]:
    """Section 4.2. A positive TA with TF=0 still rules out REBUILD."""
    counts = counts_from(parent)
    if counts.fidelity == 0 and counts.attachment == 0:
        return "REBUILD", None, None
    q = counts.score()
    deficient = [i for i, value in enumerate(q) if value < Fraction(str(threshold))]
    if len(deficient) == 1:
        axis = deficient[0]
        donors = [row for row in complete_candidates(donor_pool)
                  if row["candidate_id"] != parent["candidate_id"]
                  and counts_from(row).score()[axis] > q[axis]]
        if donors:
            return "RECOMBINE", rng.choice(donors), ("TF" if axis == 0 else "TA")
    return "REFINE", None, None
