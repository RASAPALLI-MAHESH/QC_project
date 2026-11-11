"""Classical fraud predicates: the reference specification for the oracle.

A ``Rule`` is a disjunction of conjunctions (DNF) of threshold ``Condition``s.
A single blueprint rule such as ``amount > 50000 AND frequency > 5`` is a DNF
with one term. Decision trees compile to DNFs whose terms are mutually
exclusive (one per fraud leaf).

The *classical* evaluation here deliberately uses the original operators.
The quantum compiler (``quantum.oracle``) normalises them separately, so the
two implementations are independent and checking one against the other means
something.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Sequence

import pandas as pd

OPS: dict[str, Callable] = {
    ">": operator.gt, ">=": operator.ge, "<": operator.lt,
    "<=": operator.le, "==": operator.eq, "!=": operator.ne,
}


@dataclass(frozen=True)
class Condition:
    feature: str
    op: str
    value: float

    def __post_init__(self):
        if self.op not in OPS:
            raise ValueError(f"unsupported operator {self.op!r}")

    def holds(self, v) -> bool:
        return bool(OPS[self.op](v, self.value))

    def __str__(self) -> str:
        return f"{self.feature} {self.op} {self.value:g}"


@dataclass(frozen=True)
class Rule:
    terms: tuple[tuple[Condition, ...], ...]
    exclusive: bool = False  # True when at most one term can hold for any record (trees)
    name: str = "rule"

    @classmethod
    def conjunction(cls, conditions: Iterable[Condition | Sequence], name: str = "rule") -> "Rule":
        conds = tuple(c if isinstance(c, Condition) else Condition(c[0], c[1], float(c[2]))
                      for c in conditions)
        return cls((conds,), exclusive=True, name=name)

    @property
    def features(self) -> list[str]:
        seen: dict[str, None] = {}
        for term in self.terms:
            for c in term:
                seen.setdefault(c.feature, None)
        return list(seen)

    def evaluate(self, record: Mapping) -> int:
        return int(any(all(c.holds(record[c.feature]) for c in term) for term in self.terms))

    def evaluate_frame(self, df: pd.DataFrame) -> pd.Series:
        mask = pd.Series(False, index=df.index)
        for term in self.terms:
            t = pd.Series(True, index=df.index)
            for c in term:
                t &= OPS[c.op](df[c.feature], c.value)
            mask |= t
        return mask.astype(int)

    def map_thresholds(self, fn: Callable[[Condition], Condition], name: str | None = None) -> "Rule":
        return Rule(tuple(tuple(fn(c) for c in term) for term in self.terms),
                    self.exclusive, name or self.name)

    def __str__(self) -> str:
        return " OR ".join("(" + " AND ".join(map(str, t)) + ")" for t in self.terms) or "FALSE"


def quantize_rule(rule: Rule, quantizer) -> Rule:
    """Express a raw-unit rule in quantized integers, keeping it exactly equivalent.

    For continuous features only ``>`` and ``<=`` can be expressed exactly (the
    threshold becomes a bin edge). Integer features also accept ``>=``, ``<``,
    ``==`` and ``!=``.
    """
    def convert(c: Condition) -> Condition:
        spec = quantizer.specs[c.feature]
        if spec.kind == "integer":
            v = c.value
            if v != int(v):
                raise ValueError(f"{c}: integer feature needs an integer threshold")
            return Condition(c.feature, c.op, float(int(v)))
        if c.op not in (">", "<="):
            raise ValueError(f"{c}: continuous features support only '>' and '<='")
        return Condition(c.feature, c.op, float(quantizer.threshold_to_bin(c.feature, c.value)))
    return rule.map_thresholds(convert, name=rule.name + "_q")


def required_edges(rule: Rule) -> dict[str, list[float]]:
    """Raw thresholds per feature. Continuous features use them as bin edges;
    integer features only range-check them."""
    out: dict[str, list[float]] = {}
    for term in rule.terms:
        for c in term:
            out.setdefault(c.feature, []).append(c.value)
    return out


def detect_fraud(transaction: Mapping) -> int:
    """The blueprint's initial reference rule (§4.2), in raw units."""
    return int(transaction["amount"] > 50000 and transaction["frequency"] > 5)


class CountingPredicate:
    """Wraps a rule over a fixed record table and counts each classical evaluation.

    Used for (a) the classical unstructured-search baseline, (b) classical
    verification of quantum candidates, and (c) the "oracle builder never
    evaluates the predicate" honesty test.
    """

    def __init__(self, rule: Rule, records: pd.DataFrame):
        self.rule = rule
        self._records = records.to_dict("records")
        self.calls = 0

    def __call__(self, index: int) -> int:
        self.calls += 1
        return self.rule.evaluate(self._records[index])

    def __len__(self) -> int:
        return len(self._records)
