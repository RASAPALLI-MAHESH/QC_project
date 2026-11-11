import numpy as np
import pandas as pd
import pytest

from qfraudscan.classical.fraud_rules import Condition, Rule
from qfraudscan.quantum.oracle import FeatureRuleOracle, IndexListOracle
from helpers import oracle_matches


def _random_tables(n, bits, seed):
    rng = np.random.default_rng(seed)
    return {f: rng.integers(0, 2 ** b, size=2 ** n) for f, b in bits.items()}


def _truth(rule, tables, N):
    df = pd.DataFrame(tables)
    return np.array([rule.evaluate(df.iloc[i]) for i in range(N)])


def test_index_list_oracle_blueprint_example():
    marked = [2, 4, 6]  # T3, T5, T7
    o = IndexListOracle(3, marked)
    truth = np.isin(np.arange(8), marked)
    assert oracle_matches(o, truth)
    assert oracle_matches(o, truth, exclude=[4])


@pytest.mark.parametrize("seed", range(4))
def test_conjunction_rule_oracle_exact(seed):
    bits = {"amount": 4, "frequency": 3}
    n = 4
    tables = _random_tables(n, bits, seed)
    rule = Rule.conjunction([("amount", ">", 9), ("frequency", ">", 4)])
    o = FeatureRuleOracle(n, tables, bits, rule)
    assert oracle_matches(o, _truth(rule, tables, 2 ** n))


@pytest.mark.parametrize("op", [">", ">=", "<", "<=", "==", "!="])
def test_every_operator(op):
    bits = {"a": 3, "b": 2}
    n = 3
    tables = _random_tables(n, bits, 11)
    rule = Rule.conjunction([("a", op, 3), ("b", "<=", 2)])
    o = FeatureRuleOracle(n, tables, bits, rule)
    assert oracle_matches(o, _truth(rule, tables, 8))


def test_non_exclusive_or_rule():
    bits = {"a": 3, "b": 3}
    n = 4
    tables = _random_tables(n, bits, 5)
    rule = Rule(((Condition("a", ">", 5),), (Condition("b", "<=", 1), Condition("a", ">", 1))),
                exclusive=False)
    o = FeatureRuleOracle(n, tables, bits, rule)
    assert o.needs_term_flags
    truth = _truth(rule, tables, 16)
    assert oracle_matches(o, truth)
    first = int(np.flatnonzero(truth)[0])
    assert oracle_matches(o, truth, exclude=[first])


def test_constant_and_contradictory_rules():
    bits = {"a": 2}
    tables = {"a": np.array([0, 1, 2, 3])}
    always = Rule.conjunction([("a", ">=", 0)])
    never = Rule.conjunction([("a", ">", 3)])
    contra = Rule.conjunction([("a", ">", 1), ("a", "<=", 1)])
    assert oracle_matches(FeatureRuleOracle(2, tables, bits, always), np.ones(4))
    assert oracle_matches(FeatureRuleOracle(2, tables, bits, never), np.zeros(4))
    assert oracle_matches(FeatureRuleOracle(2, tables, bits, contra), np.zeros(4))


def test_builder_never_evaluates_predicate(monkeypatch):
    """Honesty guard: building the oracle must not call the classical predicate."""
    calls = {"n": 0}
    orig_eval, orig_frame = Rule.evaluate, Rule.evaluate_frame

    def spy(self, *a, **k):
        calls["n"] += 1
        return orig_eval(self, *a, **k)

    def spy_frame(self, *a, **k):
        calls["n"] += 1
        return orig_frame(self, *a, **k)

    monkeypatch.setattr(Rule, "evaluate", spy)
    monkeypatch.setattr(Rule, "evaluate_frame", spy_frame)
    bits = {"amount": 4, "frequency": 3}
    tables = _random_tables(5, bits, 0)
    rule = Rule.conjunction([("amount", ">", 9), ("frequency", ">", 4)])
    FeatureRuleOracle(5, tables, bits, rule).build()
    assert calls["n"] == 0


def test_streaming_layout_uses_widest_feature_only():
    bits = {"a": 4, "b": 3, "c": 1}
    tables = _random_tables(3, bits, 1)
    rule = Rule.conjunction([("a", ">", 3), ("b", ">", 2), ("c", "==", 1)])
    o = FeatureRuleOracle(3, tables, bits, rule)
    regs = o.describe()["registers"]
    assert regs["data"] == 4
    assert regs["cond"] == 3
