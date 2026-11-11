import numpy as np
import pandas as pd
import pytest

from qfraudscan.classical.decision_tree import train_tree, tree_to_rule
from qfraudscan.classical.evaluation import classification_metrics
from qfraudscan.classical.fraud_rules import (Condition, CountingPredicate, Rule, detect_fraud,
                                              quantize_rule, required_edges)
from qfraudscan.data.preprocessing import FeatureSpec, Quantizer, add_derived_features, sample_search_set
from qfraudscan.data.synthetic import generate_synthetic


@pytest.fixture(scope="module")
def pool():
    return add_derived_features(generate_synthetic(5000, 0.05, seed=7))


def test_detect_fraud_blueprint_example():
    # Blueprint §4.1 example record: ₹95,000 at 8 per hour.
    assert detect_fraud({"amount": 95000, "frequency": 8}) == 1
    assert detect_fraud({"amount": 50000, "frequency": 8}) == 0  # strict '>'
    assert detect_fraud({"amount": 95000, "frequency": 5}) == 0


def test_rule_matches_detect_fraud(pool):
    rule = Rule.conjunction([("amount", ">", 50000), ("frequency", ">", 5)])
    expected = [detect_fraud(r) for r in pool.to_dict("records")]
    assert rule.evaluate_frame(pool).tolist() == expected
    assert [rule.evaluate(r) for r in pool.head(200).to_dict("records")] == expected[:200]


def test_condition_rejects_unknown_operator():
    with pytest.raises(ValueError):
        Condition("amount", "=>", 1)


def test_dnf_or_semantics():
    rule = Rule(((Condition("a", ">", 5),), (Condition("b", "==", 1),)))
    assert rule.evaluate({"a": 6, "b": 0}) == 1
    assert rule.evaluate({"a": 0, "b": 1}) == 1
    assert rule.evaluate({"a": 0, "b": 0}) == 0
    assert str(Rule(())) == "FALSE"


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_quantized_rule_is_exactly_equivalent(pool, bits):
    """The quantization contract: the quantized rule on bins == the raw rule on raw values, row by row."""
    rule = Rule.conjunction([("amount", ">", 50000), ("drain_ratio", "<=", 0.9), ("frequency", ">", 2)])
    specs = {"amount": FeatureSpec("amount", bits), "drain_ratio": FeatureSpec("drain_ratio", bits),
             "frequency": FeatureSpec("frequency", 3, "integer")}
    q = Quantizer(specs).fit(pool, required_edges(rule))
    qrule = quantize_rule(rule, q)
    assert (qrule.evaluate_frame(q.transform(pool)) == rule.evaluate_frame(pool)).all()


def test_quantizer_rejects_unrepresentable_threshold(pool):
    specs = {"frequency": FeatureSpec("frequency", 3, "integer")}
    with pytest.raises(ValueError):
        Quantizer(specs).fit(pool, {"frequency": [7]})  # cap is 7: 'x > 7' cannot survive clipping
    specs = {"amount": FeatureSpec("amount", 1)}
    with pytest.raises(ValueError):
        Quantizer(specs).fit(pool, {"amount": [1.0, 2.0]})  # 1 bit = 1 edge


def test_continuous_feature_rejects_ge(pool):
    specs = {"amount": FeatureSpec("amount", 3)}
    rule = Rule.conjunction([("amount", ">=", 50000)])
    q = Quantizer(specs).fit(pool, required_edges(rule))
    with pytest.raises(ValueError):
        quantize_rule(rule, q)


def test_tree_rule_equals_sklearn_predict(pool):
    specs = {"amount": FeatureSpec("amount", 3), "drain_ratio": FeatureSpec("drain_ratio", 2),
             "is_transfer_type": FeatureSpec("is_transfer_type", 1, "integer"),
             "frequency": FeatureSpec("frequency", 3, "integer")}
    q = Quantizer(specs).fit(pool)
    X = q.transform(pool)
    clf = train_tree(X, pool["isFraud"], max_depth=3)
    rule = tree_to_rule(clf, list(specs))
    assert rule.exclusive
    assert (rule.evaluate_frame(X).to_numpy() == clf.predict(X)).all()


def test_counting_predicate_counts_each_call(pool):
    rule = Rule.conjunction([("amount", ">", 50000)])
    p = CountingPredicate(rule, pool.head(10))
    for i in range(10):
        p(i)
    p(3)
    assert p.calls == 11 and len(p) == 10


def test_sample_search_set_size_and_stratification(pool):
    s = sample_search_set(pool, 5, fraud_fraction=0.25, seed=1)
    assert len(s) == 32 and s["isFraud"].sum() == 8
    with pytest.raises(ValueError):
        sample_search_set(pool.head(10), 4)


def test_classification_metrics():
    m = classification_metrics([1, 1, 0, 0, 1], [1, 0, 0, 1, 1])
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 1)
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)
    assert m["fpr"] == pytest.approx(0.5)
