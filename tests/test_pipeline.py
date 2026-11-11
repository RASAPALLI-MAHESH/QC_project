"""End-to-end checks of the pipeline, the comparison and the CLI (small instances only)."""

import json

import numpy as np
import pytest

from qfraudscan.config import DEMO_CONFIG, load_config
from qfraudscan.main import main
from qfraudscan.pipeline import prepare, run_experiment, run_sweep
from qfraudscan.quantum.oracle import FeatureRuleOracle, IndexListOracle
from qfraudscan.quantum.verification import verify_oracle

SMALL_RULE = {
    "name": "t_rule", "seed": 3,
    "data": {"source": "synthetic", "pool_size": 3000, "fraud_rate": 0.05},
    "search_set": {"n_index": 3, "fraud_fraction": 0.5},
    "oracle": {"type": "rule", "conditions": [["amount", ">", 50000], ["frequency", ">", 5]]},
    "search": {"trials": 5, "find_all_trials": 1, "shots": 256},
}


@pytest.fixture(scope="module")
def rule_result():
    return run_experiment(SMALL_RULE, out_dir=None)


def test_pipeline_finds_exactly_the_predicate_set(rule_result):
    r = rule_result
    truth = set(np.flatnonzero(r["_candidates"]["predicate"].to_numpy()).tolist())
    assert r["verification"]["matches"] is True
    assert set(r["find_all"]["found"]) == truth  # every finding verified, none missed
    assert r["detection"]["false_findings"] == []
    assert r["M"] == len(truth)


def test_search_never_uses_more_verifications_than_reported(rule_result):
    fa = rule_result["find_all"]
    assert fa["verification_predicate_calls"] == fa["verifications"]


def test_comparison_shape(rule_result):
    cmp = rule_result["comparison"]
    assert cmp["find_all"]["classical_queries"] == rule_result["N"]
    assert cmp["gates"]["cx_per_grover_iteration"] == cmp["gates"]["oracle_cx"] + cmp["gates"]["diffuser_cx"]
    assert 0.0 <= cmp["gates"]["data_loading_share_of_oracle"] <= 1.0
    assert any("not evidence of a hardware speedup" in v for v in cmp["verdict"])


def test_oracle_builder_receives_no_marked_list():
    prep = prepare(SMALL_RULE)
    assert isinstance(prep.oracle, FeatureRuleOracle)
    assert not hasattr(prep.oracle, "marked")


def test_verify_oracle_detects_a_wrong_truth():
    o = IndexListOracle(3, [1, 5])
    truth = np.zeros(8, dtype=int)
    truth[[1, 5]] = 1
    assert verify_oracle(o, truth)["matches"]
    truth[2] = 1
    bad = verify_oracle(o, truth)
    assert not bad["matches"] and bad["phase_mismatches"] == [2]


def test_tree_pipeline_reference_is_independent_of_compiler():
    cfg = {**SMALL_RULE, "name": "t_tree", "oracle": {"type": "tree", "tree": {"max_depth": 2}},
           "features": {"amount": {"bits": 2}, "is_transfer_type": {"bits": 1, "kind": "integer"}}}
    r = run_experiment(cfg, out_dir=None)
    assert r["verification"]["matches"] is True  # compiled oracle == sklearn predict on every index


def test_unknown_feature_is_reported():
    cfg = {**SMALL_RULE, "oracle": {"type": "rule", "conditions": [["velocity", ">", 1]]}}
    with pytest.raises(ValueError, match="velocity"):
        prepare(cfg)


def test_cli_demo_writes_report(tmp_path):
    assert main(["demo", "--out", str(tmp_path)]) == 0
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert sorted(summary["find_all"]["found"]) == [2, 4, 6]  # T3, T5, T7
    assert summary["known_M_analysis"]["k_opt"] == 1
    for f in ["report.md", "candidates.csv", "measurement_histogram.png",
              "success_vs_iterations.png", "cost_breakdown.png"]:
        assert (tmp_path / f).exists(), f


def test_demo_config_is_the_blueprint_example():
    cfg = load_config(DEMO_CONFIG)
    assert cfg["oracle"]["marked"] == [2, 4, 6] and cfg["search_set"]["n_index"] == 3


def test_sweep_small(tmp_path):
    cfg = {**SMALL_RULE, "name": "t_sweep", "verify_oracle": True,
           "sweep": {"n_index": [3, 4], "fraud_fraction": [0.5]}}
    df = run_sweep(cfg, out_dir=tmp_path)
    assert list(df["N"]) == [8, 16]
    assert df["oracle_verified"].all()
    assert (df["find_all_recall"] == 1.0).all()
    assert (tmp_path / "sweep.csv").exists() and (tmp_path / "sweep_report.md").exists()
