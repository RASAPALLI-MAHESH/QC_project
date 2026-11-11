"""YAML experiment configuration."""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULTS = {
    "name": "experiment",
    "seed": 42,
    "data": {"source": "synthetic", "pool_size": 20000, "fraud_rate": 0.05,
             "path": "data/raw/paysim.csv", "fraud_fraction": None},
    "search_set": {"n_index": 4, "fraud_fraction": 0.2},
    "features": {},
    "oracle": {"type": "rule"},
    "search": {"mode": "find_all", "max_oracle_calls_factor": 9.0, "shots": 2048, "trials": 20,
               "find_all_trials": 3, "max_find_all_M": None},
    "verify_oracle": True,
    "ml_baselines": False,
    "results_dir": "results",
    "sweep": None,
}

# Blueprint §5 worked example: 8 transactions, T3/T5/T7 suspicious (Stage 1 prototype).
DEMO_CONFIG = {
    "name": "stage1_demo",
    "search_set": {"n_index": 3, "fraud_fraction": 0.375},
    "oracle": {"type": "index", "marked": [2, 4, 6]},
    "search": {"trials": 20, "shots": 4096},
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path | dict) -> dict:
    raw = path if isinstance(path, dict) else yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return _merge(DEFAULTS, raw or {})
