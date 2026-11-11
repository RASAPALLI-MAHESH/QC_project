"""Cleaning, derived features, quantization and search-subset sampling.

Quantization contract (this keeps oracle ≡ reference exact):

* ``integer`` features keep their integer values, clipped to ``[0, 2**bits - 1]``.
  A rule threshold ``t`` must be below the cap, so clipping cannot change the
  outcome of ``>``, ``<=`` or ``==``.
* ``continuous`` features map to ``q(v) = #{edges e : e < v}``. Every raw
  rule threshold is inserted as an edge, so ``v > t`` holds exactly when
  ``q(v) > index(t)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

FRAUD_PRONE_TYPES = ("TRANSFER", "CASH_OUT")


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the data and add model-ready derived columns."""
    df = df.copy()
    num_cols = [c for c in ["amount", "oldbalanceOrg", "newbalanceOrig",
                            "oldbalanceDest", "newbalanceDest"] if c in df]
    df[num_cols] = df[num_cols].fillna(0.0)
    df = df.dropna(subset=["type"]).reset_index(drop=True)
    df["is_transfer_type"] = df["type"].isin(FRAUD_PRONE_TYPES).astype(int)
    old = df["oldbalanceOrg"].to_numpy(dtype=float)
    new = df["newbalanceOrig"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        drain = np.where(old > 0, (old - new) / old, 0.0)
    df["drain_ratio"] = np.clip(drain, 0.0, 1.0)
    df["balance_error"] = (df["oldbalanceOrg"] - df["amount"] - df["newbalanceOrig"]).abs()
    return df


@dataclass
class FeatureSpec:
    name: str
    bits: int
    kind: str = "continuous"  # 'continuous' | 'integer'

    @property
    def cap(self) -> int:
        return 2 ** self.bits - 1


@dataclass
class Quantizer:
    specs: dict[str, FeatureSpec]
    edges: dict[str, np.ndarray] = field(default_factory=dict)

    def fit(self, df: pd.DataFrame, required_edges: dict[str, list[float]] | None = None,
            method: str = "quantile") -> "Quantizer":
        required_edges = required_edges or {}
        for name, spec in self.specs.items():
            req = sorted(set(float(t) for t in required_edges.get(name, [])))
            if spec.kind == "integer":
                for t in req:
                    if not 0 <= t < spec.cap:
                        raise ValueError(f"threshold {t} on integer feature {name!r} must be in "
                                         f"[0, {spec.cap}) for {spec.bits} bits")
                continue
            if spec.kind != "continuous":
                raise ValueError(f"unknown feature kind {spec.kind!r}")
            n_edges = spec.cap  # 2**bits bins -> 2**bits - 1 edges
            if len(req) > n_edges:
                raise ValueError(f"{name!r}: {len(req)} thresholds need more than {spec.bits} bits")
            values = df[name].to_numpy(dtype=float)
            n_free = n_edges - len(req)
            if n_free > 0:
                qs = np.linspace(0, 1, n_free + 2)[1:-1]
                free = (np.quantile(values, qs) if method == "quantile"
                        else np.linspace(values.min(), values.max(), n_free + 2)[1:-1])
            else:
                free = np.array([])
            edges = np.unique(np.concatenate([free, req]).astype(float))
            # Rounding can create near-duplicates; keep required edges exact.
            self.edges[name] = edges
        return self

    def transform_values(self, name: str, values) -> np.ndarray:
        spec = self.specs[name]
        values = np.asarray(values)
        if spec.kind == "integer":
            return np.clip(np.round(values.astype(float)), 0, spec.cap).astype(int)
        return np.searchsorted(self.edges[name], values.astype(float), side="left").astype(int)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({n: self.transform_values(n, df[n]) for n in self.specs}, index=df.index)

    def threshold_to_bin(self, name: str, threshold: float) -> int:
        """Index j such that raw ``v > threshold`` holds exactly when ``q(v) > j``."""
        spec = self.specs[name]
        if spec.kind == "integer":
            return int(threshold)
        edges = self.edges[name]
        hits = np.where(np.isclose(edges, threshold, rtol=0, atol=1e-12))[0]
        if len(hits) == 0:
            raise ValueError(f"threshold {threshold} is not a quantizer edge for {name!r}; "
                             "pass it via required_edges when fitting")
        return int(hits[0])


def sample_search_set(df: pd.DataFrame, n_index: int, fraud_fraction: float | None = None,
                      seed: int = 42, label_col: str = "isFraud") -> pd.DataFrame:
    """Draw exactly N = 2**n_index records for the quantum search space.

    Stratifies on the *dataset label* only (an experiment-design knob). The
    fraud *predicate* is never evaluated here.
    """
    n = 2 ** n_index
    if len(df) < n:
        raise ValueError(f"pool has {len(df)} rows, need {n}")
    if fraud_fraction is None:
        out = df.sample(n=n, random_state=seed)
    else:
        n_f = int(round(n * fraud_fraction))
        fraud, legit = df[df[label_col] == 1], df[df[label_col] == 0]
        n_f = min(n_f, len(fraud))
        out = pd.concat([fraud.sample(n=n_f, random_state=seed),
                         legit.sample(n=n - n_f, random_state=seed)])
        out = out.sample(frac=1.0, random_state=seed)
    return out.reset_index(drop=True)
