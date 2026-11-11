"""Dataset loading: real PaySim CSV (if present) or the synthetic generator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .synthetic import generate_synthetic

PAYSIM_COLUMNS = [
    "step", "type", "amount", "oldbalanceOrg", "newbalanceOrig",
    "oldbalanceDest", "newbalanceDest", "isFraud",
]


def load_paysim(path: str | Path, pool_size: int | None = 50_000, seed: int = 42,
                fraud_fraction: float | None = None, chunksize: int = 500_000) -> pd.DataFrame:
    """Read the needed PaySim columns in chunks and keep a random pool.

    The full CSV has about 6.3M rows. Each chunk is sampled down, so memory
    use stays bounded. ``fraud_fraction`` (optional) over-samples fraud rows
    in the pool, because PaySim is about 0.13% fraud.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"PaySim CSV not found at {path}. Download it from Kaggle "
            "(ealaxi/paysim1) into data/raw/, or set data.source: synthetic."
        )
    rng = np.random.default_rng(seed)
    fraud_parts, legit_parts = [], []
    for chunk in pd.read_csv(path, usecols=PAYSIM_COLUMNS, chunksize=chunksize):
        fraud_parts.append(chunk[chunk.isFraud == 1])
        legit = chunk[chunk.isFraud == 0]
        if pool_size is not None:
            keep = min(len(legit), pool_size)
            legit = legit.sample(n=keep, random_state=int(rng.integers(2**31)))
        legit_parts.append(legit)
    fraud = pd.concat(fraud_parts, ignore_index=True)
    legit = pd.concat(legit_parts, ignore_index=True)
    if pool_size is None:
        return pd.concat([fraud, legit], ignore_index=True)
    n_fraud = int(round(pool_size * fraud_fraction)) if fraud_fraction is not None else \
        int(round(pool_size * len(fraud) / max(len(fraud) + len(legit), 1)))
    n_fraud = min(n_fraud, len(fraud))
    pool = pd.concat(
        [fraud.sample(n=n_fraud, random_state=seed),
         legit.sample(n=min(pool_size - n_fraud, len(legit)), random_state=seed)],
        ignore_index=True,
    )
    return pool.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def load_dataset(data_cfg: dict, seed: int = 42) -> pd.DataFrame:
    """Load the transaction pool described by the ``data`` config section."""
    source = data_cfg.get("source", "synthetic")
    pool_size = int(data_cfg.get("pool_size", 20_000))
    if source == "synthetic":
        return generate_synthetic(pool_size, float(data_cfg.get("fraud_rate", 0.05)), seed)
    if source == "paysim":
        return load_paysim(data_cfg.get("path", "data/raw/paysim.csv"), pool_size, seed,
                           data_cfg.get("fraud_fraction"))
    raise ValueError(f"Unknown data source {source!r} (expected 'synthetic' or 'paysim')")
