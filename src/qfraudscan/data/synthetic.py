"""Seeded generator for PaySim-style synthetic transactions.

The output follows the PaySim schema and adds two behavioural columns that
PaySim does not have but the blueprint's example rule needs: ``frequency``
(the sender's transactions in the current hour) and ``account_age_days``.

Fraud rows lean towards TRANSFER/CASH_OUT, large amounts, drained balances,
bursts of activity and young accounts. Noise is added on purpose, so no
simple rule separates the classes perfectly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TYPES = np.array(["PAYMENT", "CASH_OUT", "CASH_IN", "TRANSFER", "DEBIT"])
LEGIT_TYPE_P = np.array([0.36, 0.33, 0.22, 0.08, 0.01])
FRAUD_TYPE_P = np.array([0.0, 0.5, 0.0, 0.5, 0.0])


def generate_synthetic(n_rows: int = 20_000, fraud_rate: float = 0.05, seed: int = 42) -> pd.DataFrame:
    if n_rows <= 0:
        raise ValueError("n_rows must be positive")
    if not 0.0 <= fraud_rate <= 1.0:
        raise ValueError("fraud_rate must be in [0, 1]")
    rng = np.random.default_rng(seed)
    n_fraud = int(round(n_rows * fraud_rate))
    is_fraud = np.zeros(n_rows, dtype=int)
    is_fraud[rng.choice(n_rows, size=n_fraud, replace=False)] = 1
    f = is_fraud.astype(bool)

    tx_type = np.where(
        f,
        rng.choice(TYPES, size=n_rows, p=FRAUD_TYPE_P),
        rng.choice(TYPES, size=n_rows, p=LEGIT_TYPE_P),
    )

    # Amounts: legit median ~13k, fraud median ~80k, overlapping tails.
    amount = np.where(
        f,
        rng.lognormal(mean=11.3, sigma=0.7, size=n_rows),
        rng.lognormal(mean=9.5, sigma=1.2, size=n_rows),
    ).round(2)

    old_org = np.where(
        f,
        amount * rng.uniform(1.0, 1.3, size=n_rows),
        rng.lognormal(mean=10.5, sigma=1.5, size=n_rows),
    ).round(2)
    outgoing = np.isin(tx_type, ["PAYMENT", "CASH_OUT", "TRANSFER", "DEBIT"])
    new_org = np.where(outgoing, np.maximum(old_org - amount, 0.0), old_org + amount)
    # Fraud usually drains the account completely; 20% leave a remainder (noise).
    drain = f & (rng.random(n_rows) < 0.8)
    new_org = np.where(drain, 0.0, new_org).round(2)

    old_dest = rng.lognormal(mean=10.0, sigma=2.0, size=n_rows).round(2)
    receives = np.isin(tx_type, ["CASH_OUT", "TRANSFER", "PAYMENT", "DEBIT"])
    new_dest = np.where(receives & ~f, old_dest + amount, old_dest).round(2)

    frequency = np.where(
        f,
        rng.poisson(5.5, size=n_rows) + 1,
        rng.poisson(1.2, size=n_rows) + 1,
    )
    account_age_days = np.where(
        f & (rng.random(n_rows) < 0.7),
        rng.integers(0, 30, size=n_rows),
        rng.integers(0, 3000, size=n_rows),
    )

    ids = rng.integers(10**8, 10**9, size=(2, n_rows))
    return pd.DataFrame(
        {
            "step": rng.integers(1, 745, size=n_rows),
            "type": tx_type,
            "amount": amount,
            "nameOrig": np.char.add("C", ids[0].astype(str)),
            "oldbalanceOrg": old_org,
            "newbalanceOrig": new_org,
            "nameDest": np.char.add("C", ids[1].astype(str)),
            "oldbalanceDest": old_dest,
            "newbalanceDest": new_dest,
            "frequency": frequency,
            "account_age_days": account_age_days,
            "isFraud": is_fraud,
        }
    )
