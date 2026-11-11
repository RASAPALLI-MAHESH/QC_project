"""Train a shallow decision tree on quantized features and export it as a DNF Rule.

The tree is trained on integer bin codes, so a split ``x <= 3.5`` is exactly
``x <= 3`` on integers. Each root-to-leaf path that predicts fraud becomes
one conjunction. Paths are mutually exclusive, so the Rule is ``exclusive``.
The oracle can then XOR the term phases and needs no OR gate.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from .fraud_rules import Condition, Rule


def train_tree(X: pd.DataFrame, y, max_depth: int = 3, seed: int = 42,
               class_weight: str | None = "balanced", min_samples_leaf: int = 5) -> DecisionTreeClassifier:
    clf = DecisionTreeClassifier(max_depth=max_depth, random_state=seed,
                                 class_weight=class_weight, min_samples_leaf=min_samples_leaf)
    clf.fit(X, y)
    return clf


def tree_to_rule(clf: DecisionTreeClassifier, feature_names: list[str], name: str = "tree") -> Rule:
    t = clf.tree_
    fraud_class = int(np.where(clf.classes_ == 1)[0][0]) if 1 in clf.classes_ else None
    terms: list[tuple[Condition, ...]] = []

    def walk(node: int, bounds: dict[str, list[float]]):
        left, right = t.children_left[node], t.children_right[node]
        if left == right:  # leaf
            if fraud_class is not None and int(np.argmax(t.value[node][0])) == fraud_class:
                conds = []
                for feat, (lo, hi) in bounds.items():
                    if lo > -math.inf:
                        conds.append(Condition(feat, ">", float(lo)))
                    if hi < math.inf:
                        conds.append(Condition(feat, "<=", float(hi)))
                terms.append(tuple(conds))
            return
        feat = feature_names[t.feature[node]]
        thr = math.floor(t.threshold[node])  # integer features: x <= k.5  <=>  x <= k
        lo, hi = bounds.get(feat, [-math.inf, math.inf])
        walk(left, {**bounds, feat: [lo, min(hi, thr)]})
        walk(right, {**bounds, feat: [max(lo, thr), hi]})

    walk(0, {})
    return Rule(tuple(terms), exclusive=True, name=name)
