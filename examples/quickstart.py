#!/usr/bin/env python3
"""Quick start: select features with DUEL and check them with the classifier of the paper (the L1 1-NN).

Run from the root of the repository:  python examples/quickstart.py
It uses synthetic data (8 informative features among 300) and takes a few seconds on a laptop without a GPU.
"""
from __future__ import annotations

import numpy as np

import duelfs
from duelfs import DUEL

# ---- synthetic data: 6 classes, 300 features of which the first 8 carry the classes
rng = np.random.default_rng(0)
n, d, n_classes, informative = 600, 300, 6, 8
y = np.arange(n) % n_classes
X = rng.normal(size=(n, d))
X[:, :informative] += (rng.normal(size=(n_classes, informative)) * 1.5)[y]
train = (np.arange(n) // n_classes) % 2 == 0                 # half of the rows of every class
X_train, y_train, X_test, y_test = X[train], y[train], X[~train], y[~train]

# ---- 1. DUEL-H: the subset and its size, chosen on the training rows only
selector = DUEL().fit(X_train, y_train)
print(f"DUEL-H keeps {selector.n_selected_} features: {selector.selected_.tolist()}")

# ---- 2. test accuracy of the L1 1-NN with these features, and with all features
curve = duelfs.nn_accuracy_curve(selector.ranking_, X_train, y_train, X_test, y_test)
all_features = duelfs.nn_accuracy_curve(np.arange(d), X_train, y_train, X_test, y_test)[-1]
print(f"test accuracy: {100 * curve[selector.n_selected_ - 1]:.1f} % with the selected features, "
      f"{100 * all_features:.1f} % with all {d} features")

# ---- 3. DUEL-F, the filter: a ranking, no classifier; keep the size you want
ranking = duelfs.rank("duel_f", X_train, y_train, max_features=20)
print(f"DUEL-F, first 10 of the ranking: {ranking[:10]}")

# ---- 4. any other selector of the paper through the same call, with the same size rule (B1)
for method in ("fisher", "mrmr", "soft"):
    s = duelfs.Selector(method, size="b1").fit(X_train, y_train)
    acc = duelfs.nn_accuracy_curve(s.ranking_, X_train, y_train, X_test, y_test)[s.n_selected_ - 1]
    print(f"{method:8s} keeps {s.n_selected_:3d} features, test accuracy {100 * acc:.1f} %")

print(f"available methods: {', '.join(duelfs.METHODS)}")
print(f"computed on: {duelfs.device()}")
