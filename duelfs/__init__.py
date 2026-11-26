"""duelfs: DUEL, a feature selector for nearest-neighbour classifiers, and the selectors it was compared with.

    from duelfs import DUEL
    sel = DUEL().fit(X_train, y_train)          # DUEL-H: the subset and its size
    X_small = sel.transform(X_train)

    import duelfs
    duelfs.rank("duel_f", X_train, y_train, 60) # any selector of the paper, as an ordered list of columns
    list(duelfs.METHODS)                        # their names

See README.md. The public interface is this module (duelfs/api.py); duelfs._engine is the code of the paper's
held-back run and is not a stable interface.
"""
from .api import (DUEL, METHODS, Selector, cv_accuracy_curve, cv_folds, device, nn_accuracy_curve, rank, size_b1,
                  size_cv_max, standardize)

__version__ = "0.1.0"
__all__ = ["DUEL", "METHODS", "Selector", "rank", "standardize", "cv_folds", "nn_accuracy_curve", "cv_accuracy_curve",
           "size_b1", "size_cv_max", "device", "__version__"]
