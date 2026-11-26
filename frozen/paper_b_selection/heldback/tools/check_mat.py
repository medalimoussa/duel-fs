"""Read each downloaded .mat file (data only) and print its shape, classes and value range. Usage: python3 -I check_mat.py DIR..."""
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

for d in sys.argv[1:]:
    for f in sorted(Path(d).glob("*.mat")):
        try:
            m = loadmat(f)
            X, y = np.asarray(m["X"], np.float64), np.asarray(m["Y"]).ravel()
            u, c = np.unique(y, return_counts=True)
            print(f"{f.stem:12s} X {X.shape} classes {len(u)} sizes {c.min()}-{c.max()} labels {u[:3]}...  "
                  f"values {X.min():.3g}..{X.max():.3g}, NaN {int(np.isnan(X).sum())}, constant columns {int((X.std(0) == 0).sum())}")
        except Exception as ex:
            print(f"{f}: cannot read ({ex!r})")
