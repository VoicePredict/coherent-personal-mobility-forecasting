"""Build the two original, unnormalised author graphs once and check node order."""

import subprocess
import sys
import numpy as np
from neural_grid import AUTHOR, BOX, PRIVATE, REV

sys.path.insert(0, str(AUTHOR))
from utils.adjmatrix_gen import GenAdjmatrix

assert __debug__
assert (
    subprocess.check_output(["git", "-C", str(AUTHOR), "rev-parse", "HEAD"], text=True).strip()
    == REV
)
subprocess.run(["git", "-C", str(AUTHOR), "diff", "--exit-code", "HEAD", "--"], check=True)
PRIVATE.mkdir(parents=True, exist_ok=True)
for _, _, _, _, g in BOX.values():
    a = GenAdjmatrix(g, g)
    assert a.shape == (g * g, g * g)
    for k, row in enumerate(a):
        y, x = divmod(k, g)
        expected = [
            i * g + j
            for i in range(max(y - 1, 0), min(g, y + 2))
            for j in range(max(x - 1, 0), min(g, x + 2))
            if (i, j) != (y, x)
        ]
        assert np.array_equal(np.flatnonzero(row), expected)
    assert np.isin(a, [0, 1]).all()
    # A full run after a pilot may reuse only the exact same adjacency.
    path = PRIVATE / f"graph{g}.npy"
    if path.exists():
        existing = np.load(path, allow_pickle=False, mmap_mode="r")
        if existing.dtype != np.uint8 or not np.array_equal(existing, a):
            raise ValueError(f"Existing graph does not match author adjacency: {path}")
    else:
        with path.open("xb") as h:
            np.save(h, a.astype(np.uint8))
    print("verified author adjacency", g, flush=True)
