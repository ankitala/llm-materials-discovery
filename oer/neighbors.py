import numpy as np
from scipy.spatial.distance import cdist

from .chemistry import key, nominal_ooh
from .descriptors import check_matrix


def nearest(query, reference, *, leave_one_out=False, block=256):
    x, y = map(check_matrix, (query, reference))
    if leave_one_out and (len(y) < 2 or not np.array_equal(x, y)):
        raise ValueError("Leave-one-out requires the same ordered reference with at least two rows")
    if block < 1:
        raise ValueError("Positive block size required")
    indices = []
    distances = []
    for start in range(0, len(x), block):
        d = cdist(x[start : start + block], y)
        j = np.arange(len(d))
        if leave_one_out:
            d[j, start + j] = np.inf
        best = d.argmin(axis=1)
        indices.extend(best.tolist())
        distances.extend(d[j, best].tolist())
    return np.array(indices), np.array(distances)


def exact_matches(queries, references, *, nominal=False):
    references = list(references)
    full = {key(f) for f in references}
    ratios = {key(f, metals_only=True) for f in references}
    out = []
    for f in queries:
        metal = key(f, metals_only=True)
        formula = nominal_ooh(dict(metal)) if nominal else key(f)
        out.append((formula in full, metal in ratios))
    return out
