import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import gaussian_kde

from .chemistry import key

NAMES = ("Z", "mass", "radius", "en", "period", "group", "ie1", "d_elec")
FEATURES = [f"{p}_{stat}" for p in NAMES for stat in ("wmean", "wstd", "range")] + [
    "n_components",
    "comp_entropy",
]


def _property_table(table):
    if table is None:
        table = os.environ.get("OER_PROPERTIES_PATH")
    if table is None:
        raise ValueError("Pass an element property table or set OER_PROPERTIES_PATH")
    if isinstance(table, (str, os.PathLike)):
        return json.loads(Path(table).read_text(encoding="utf8"))
    return table


def vector(metal_key, table=None):
    table = _property_table(table)
    weights = np.asarray([float(w) for _, w in metal_key])
    if not np.all(weights > 0) or not np.isclose(weights.sum(), 1, rtol=0, atol=1e-12):
        raise ValueError("Expected normalized positive metal fractions")
    if len(dict(metal_key)) != len(metal_key):
        raise ValueError("Duplicate element")
    values = np.array([[table[e][p] for p in NAMES] for e, _ in metal_key], dtype=float)
    avg = weights @ values
    sd = np.sqrt(weights @ np.square(values - avg))
    return np.r_[
        np.stack([avg, sd, np.ptp(values, axis=0)], axis=1).ravel(),
        len(weights),
        -weights @ np.log(weights + 1e-12),
    ]


def matrix(formulas, table=None):
    table = _property_table(table)
    return np.stack([vector(key(f, metals_only=True), table) for f in formulas])


def check_matrix(values):
    x = np.asarray(values, dtype=float)
    if x.ndim != 2 or x.shape[1] != len(FEATURES) or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected nonempty finite n × 26 descriptors")
    return x


class Space:
    def __init__(self, reference):
        x = check_matrix(reference)
        self.mean = x.mean(axis=0)
        self.scale = x.std(axis=0)
        if np.any(self.scale == 0):
            raise ValueError("A reference descriptor is constant")
        z = self.transform(x)
        _, s, vt = np.linalg.svd(z, full_matrices=False)
        self.components = vt[:2]
        self.variance_ratio = s[:2] ** 2 / np.sum(s**2)

    def transform(self, values):
        return (check_matrix(values) - self.mean) / self.scale

    def project(self, values):
        return self.transform(values) @ self.components.T

    def outside(self, control, values):
        p = self.project(control)
        kde = gaussian_kde(p.T, bw_method=lambda k: 1.5 * k.scotts_factor())
        return kde(self.project(values).T) < np.percentile(kde(p.T), 20)

    def centroid_distances(self, control, values):
        centroid = self.transform(control).mean(axis=0)
        return np.linalg.norm(self.transform(values) - centroid, axis=1)


def exceedances(control_dist, query_dist):
    thresholds = np.percentile(control_dist, [95, 99])
    return dict(
        thresholds=thresholds.tolist(),
        counts=(query_dist[:, None] > thresholds).sum(axis=0).tolist(),
    )


def compare(control, generated, *, method="centroid"):
    if method not in {"centroid", "knn5"}:
        raise ValueError("Unknown distance definition")
    control, generated = map(check_matrix, (control, generated))
    if method == "knn5" and len(control) < 6:
        raise ValueError("Five neighbours plus one excluded self required")
    space = Space(np.vstack((control, generated)))
    if method == "centroid":
        baseline = space.centroid_distances(control, control)
        candidates = space.centroid_distances(control, generated)
    else:
        scale = control.std(axis=0)
        scale[scale == 0] = 1
        a = (control - control.mean(0)) / scale
        b = (generated - control.mean(0)) / scale
        d = cdist(a, a)
        np.fill_diagonal(d, np.inf)
        baseline = np.sort(d, axis=1)[:, :5].mean(axis=1)
        candidates = np.sort(cdist(b, a), axis=1)[:, :5].mean(axis=1)
    return dict(
        variance_pct=(space.variance_ratio * 100).tolist(),
        outside=int(space.outside(control, generated).sum()),
        method=method,
        distance=exceedances(baseline, candidates),
        distances={"control": baseline.tolist(), "generated": candidates.tolist()},
    )
