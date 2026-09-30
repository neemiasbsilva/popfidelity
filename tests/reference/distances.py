from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance

FloatArray = npt.NDArray[np.float64]


def emd(p: FloatArray, q: FloatArray) -> float:
    positions = np.arange(len(p), dtype=np.float64)
    return float(wasserstein_distance(positions, positions, p, q))


def total_variation(p: FloatArray, q: FloatArray) -> float:
    return float(0.5 * np.abs(p - q).sum())


def kl(p: FloatArray, q: FloatArray, epsilon: float = 1e-9) -> float:
    left = (p + epsilon) / (p + epsilon).sum()
    right = (q + epsilon) / (q + epsilon).sum()
    return float((left * np.log2(left / right)).sum())


def js_distance(p: FloatArray, q: FloatArray, base: float = 2.0) -> float:
    return float(jensenshannon(p, q, base=base))


def hellinger(p: FloatArray, q: FloatArray) -> float:
    return float(np.sqrt(max(0.0, 1.0 - np.sqrt(p * q).sum())))


def kolmogorov_smirnov(p: FloatArray, q: FloatArray) -> float:
    return float(np.abs(np.cumsum(p) - np.cumsum(q)).max())
