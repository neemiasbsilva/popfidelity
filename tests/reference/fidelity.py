from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.spatial.distance import pdist
from scipy.stats import kendalltau, pearsonr, spearmanr

FloatArray = npt.NDArray[np.float64]

QUANTILES: tuple[tuple[str, float], ...] = (
    ("e_q10_nemd", 0.10),
    ("e_q25_nemd", 0.25),
    ("e_median_nemd", 0.50),
    ("e_q75_nemd", 0.75),
    ("e_q90_nemd", 0.90),
)


def nemd(left: FloatArray, right: FloatArray) -> FloatArray:
    left_array = np.atleast_2d(left)
    right_array = np.broadcast_to(np.atleast_2d(right), left_array.shape)
    cumulative = np.cumsum(left_array - right_array, axis=-1)
    values = np.abs(cumulative).sum(axis=-1) / (left_array.shape[-1] - 1)
    return np.asarray(np.squeeze(values), dtype=np.float64)


def pairwise_nemd(distributions: FloatArray) -> FloatArray:
    cumulative = np.cumsum(distributions, axis=1)
    return np.asarray(pdist(cumulative, metric="cityblock") / (distributions.shape[1] - 1))


def geometric_mean(values: list[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    if not array.size or bool(np.isnan(array).any()):
        return float("nan")
    if bool((array <= 0).any()):
        return 0.0
    return float(np.exp(np.log(array).mean()))


def signed_geometric_mean(values: list[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    if not array.size or bool(np.isnan(array).any()):
        return float("nan")
    *positive, signed = array.tolist()
    if bool((np.asarray(positive) <= 0.0).any()) or signed == 0.0:
        return 0.0
    return float(np.sign(signed) * geometric_mean([*positive, abs(signed)]))


def arithmetic_mean(values: list[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    if not array.size or bool(np.isnan(array).any()):
        return float("nan")
    return float(array.mean())


def closeness_score(error: float) -> float:
    return float(np.clip(1.0 - error, 0.0, 1.0))


def dispersion_score(ratio: float) -> float:
    if not np.isfinite(ratio):
        return float("nan")
    if ratio <= 0.0:
        return 0.0
    return float(min(ratio, 1.0 / ratio))


def one_sided_score(ratio: float) -> float:
    if not np.isfinite(ratio):
        return float("nan")
    if ratio <= 0.0:
        return 0.0
    return float(min(ratio, 1.0))


def mean_answers(distributions: FloatArray) -> FloatArray:
    lowest = np.zeros(distributions.shape[1], dtype=np.float64)
    lowest[0] = 1.0
    return np.atleast_1d(nemd(distributions, lowest))


def orientation_credit(orientation: float, survey_ordered: bool) -> float:
    if not survey_ordered:
        return 1.0
    return float(np.clip(orientation, 0.0, 1.0)) if np.isfinite(orientation) else 0.0


def clipped_structure(coefficient: float, orientation: float, survey_ordered: bool) -> float:
    pairwise = float(np.clip(coefficient, 0.0, 1.0))
    if np.isnan(pairwise):
        return pairwise
    return min(pairwise, orientation_credit(orientation, survey_ordered))


def signed_structure(coefficient: float, orientation: float, survey_ordered: bool) -> float:
    if np.isnan(coefficient) or not survey_ordered:
        return coefficient
    return min(coefficient, orientation if np.isfinite(orientation) else 0.0)


def binding(accuracy: float, adaptability: float, structure: float) -> str | None:
    values = np.array([accuracy, adaptability, structure])
    if np.isnan(values).all():
        return None
    return ("accuracy", "adaptability", "structure")[int(np.nanargmin(values))]


def readings(wvs: FloatArray, llm: FloatArray, weights: FloatArray | None) -> dict[str, Any]:
    count = int(wvs.shape[0])
    error = np.atleast_1d(np.asarray(nemd(wvs, llm), dtype=np.float64))
    paired = count >= 2
    survey = pairwise_nemd(wvs) if paired else np.empty(0)
    model = pairwise_nemd(llm) if paired else np.empty(0)
    flat = bool(model.size > 0 and float(np.ptp(model)) == 0.0)
    defined = count >= 3 and not flat and float(np.ptp(survey)) != 0.0
    survey_means, model_means = mean_answers(wvs), mean_answers(llm)
    survey_ordered = float(np.ptp(survey_means)) > 0.0
    ordered = count >= 3 and survey_ordered and float(np.ptp(model_means)) != 0.0
    row: dict[str, Any] = {
        "n_cells": count,
        "n_pairs": int(survey.size),
        "model_flat": flat,
        "e_mean_nemd": float(error.mean()),
        **{name: float(np.quantile(error, share)) for name, share in QUANTILES},
        "d_survey_median": float(np.median(survey)) if paired else float("nan"),
        "d_model_median": float(np.median(model)) if paired else float("nan"),
        "d_survey_mean": float(survey.mean()) if paired else float("nan"),
        "d_model_mean": float(model.mean()) if paired else float("nan"),
        "rho_spearman": float(spearmanr(survey, model).statistic) if defined else float("nan"),
        "rho_spearman_p_value": float(spearmanr(survey, model).pvalue) if defined else float("nan"),
        "r_pearson": float(pearsonr(survey, model).statistic) if defined else float("nan"),
        "r_pearson_p_value": float(pearsonr(survey, model).pvalue) if defined else float("nan"),
        "tau_kendall": float(kendalltau(survey, model).statistic) if defined else float("nan"),
        "survey_ordered": survey_ordered,
        "rho_spearman_orientation": (
            float(spearmanr(survey_means, model_means).statistic) if ordered else float("nan")
        ),
        "r_pearson_orientation": (
            float(pearsonr(survey_means, model_means).statistic) if ordered else float("nan")
        ),
        "tau_kendall_orientation": (
            float(kendalltau(survey_means, model_means).statistic) if ordered else float("nan")
        ),
        "c_center_nemd": float(nemd(wvs.mean(axis=0), llm.mean(axis=0))),
    }
    if weights is not None:
        share = weights / weights.sum()
        row["e_mean_nemd_weighted"] = float(error @ share)
        row["c_center_nemd_weighted"] = float(nemd(share @ wvs, share @ llm))
        row["n_respondents"] = float(weights.sum())
    return row


COEFFICIENTS = {"spearman": "rho_spearman", "pearson": "r_pearson", "kendall": "tau_kendall"}

P_VALUES = {"spearman": "rho_spearman_p_value", "pearson": "r_pearson_p_value"}


def variant_scores(reading: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    d_survey = reading[f"d_survey_{spec['dispersion']}"]
    d_model = reading[f"d_model_{spec['dispersion']}"]
    ratio = d_model / d_survey if d_survey > 0.0 else float("nan")
    coefficient = reading[COEFFICIENTS[spec["structure"]]]
    orientation = reading[f"{COEFFICIENTS[spec['structure']]}_orientation"]
    suffix = "_weighted" if spec["weighted"] else ""
    error = reading[f"e_mean_nemd{suffix}"]
    centre = reading[f"c_center_nemd{suffix}"]
    accuracy = closeness_score(error)
    center = closeness_score(centre)
    if spec["adaptability"] == "symmetric":
        adaptability = dispersion_score(ratio)
    else:
        adaptability = one_sided_score(ratio)
    if reading["model_flat"]:
        structure = 0.0
    elif spec["clipped"]:
        structure = clipped_structure(coefficient, orientation, reading["survey_ordered"])
    else:
        structure = signed_structure(coefficient, orientation, reading["survey_ordered"])
    parts = [accuracy, adaptability, structure]
    if spec["aggregate"] == "arithmetic":
        pfs = arithmetic_mean(parts)
        with_center = arithmetic_mean([*parts, center])
    elif spec["clipped"]:
        pfs = geometric_mean(parts)
        with_center = geometric_mean([*parts, center])
    else:
        pfs = signed_geometric_mean(parts)
        with_center = signed_geometric_mean([accuracy, adaptability, center, structure])
    return {
        "e_mean_nemd": error,
        "c_center_nemd": centre,
        "d_survey": d_survey,
        "d_model": d_model,
        "adaptability_ratio": ratio,
        "rho_structure": coefficient,
        "rho_structure_p_value": reading.get(P_VALUES.get(spec["structure"], ""), float("nan")),
        "rho_orientation": orientation,
        "score_accuracy": accuracy,
        "score_adaptability": adaptability,
        "score_structure": structure,
        "score_center": center,
        "pfs": pfs,
        "pfs_with_center": with_center,
        "binding_component": binding(accuracy, adaptability, structure),
    }
