from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

HERE = Path(__file__).resolve().parent

SURVEY = (0.2, 0.4, 0.6, 0.8)

MODELS = {
    "M1": (0.15, 0.25, 0.35, 0.45),
    "M2": (0.0, 0.2, 0.4, 0.6),
    "M3": (0.0, 0.3, 0.6, 0.3),
}

SCALE = np.linspace(0.0, 10.0, 101)

GROUPS = ("A", "B", "C")


def binary_rows(shares: tuple[float, ...], source: str) -> list[dict[str, object]]:
    rows = []
    for cell, share in zip("ABCD", shares, strict=True):
        for option, value in (("yes", share), ("no", 1.0 - share)):
            rows.append(
                {
                    "cell_id": cell,
                    "question": "toy",
                    "option": option,
                    "share": value,
                    "source": source,
                }
            )
    return rows


def normal_shares(centre: float, spread: float) -> np.ndarray:
    density = np.asarray(norm.pdf(SCALE, centre, spread), dtype=np.float64)
    return np.asarray(density / density.sum(), dtype=np.float64)


def sharpened(pooled: np.ndarray, tau: float) -> list[np.ndarray]:
    centre = float((SCALE * pooled).sum())

    def weights(offset: float) -> np.ndarray:
        raw = np.column_stack(
            [
                np.exp(-((SCALE - point) ** 2) / (2 * tau**2))
                for point in (centre - offset, centre, centre + offset)
            ]
        )
        return np.asarray(raw / raw.sum(axis=1, keepdims=True), dtype=np.float64)

    offset = brentq(
        lambda value: float((pooled * weights(value)[:, 1]).sum()) - 1 / 3,
        0.01,
        5.0,
        xtol=2.220446049250313e-16,
    )
    shares = weights(offset)
    return [3 * pooled * shares[:, group] for group in range(3)]


def scale_rows(distributions: list[np.ndarray], source: str) -> list[dict[str, object]]:
    rows = []
    for cell, shares in zip(GROUPS, distributions, strict=True):
        for point, value in zip(SCALE, shares, strict=True):
            rows.append(
                {
                    "cell_id": cell,
                    "question": "toy_scale",
                    "option": f"{point:.1f}",
                    "share": float(value),
                    "source": source,
                }
            )
    return rows


def main() -> None:
    survey = binary_rows(SURVEY, "survey")
    models = [row for name, shares in MODELS.items() for row in binary_rows(shares, name)]
    groups = [normal_shares(centre, 1.3) for centre in (4.0, 5.0, 6.0)]
    pooled = np.asarray((groups[0] + groups[1] + groups[2]) / 3, dtype=np.float64)
    survey += scale_rows(groups, "survey")
    models += scale_rows([pooled, pooled, pooled], "M1 collapsed")
    models += scale_rows(sharpened(pooled, 0.4), "M2 exaggerated")
    models += scale_rows([groups[0], groups[2], groups[1]], "M3 swapped")
    models += scale_rows([groups[2], groups[1], groups[0]], "M4 reversed")
    data = HERE / "data"
    data.mkdir(exist_ok=True)
    pd.DataFrame(survey).to_csv(data / "survey_cells.csv", index=False, float_format="%.17g")
    pd.DataFrame(models).to_csv(data / "model_cells.csv", index=False, float_format="%.17g")
    print(f"wrote {data / 'survey_cells.csv'} and {data / 'model_cells.csv'}")


if __name__ == "__main__":
    main()
