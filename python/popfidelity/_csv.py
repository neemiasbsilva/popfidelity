from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

PANDAS_VERSION = tuple(int(part) for part in re.findall(r"\d+", pd.__version__)[:2])


def read_csv_exact(path: str | Path, **options: Any) -> pd.DataFrame:
    if PANDAS_VERSION < (3, 1):
        options["float_precision"] = "round_trip"
    frame: pd.DataFrame = pd.read_csv(path, **options)
    return frame
