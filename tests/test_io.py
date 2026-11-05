from __future__ import annotations

import random
import warnings
from pathlib import Path

from popfidelity.io import read_table


def test_tables_read_floats_exactly_without_a_pandas_warning(tmp_path: Path) -> None:
    generator = random.Random(20240110)
    values = [generator.random() * 10 ** generator.randint(-8, 8) for _ in range(2000)]
    path = tmp_path / "table.csv"
    path.write_text(
        "cell_id,share\n" + "".join(f"c{index},{value!r}\n" for index, value in enumerate(values)),
        encoding="utf-8",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        frame = read_table(path)
    assert frame["share"].tolist() == values
    assert frame["cell_id"].tolist()[:2] == ["c0", "c1"]
