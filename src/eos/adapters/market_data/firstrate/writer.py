"""Write normalised symbol frames into a partitioned Parquet layout."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def write_symbol_partitions(df: pd.DataFrame, *, symbol: str, root: Path) -> list[Path]:
    """Write one Parquet file per (symbol, year, month). Returns paths written."""
    index = df.index
    if not (isinstance(index, pd.DatetimeIndex) and index.tz is not None):
        raise ValueError("DataFrame index must be tz-aware UTC")
    written: list[Path] = []
    by_period = df.groupby([index.year, index.month])
    for (year, month), part in by_period:
        target_dir = root / symbol / f"year={year:04d}" / f"month={month:02d}"
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / "data.parquet"
        with tempfile.NamedTemporaryFile(
            dir=target_dir, suffix=".parquet.tmp", delete=False
        ) as tmp:
            tmp_path = Path(tmp.name)
        table = pa.Table.from_pandas(part.reset_index())
        pq.write_table(table, tmp_path)
        os.replace(tmp_path, target)
        written.append(target)
    return written
