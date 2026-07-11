"""Ad-hoc SQL over the Parquet store, for notebook exploration.

Not a port — a convenience for reaching into the same partitioned Parquet tree
`ParquetMarketData` reads, when a quick aggregate is easier in SQL than in
pandas. Relative paths in the SQL resolve under `root`.
"""

from __future__ import annotations

import os
from pathlib import Path

import duckdb
import pandas as pd


class DuckDBQuery:
    """Run SQL against the Parquet root. Relative paths in SQL resolve under root."""

    def __init__(self, root: Path) -> None:
        self._root = Path(root).resolve()

    def query(self, sql: str) -> pd.DataFrame:
        original_cwd = os.getcwd()
        try:
            os.chdir(self._root)
            con = duckdb.connect(database=":memory:")
            result: pd.DataFrame = con.execute(sql).fetch_df()
            return result
        finally:
            os.chdir(original_cwd)
