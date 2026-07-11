"""Ingest a directory of FirstRate CSVs into the Parquet store."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from eos.adapters.market_data.firstrate.exceptions import FirstRateAdapterError
from eos.adapters.market_data.firstrate.reader import read_symbol_csv
from eos.adapters.market_data.firstrate.writer import write_symbol_partitions

log = logging.getLogger(__name__)


@dataclass
class IngestReport:
    symbols_processed: int = 0
    partitions_written: int = 0
    errors: list[tuple[str, str]] = field(default_factory=list)


def _symbol_from_filename(path: Path) -> str:
    stem = path.stem  # AAPL_1min
    return stem.split("_")[0]


def ingest_directory(*, src: Path, dst: Path, source_tz: str) -> IngestReport:
    report = IngestReport()
    files = sorted(src.glob("*_1min.txt"))
    log.info("firstrate ingest start: %d files, %s -> %s", len(files), src, dst)
    for csv in files:
        symbol = _symbol_from_filename(csv)
        try:
            df = read_symbol_csv(csv, symbol=symbol, source_tz=source_tz)
            written = write_symbol_partitions(df, symbol=symbol, root=dst)
        except FirstRateAdapterError as e:
            report.errors.append((symbol, str(e)))
            log.warning("firstrate ingest: symbol %s failed: %s", symbol, e)
            continue
        report.symbols_processed += 1
        report.partitions_written += len(written)
        log.info("firstrate ingest: %s done (%d partitions)", symbol, len(written))
    log.info(
        "firstrate ingest done: %d symbols, %d partitions, %d errors",
        report.symbols_processed,
        report.partitions_written,
        len(report.errors),
    )
    return report
