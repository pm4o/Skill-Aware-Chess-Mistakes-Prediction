"""Parquet IO helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator

import pyarrow as pa
import pyarrow.parquet as pq


def write_parquet_rows(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, path)


def iter_parquet_rows(path: Path) -> Iterator[dict]:
    table = pq.read_table(path)
    yield from table.to_pylist()


def list_parquet_files(directory: Path) -> list[Path]:
    return sorted(directory.glob("*.parquet"))
