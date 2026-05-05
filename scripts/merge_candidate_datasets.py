from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pyarrow as pa
import pyarrow.parquet as pq


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge candidate parquet datasets into one table.")
    parser.add_argument("--main-dir", type=Path, required=True)
    parser.add_argument("--addon-dir", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    return parser.parse_args()


def read_rows_with_source(directory: Path, source_name: str) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(directory.glob("candidates_*.parquet")):
        for row in pq.read_table(path).to_pylist():
            row["dataset_source"] = source_name
            rows.append(row)
    return rows


def main() -> None:
    args = parse_args()
    main_rows = read_rows_with_source(args.main_dir, "main_300k")
    addon_rows = read_rows_with_source(args.addon_dir, "high_elo_addon_5k")
    merged_rows = main_rows + addon_rows

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(merged_rows)
    pq.write_table(table, args.output_path)

    summary = {
        "output_path": str(args.output_path),
        "main_rows": len(main_rows),
        "addon_rows": len(addon_rows),
        "total_rows": len(merged_rows),
    }
    summary_path = args.output_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
