from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pyarrow as pa
import pyarrow.parquet as pq


DROP_FOR_TRAINING = {
    "fen_before",
    "played_move_uci",
    "dataset_source",
    "move_number",
    "checks_count",
    "sf_depth",
    "sf_fallback_depth",
    "sf_multipv",
    "eval_loss_cp",
    "eval_loss_raw_cp",
    "is_best_move",
    "is_good_move",
    "is_inaccuracy",
    "is_mistake",
    "is_blunder",
}

# Keep game_id for group split, but not as a training feature later.
KEEP_METADATA_FOR_SPLIT = {
    "game_id",
    "move_quality_class",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge feature shards and prepare a train-ready multiclass dataset.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--merged-output-path", type=Path, required=True)
    parser.add_argument("--train-output-path", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_paths = sorted(args.input_dir.glob("features_*.parquet"))
    if not input_paths:
        raise SystemExit("No feature shards found.")

    merged_rows: list[dict] = []
    train_rows: list[dict] = []

    for path in input_paths:
        rows = pq.read_table(path).to_pylist()
        merged_rows.extend(rows)
        for row in rows:
            train_row = {}
            for key, value in row.items():
                if key in DROP_FOR_TRAINING:
                    continue
                # Keep only move_quality_class as target and game_id for grouped split.
                train_row[key] = value
            train_rows.append(train_row)

    args.merged_output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(merged_rows), args.merged_output_path)
    pq.write_table(pa.Table.from_pylist(train_rows), args.train_output_path)

    feature_columns = sorted(
        key
        for key in train_rows[0].keys()
        if key not in KEEP_METADATA_FOR_SPLIT
    )

    summary = {
        "input_dir": str(args.input_dir),
        "merged_output_path": str(args.merged_output_path),
        "train_output_path": str(args.train_output_path),
        "rows": len(train_rows),
        "dropped_columns": sorted(DROP_FOR_TRAINING),
        "group_split_key": "game_id",
        "target_column": "move_quality_class",
        "feature_count": len(feature_columns),
        "feature_columns": feature_columns,
    }
    summary_path = args.train_output_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
