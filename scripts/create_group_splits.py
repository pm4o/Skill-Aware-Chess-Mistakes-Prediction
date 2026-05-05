from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create train/valid/test splits grouped by game_id.")
    parser.add_argument("--input-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-frac", type=float, default=0.70)
    parser.add_argument("--valid-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=17)
    return parser.parse_args()


def summarize_rows(rows: list[dict]) -> dict:
    class_counts = Counter(row["move_quality_class"] for row in rows)
    phase_counts = Counter(row["phase"] for row in rows)
    return {
        "rows": len(rows),
        "unique_games": len({row["game_id"] for row in rows}),
        "class_counts": dict(class_counts),
        "phase_counts": dict(phase_counts),
    }


def main() -> None:
    args = parse_args()
    if round(args.train_frac + args.valid_frac + args.test_frac, 8) != 1.0:
        raise SystemExit("Fractions must sum to 1.0")

    rows = pq.read_table(args.input_path).to_pylist()
    rows_by_game: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        rows_by_game[row["game_id"]].append(row)

    games = list(rows_by_game.keys())
    rng = random.Random(args.seed)
    rng.shuffle(games)

    total_rows = len(rows)
    target_train = total_rows * args.train_frac
    target_valid = total_rows * args.valid_frac

    train_games: list[str] = []
    valid_games: list[str] = []
    test_games: list[str] = []
    train_rows_count = 0
    valid_rows_count = 0

    for game_id in games:
        game_rows = len(rows_by_game[game_id])
        if train_rows_count < target_train:
            train_games.append(game_id)
            train_rows_count += game_rows
        elif valid_rows_count < target_valid:
            valid_games.append(game_id)
            valid_rows_count += game_rows
        else:
            test_games.append(game_id)

    train_set = set(train_games)
    valid_set = set(valid_games)
    test_set = set(test_games)

    train_rows = [row for row in rows if row["game_id"] in train_set]
    valid_rows = [row for row in rows if row["game_id"] in valid_set]
    test_rows = [row for row in rows if row["game_id"] in test_set]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.output_dir / "train.parquet"
    valid_path = args.output_dir / "valid.parquet"
    test_path = args.output_dir / "test.parquet"

    pq.write_table(pa.Table.from_pylist(train_rows), train_path)
    pq.write_table(pa.Table.from_pylist(valid_rows), valid_path)
    pq.write_table(pa.Table.from_pylist(test_rows), test_path)

    split_index = {
        "train_games": train_games,
        "valid_games": valid_games,
        "test_games": test_games,
    }
    (args.output_dir / "split_game_ids.json").write_text(json.dumps(split_index), encoding="utf-8")

    summary = {
        "input_path": str(args.input_path),
        "seed": args.seed,
        "fractions": {
            "train": args.train_frac,
            "valid": args.valid_frac,
            "test": args.test_frac,
        },
        "train": summarize_rows(train_rows),
        "valid": summarize_rows(valid_rows),
        "test": summarize_rows(test_rows),
    }
    (args.output_dir / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
