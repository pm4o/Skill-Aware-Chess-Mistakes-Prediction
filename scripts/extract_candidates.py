from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chess_quality.io import write_parquet_rows
from chess_quality.pgn import CandidateExtractionConfig, extract_candidates_from_game, iter_games


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract sampled candidate positions from a Lichess PGN.")
    parser.add_argument("--pgn-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target-positions", type=int, default=50000)
    parser.add_argument("--min-rating", type=int, default=1000)
    parser.add_argument("--max-rating", type=int, default=2400)
    parser.add_argument("--speed", type=str, default="blitz")
    parser.add_argument("--min-ply", type=int, default=16)
    parser.add_argument("--max-ply", type=int, default=80)
    parser.add_argument("--skip-first-plies", type=int, default=10)
    parser.add_argument("--max-positions-per-game", type=int, default=3)
    parser.add_argument("--min-ply-gap", type=int, default=12)
    parser.add_argument("--rating-bucket-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--shard-rows", type=int, default=50000)
    parser.add_argument("--balance-ratings", action="store_true")
    parser.add_argument("--exclude-game-ids-file", type=Path, default=None)
    return parser.parse_args()


def bucket_edges(min_rating: int, max_rating: int, bucket_size: int) -> list[tuple[int, int]]:
    edges = []
    start = (min_rating // bucket_size) * bucket_size
    while start < max_rating:
        upper = min(start + bucket_size - 1, max_rating)
        edges.append((start, upper))
        start += bucket_size
    return edges


def bucket_label(rating: int | None, bucket_size: int) -> str | None:
    if rating is None:
        return None
    lower = (rating // bucket_size) * bucket_size
    upper = lower + bucket_size - 1
    return f"{lower}-{upper}"


def main() -> None:
    args = parse_args()
    exclude_game_ids: frozenset[str] = frozenset()
    if args.exclude_game_ids_file is not None:
        exclude_game_ids = frozenset(
            line.strip() for line in args.exclude_game_ids_file.read_text(encoding="utf-8").splitlines() if line.strip()
        )
    cfg = CandidateExtractionConfig(
        pgn_path=args.pgn_path,
        min_rating=args.min_rating,
        max_rating=args.max_rating,
        speed=args.speed,
        skip_first_plies=args.skip_first_plies,
        min_ply=args.min_ply,
        max_ply=args.max_ply,
        max_positions_per_game=args.max_positions_per_game,
        min_ply_gap=args.min_ply_gap,
        rating_bucket_size=args.rating_bucket_size,
        random_seed=args.seed,
        exclude_game_ids=exclude_game_ids,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    shard_rows: list[dict] = []
    shard_idx = 0
    accepted = 0
    seen_games = 0
    bucket_counts: Counter[str] = Counter()
    quota_fill_counts: Counter[str] = Counter()
    quota_by_bucket: dict[str, int] = {}
    phase_counts: Counter[str] = Counter()
    speed_counts: Counter[str] = Counter()

    if args.balance_ratings:
        buckets = bucket_edges(args.min_rating, args.max_rating, args.rating_bucket_size)
        per_bucket = max(args.target_positions // len(buckets), 1)
        quota_by_bucket = {f"{low}-{high}": per_bucket for low, high in buckets}

    def flush() -> None:
        nonlocal shard_idx, shard_rows
        if not shard_rows:
            return
        path = args.output_dir / f"candidates_{shard_idx:03d}.parquet"
        write_parquet_rows(shard_rows, path)
        shard_rows = []
        shard_idx += 1

    for game in iter_games(args.pgn_path):
        rows = extract_candidates_from_game(game, cfg)
        if not rows:
            continue
        seen_games += 1
        for row in rows:
            if args.balance_ratings:
                bucket = bucket_label(row["player_rating"], args.rating_bucket_size)
                if bucket is None:
                    continue
                if quota_fill_counts.get(bucket, 0) >= quota_by_bucket.get(bucket, 0):
                    continue
                quota_fill_counts[bucket] += 1

            shard_rows.append(row)
            accepted += 1
            if row.get("player_rating") is not None:
                bucket = bucket_label(row["player_rating"], args.rating_bucket_size)
                if bucket is not None:
                    bucket_counts[bucket] += 1
            if row.get("phase"):
                phase_counts[row["phase"]] += 1
            if row.get("speed"):
                speed_counts[row["speed"]] += 1
            if len(shard_rows) >= args.shard_rows:
                flush()
            if accepted >= args.target_positions:
                break
        if accepted >= args.target_positions:
            break

    flush()
    summary = {
        "pgn_path": str(args.pgn_path),
        "target_positions": args.target_positions,
        "accepted_positions": accepted,
        "games_with_samples": seen_games,
        "balance_ratings": args.balance_ratings,
        "excluded_game_ids": len(exclude_game_ids),
        "min_ply_gap": args.min_ply_gap,
        "bucket_counts": dict(bucket_counts),
        "phase_counts": dict(phase_counts),
        "speed_counts": dict(speed_counts),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
