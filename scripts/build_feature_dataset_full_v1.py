from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import chess
import pyarrow as pa
import pyarrow.parquet as pq

from chess_quality.features import compute_board_features


BOARD_SQUARES = [chess.square(file_idx, rank_idx) for rank_idx in range(8) for file_idx in range(8)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build full_v1 CatBoost feature dataset from labeled shards.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit-shards", type=int, default=None)
    return parser.parse_args()


def safe_log1p(value):
    if value is None:
        return None
    return math.log1p(max(value, 0))


def safe_div(numerator, denominator):
    if numerator is None or denominator is None or denominator == 0:
        return None
    return numerator / denominator


def clip_eval(value, bound=1500):
    if value is None:
        return None
    return max(-bound, min(bound, value))


def parse_top_evals(raw: str | None) -> list[int]:
    if not raw:
        return []
    values = []
    for token in raw.split("|"):
        token = token.strip()
        if not token:
            continue
        values.append(int(token))
    return values


def build_engine_features(row: dict) -> dict:
    top_evals_raw = parse_top_evals(row.get("sf_top_evals_cp"))
    top_evals = [clip_eval(v) for v in top_evals_raw]
    top1 = top_evals[0] if len(top_evals) >= 1 else None
    top2 = top_evals[1] if len(top_evals) >= 2 else None
    top3 = top_evals[2] if len(top_evals) >= 3 else None
    top5 = top_evals[4] if len(top_evals) >= 5 else None

    top5_mean = None
    top5_std = None
    top5_range = None
    gap_top1_top3 = None
    gap_top1_top5 = None
    num_within_30 = 0
    num_within_70 = 0
    num_within_150 = 0

    if top_evals:
        top5_mean = sum(top_evals) / len(top_evals)
        variance = sum((value - top5_mean) ** 2 for value in top_evals) / len(top_evals)
        top5_std = math.sqrt(variance)
        top5_range = max(top_evals) - min(top_evals)

    if top1 is not None:
        if top3 is not None:
            gap_top1_top3 = top1 - top3
        if top5 is not None:
            gap_top1_top5 = top1 - top5
        for value in top_evals:
            delta = top1 - value
            if delta <= 30:
                num_within_30 += 1
            if delta <= 70:
                num_within_70 += 1
            if delta <= 150:
                num_within_150 += 1

    return {
        "sf_best_eval_cp_clipped": clip_eval(row.get("sf_best_eval_cp")),
        "sf_second_eval_cp_clipped": clip_eval(row.get("sf_second_eval_cp")),
        "sf_best_eval_abs": abs(clip_eval(row.get("sf_best_eval_cp"))) if row.get("sf_best_eval_cp") is not None else None,
        "sf_second_eval_abs": abs(clip_eval(row.get("sf_second_eval_cp"))) if row.get("sf_second_eval_cp") is not None else None,
        "sf_eval_gap_top1_top2_cp": clip_eval(row.get("sf_eval_gap_top1_top2_cp")),
        "sf_num_good_moves_50cp": row.get("sf_num_good_moves_50cp"),
        "sf_num_reasonable_moves_100cp": row.get("sf_num_reasonable_moves_100cp"),
        "sf_top1_is_mate": row.get("sf_top1_is_mate"),
        "sf_top1_mate_distance": row.get("sf_top1_mate_distance"),
        "sf_gap_top1_top3": gap_top1_top3,
        "sf_gap_top1_top5": gap_top1_top5,
        "sf_top5_mean_eval": top5_mean,
        "sf_top5_std_eval": top5_std,
        "sf_top5_range": top5_range,
        "sf_num_moves_within_30cp": num_within_30,
        "sf_num_moves_within_70cp": num_within_70,
        "sf_num_moves_within_150cp": num_within_150,
    }


def board64_features(board: chess.Board) -> dict:
    own_color = board.turn
    values = {f"sq_{chess.square_name(square)}": "empty" for square in BOARD_SQUARES}

    for square, piece in board.piece_map().items():
        if own_color == chess.WHITE:
            canonical_square = square
        else:
            file_idx = chess.square_file(square)
            rank_idx = chess.square_rank(square)
            canonical_square = chess.square(7 - file_idx, 7 - rank_idx)

        prefix = "own" if piece.color == own_color else "opp"
        piece_name = {
            chess.PAWN: "pawn",
            chess.KNIGHT: "knight",
            chess.BISHOP: "bishop",
            chess.ROOK: "rook",
            chess.QUEEN: "queen",
            chess.KING: "king",
        }[piece.piece_type]
        values[f"sq_{chess.square_name(canonical_square)}"] = f"{prefix}_{piece_name}"

    return values


def build_time_features(row: dict, board_features: dict) -> dict:
    time_left_secs = row.get("time_left_secs")
    initial_time_secs = row.get("initial_time_secs")
    increment_secs = row.get("increment_secs")
    prev_move_secs = row.get("time_spent_prev_move_secs")
    legal_moves = board_features["legal_moves_count"]
    time_left_ratio = row.get("time_left_ratio")

    return {
        "log_time_left": safe_log1p(time_left_secs),
        "log_initial_time": safe_log1p(initial_time_secs),
        "log_prev_move_time": safe_log1p(prev_move_secs),
        "is_increment_game": bool(increment_secs and increment_secs > 0),
        "is_low_time_60": bool(time_left_secs is not None and time_left_secs <= 60),
        "is_low_time_30": bool(time_left_secs is not None and time_left_secs <= 30),
        "is_low_time_15": bool(time_left_secs is not None and time_left_secs <= 15),
        "is_low_time_10": bool(time_left_secs is not None and time_left_secs <= 10),
        "is_low_time_5": bool(time_left_secs is not None and time_left_secs <= 5),
        "is_low_time_3": bool(time_left_secs is not None and time_left_secs <= 3),
        "effective_time_buffer": (time_left_secs + 10 * increment_secs)
        if time_left_secs is not None and increment_secs is not None
        else None,
        "is_hard_flag_no_increment": bool((increment_secs or 0) == 0 and time_left_secs is not None and time_left_secs <= 10),
        "time_per_legal_move": safe_div(time_left_secs, legal_moves),
        "time_pressure_index": safe_div(time_left_ratio, legal_moves),
    }


def build_derived_chess_features(board_features: dict) -> dict:
    return {
        "non_pawn_material_total": board_features["non_pawn_material_own"] + board_features["non_pawn_material_opp"],
        "non_pawn_material_diff": board_features["non_pawn_material_own"] - board_features["non_pawn_material_opp"],
        "hanging_diff": board_features["own_hanging_pieces_count"] - board_features["opp_hanging_pieces_count"],
        "undefended_diff": board_features["own_undefended_pieces_count"] - board_features["opp_undefended_pieces_count"],
        "attacked_diff": board_features["own_attacked_pieces_count"] - board_features["opp_attacked_pieces_count"],
        "king_ring_attack_diff": board_features["king_ring_attacks_opp"] - board_features["king_ring_attacks_own"],
        "passed_pawn_diff": board_features["passed_pawns_own"] - board_features["passed_pawns_opp"],
        "capture_ratio": safe_div(board_features["captures_count"], board_features["legal_moves_count"]),
        "check_ratio": safe_div(board_features["checking_moves_count"], board_features["legal_moves_count"]),
    }


def build_feature_row(row: dict) -> dict:
    board = chess.Board(row["fen_before"])
    board_features = compute_board_features(board)
    derived_chess = build_derived_chess_features(board_features)
    time_features = build_time_features(row, board_features)
    engine_features = build_engine_features(row)
    board64 = board64_features(board)

    return {
        "game_id": row["game_id"],
        "ply": row["ply"],
        "move_number": row["move_number"],
        "fen_before": row["fen_before"],
        "played_move_uci": row["played_move_uci"],
        "dataset_source": row["dataset_source"],
        "player_rating": row["player_rating"],
        "opponent_rating": row["opponent_rating"],
        "rating_diff": row["rating_diff"],
        "rating_avg": (row["player_rating"] + row["opponent_rating"]) / 2 if row["player_rating"] is not None and row["opponent_rating"] is not None else None,
        "player_color": row["player_color"],
        "phase": row["phase"],
        "initial_time_secs": row["initial_time_secs"],
        "increment_secs": row["increment_secs"],
        "time_left_secs": row["time_left_secs"],
        "time_left_ratio": row["time_left_ratio"],
        "time_spent_prev_move_secs": row["time_spent_prev_move_secs"],
        **time_features,
        **board_features,
        **derived_chess,
        **engine_features,
        **board64,
        "sf_depth": row["sf_depth"],
        "sf_fallback_depth": row["sf_fallback_depth"],
        "sf_multipv": row["sf_multipv"],
        "eval_loss_cp": row["eval_loss_cp"],
        "eval_loss_raw_cp": row["eval_loss_raw_cp"],
        "is_best_move": row["is_best_move"],
        "is_good_move": row["is_good_move"],
        "is_inaccuracy": row["is_inaccuracy"],
        "is_mistake": row["is_mistake"],
        "is_blunder": row["is_blunder"],
        "move_quality_class": row["move_quality_class"],
    }


def process_shard(input_path: Path, output_path: Path) -> dict:
    table = pq.read_table(input_path)
    feature_rows = [build_feature_row(row) for row in table.to_pylist()]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(feature_rows), output_path)

    class_counts = Counter(row["move_quality_class"] for row in feature_rows)
    phase_counts = Counter(row["phase"] for row in feature_rows)
    return {
        "rows": len(feature_rows),
        "class_counts": dict(class_counts),
        "phase_counts": dict(phase_counts),
    }


def main() -> None:
    args = parse_args()
    input_paths = sorted(args.input_dir.glob("labeled_*.parquet"))
    if args.limit_shards is not None:
        input_paths = input_paths[: args.limit_shards]
    if not input_paths:
        raise SystemExit("No labeled shards found.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    total_rows = 0
    class_counts = Counter()
    phase_counts = Counter()
    output_files: list[str] = []

    for input_path in input_paths:
        output_path = args.output_dir / input_path.name.replace("labeled_", "features_")
        stats = process_shard(input_path, output_path)
        total_rows += stats["rows"]
        class_counts.update(stats["class_counts"])
        phase_counts.update(stats["phase_counts"])
        output_files.append(str(output_path))
        print(f"processed {input_path.name} -> {output_path.name} rows={stats['rows']}")

    summary = {
        "input_dir": str(args.input_dir),
        "output_dir": str(args.output_dir),
        "rows": total_rows,
        "shards": len(output_files),
        "class_counts": dict(class_counts),
        "phase_counts": dict(phase_counts),
        "output_files": output_files,
        "notes": {
            "variant": "full_v1",
            "speed_feature_included": False,
            "board64_included": True,
            "targets_included": True,
        },
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
