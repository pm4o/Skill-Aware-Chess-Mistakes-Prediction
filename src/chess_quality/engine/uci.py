from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import chess
import chess.engine


@dataclass(slots=True)
class EngineConfig:
    stockfish_path: str
    depth: int = 12
    multipv_pre_move: int = 2
    threads_per_worker: int = 1
    hash_mb: int = 256
    mate_cp_base: int = 10000
    mate_cp_step: int = 100


def score_to_cp_like(
    score: chess.engine.PovScore | None,
    pov: chess.Color,
    mate_cp_base: int = 10000,
    mate_cp_step: int = 100,
) -> tuple[Optional[int], bool, Optional[int]]:
    """Convert engine score to mover POV and map mate scores to a bounded cp-like scale."""
    if score is None:
        return None, False, None

    relative = score.pov(pov)
    mate_distance = relative.mate()
    if mate_distance is not None:
        sign = 1 if mate_distance > 0 else -1
        cp_like = sign * (mate_cp_base - mate_cp_step * min(abs(mate_distance), 50))
        return cp_like, True, mate_distance

    cp = relative.score()
    return cp, False, None


def start_engine(cfg: EngineConfig) -> chess.engine.SimpleEngine:
    engine = chess.engine.SimpleEngine.popen_uci(cfg.stockfish_path)
    engine.configure(
        {
            "Threads": cfg.threads_per_worker,
            "Hash": cfg.hash_mb,
        }
    )
    return engine


def analyze_pre_move(
    engine: chess.engine.SimpleEngine,
    board: chess.Board,
    cfg: EngineConfig,
) -> dict:
    pv_count = min(cfg.multipv_pre_move, board.legal_moves.count())
    info = engine.analyse(
        board,
        chess.engine.Limit(depth=cfg.depth),
        multipv=max(pv_count, 1),
    )
    if isinstance(info, dict):
        info = [info]

    pov = board.turn
    scored_lines = []
    for line in info:
        cp_like, is_mate, mate_distance = score_to_cp_like(
            line.get("score"),
            pov,
            mate_cp_base=cfg.mate_cp_base,
            mate_cp_step=cfg.mate_cp_step,
        )
        pv = line.get("pv", [])
        best_move = pv[0].uci() if pv else None
        scored_lines.append(
            {
                "best_move_uci": best_move,
                "eval_cp": cp_like,
                "is_mate": is_mate,
                "mate_distance": mate_distance,
                "nodes": line.get("nodes"),
            }
        )

    best_eval = scored_lines[0]["eval_cp"] if scored_lines else None
    second_eval = scored_lines[1]["eval_cp"] if len(scored_lines) > 1 else None
    if best_eval is not None:
        num_good = sum(1 for line in scored_lines if line["eval_cp"] is not None and best_eval - line["eval_cp"] <= 50)
        num_reasonable = sum(
            1 for line in scored_lines if line["eval_cp"] is not None and best_eval - line["eval_cp"] <= 100
        )
    else:
        num_good = 0
        num_reasonable = 0

    return {
        "sf_depth": cfg.depth,
        "sf_analyzed_pv_count": len(scored_lines),
        "sf_best_move_uci": scored_lines[0]["best_move_uci"] if scored_lines else None,
        "sf_best_eval_cp": best_eval,
        "sf_second_eval_cp": second_eval,
        "sf_eval_gap_top1_top2_cp": (best_eval - second_eval) if best_eval is not None and second_eval is not None else None,
        "sf_num_good_moves_50cp": num_good,
        "sf_num_reasonable_moves_100cp": num_reasonable,
        "sf_nodes_before": scored_lines[0]["nodes"] if scored_lines else None,
        "is_mate_before": scored_lines[0]["is_mate"] if scored_lines else False,
        "mate_distance_before": scored_lines[0]["mate_distance"] if scored_lines else None,
    }


def analyze_post_move(
    engine: chess.engine.SimpleEngine,
    board_after_move: chess.Board,
    mover: chess.Color,
    cfg: EngineConfig,
) -> dict:
    info = engine.analyse(
        board_after_move,
        chess.engine.Limit(depth=cfg.depth),
    )
    cp_like, is_mate, mate_distance = score_to_cp_like(
        info.get("score"),
        mover,
        mate_cp_base=cfg.mate_cp_base,
        mate_cp_step=cfg.mate_cp_step,
    )
    return {
        "sf_played_eval_cp": cp_like,
        "sf_nodes_after": info.get("nodes"),
        "is_mate_after": is_mate,
        "mate_distance_after": mate_distance,
    }
