from __future__ import annotations

import hashlib
import io
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import chess
import chess.pgn
import zstandard

from chess_quality.utils.time_control import (
    infer_speed,
    parse_clock_from_comment,
    parse_time_control,
    rating_bucket,
)


@dataclass(slots=True)
class CandidateExtractionConfig:
    pgn_path: Path
    min_rating: int = 1000
    max_rating: int = 2400
    speed: str | None = "blitz"
    rated_only: bool = True
    human_only: bool = True
    exclude_bots: bool = True
    skip_first_plies: int = 10
    min_ply: int = 16
    max_ply: int = 80
    max_positions_per_game: int = 3
    min_ply_gap: int = 12
    rating_bucket_size: int = 200
    random_seed: int = 17
    exclude_game_ids: frozenset[str] = frozenset()


def open_pgn_text(path: Path):
    """Open plain or zstd-compressed PGN as text stream."""
    if path.suffix == ".zst":
        raw = path.open("rb")
        dctx = zstandard.ZstdDecompressor()
        stream = dctx.stream_reader(raw)
        return io.TextIOWrapper(stream, encoding="utf-8", errors="replace")
    return path.open("r", encoding="utf-8", errors="replace")


def iter_games(path: Path) -> Iterator[chess.pgn.Game]:
    with open_pgn_text(path) as handle:
        while True:
            game = chess.pgn.read_game(handle)
            if game is None:
                break
            yield game


def parse_game_id(headers: chess.pgn.Headers) -> str:
    site = headers.get("Site", "")
    if site:
        return site.rstrip("/").split("/")[-1]
    digest = hashlib.sha1(str(headers).encode("utf-8")).hexdigest()
    return digest[:16]


def _is_bot_title(value: str | None) -> bool:
    return bool(value and value.strip().upper() == "BOT")


def _safe_int(value: str | None) -> Optional[int]:
    if value is None or value == "?":
        return None
    try:
        return int(value)
    except ValueError:
        return None


def game_is_eligible(game: chess.pgn.Game, cfg: CandidateExtractionConfig) -> bool:
    headers = game.headers
    game_id = parse_game_id(headers)
    if game_id in cfg.exclude_game_ids:
        return False
    event = headers.get("Event", "")
    if cfg.rated_only and "rated" not in event.lower():
        return False

    white_rating = _safe_int(headers.get("WhiteElo"))
    black_rating = _safe_int(headers.get("BlackElo"))
    if white_rating is None or black_rating is None:
        return False
    if not (cfg.min_rating <= white_rating <= cfg.max_rating):
        return False
    if not (cfg.min_rating <= black_rating <= cfg.max_rating):
        return False

    if cfg.exclude_bots:
        if _is_bot_title(headers.get("WhiteTitle")) or _is_bot_title(headers.get("BlackTitle")):
            return False

    if cfg.human_only:
        white_name = headers.get("White", "").lower()
        black_name = headers.get("Black", "").lower()
        if "bot" in white_name or "bot" in black_name:
            return False

    base_secs, increment_secs = parse_time_control(headers.get("TimeControl"))
    speed = infer_speed(base_secs, increment_secs, event)
    if cfg.speed and speed != cfg.speed:
        return False
    return True


def estimate_phase(board: chess.Board) -> str:
    piece_values = {
        chess.KNIGHT: 3,
        chess.BISHOP: 3,
        chess.ROOK: 5,
        chess.QUEEN: 9,
    }
    total_non_pawn = 0
    for piece_type, value in piece_values.items():
        total_non_pawn += value * (
            len(board.pieces(piece_type, chess.WHITE)) + len(board.pieces(piece_type, chess.BLACK))
        )

    if board.fullmove_number <= 10 or total_non_pawn >= 40:
        return "opening"
    if total_non_pawn >= 16:
        return "middlegame"
    return "endgame"


def _row_priority(row: dict) -> tuple[int, int]:
    """Prefer non-opening positions and later plies when sampling."""
    phase_rank = {
        "endgame": 0,
        "middlegame": 1,
        "opening": 2,
    }
    return (phase_rank.get(row.get("phase"), 3), -int(row.get("ply", 0)))


def _select_spaced_rows(rows: list[dict], sample_size: int, min_ply_gap: int) -> list[dict]:
    """Select rows greedily while enforcing a minimum ply gap within a game."""
    selected: list[dict] = []
    for row in rows:
        row_ply = int(row["ply"])
        if all(abs(row_ply - int(existing["ply"])) >= min_ply_gap for existing in selected):
            selected.append(row)
            if len(selected) >= sample_size:
                break
    return selected


def _stable_rng(seed: int, game_id: str) -> random.Random:
    digest = hashlib.sha1(f"{seed}:{game_id}".encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def extract_candidates_from_game(
    game: chess.pgn.Game,
    cfg: CandidateExtractionConfig,
) -> list[dict]:
    headers = game.headers
    if not game_is_eligible(game, cfg):
        return []

    game_id = parse_game_id(headers)
    base_secs, increment_secs = parse_time_control(headers.get("TimeControl"))
    speed = infer_speed(base_secs, increment_secs, headers.get("Event"))
    initial_clocks = {
        chess.WHITE: float(base_secs) if base_secs is not None else None,
        chess.BLACK: float(base_secs) if base_secs is not None else None,
    }
    current_clocks = dict(initial_clocks)
    previous_before_clocks = dict(initial_clocks)

    board = game.board()
    eligible_rows: list[dict] = []
    node = game
    ply = 0

    for next_node in game.mainline():
        if next_node.move is None:
            continue
        ply += 1
        mover = board.turn
        move = next_node.move

        player_rating = _safe_int(headers.get("WhiteElo" if mover == chess.WHITE else "BlackElo"))
        opponent_rating = _safe_int(headers.get("BlackElo" if mover == chess.WHITE else "WhiteElo"))
        time_left_before = current_clocks[mover]

        if ply >= max(cfg.skip_first_plies + 1, cfg.min_ply) and ply <= cfg.max_ply:
            row = {
                "game_id": game_id,
                "source_file": str(cfg.pgn_path.name),
                "event": headers.get("Event"),
                "site": headers.get("Site"),
                "utc_date": headers.get("UTCDate") or headers.get("Date"),
                "white_player": headers.get("White"),
                "black_player": headers.get("Black"),
                "white_rating": _safe_int(headers.get("WhiteElo")),
                "black_rating": _safe_int(headers.get("BlackElo")),
                "player_color": "white" if mover == chess.WHITE else "black",
                "player_rating": player_rating,
                "player_rating_bucket": rating_bucket(player_rating, cfg.rating_bucket_size),
                "opponent_rating": opponent_rating,
                "rating_diff": (player_rating - opponent_rating) if player_rating is not None and opponent_rating is not None else None,
                "time_control_raw": headers.get("TimeControl"),
                "speed": speed,
                "initial_time_secs": base_secs,
                "increment_secs": increment_secs,
                "time_left_secs": time_left_before,
                "time_left_ratio": (time_left_before / base_secs) if time_left_before is not None and base_secs else None,
                "time_spent_prev_move_secs": None,
                "clock_available": time_left_before is not None,
                "game_result": headers.get("Result"),
                "termination": headers.get("Termination"),
                "ply": ply,
                "move_number": board.fullmove_number,
                "phase": estimate_phase(board),
                "fen_before": board.fen(),
                "played_move_uci": move.uci(),
                "side_to_move": "white" if mover == chess.WHITE else "black",
            }
            eligible_rows.append(row)

        board.push(move)
        clock_after_move = parse_clock_from_comment(next_node.comment)
        if clock_after_move is not None:
            before_clock = previous_before_clocks[mover]
            if before_clock is not None:
                row_time_spent = max(before_clock - clock_after_move + float(increment_secs or 0), 0.0)
            else:
                row_time_spent = None
            current_clocks[mover] = clock_after_move
            previous_before_clocks[mover] = clock_after_move
            if eligible_rows and eligible_rows[-1]["ply"] == ply:
                eligible_rows[-1]["time_spent_prev_move_secs"] = row_time_spent

        node = next_node

    if not eligible_rows:
        return []

    rng = _stable_rng(cfg.random_seed, game_id)
    sample_size = min(cfg.max_positions_per_game, len(eligible_rows))
    rng.shuffle(eligible_rows)
    eligible_rows.sort(key=_row_priority)
    return _select_spaced_rows(eligible_rows, sample_size=sample_size, min_ply_gap=cfg.min_ply_gap)
