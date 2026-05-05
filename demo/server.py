from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from collections import OrderedDict
from copy import deepcopy
from threading import Lock
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import chess
import pandas as pd
from catboost import CatBoostClassifier, Pool

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from chess_quality.features import compute_board_features


HOST = "127.0.0.1"
PORT = 8008
ENGINE_DEPTH = 18
ENGINE_MULTIPV = 5
MODEL_FEATURES_PATH = PROJECT_ROOT / "data" / "prepared" / "train_ready_multiclass_v1.summary.json"
DEMO_FEATURES_PATH = PROJECT_ROOT / "demo" / "model_schema.json"
MULTICLASS_MODEL_DIR = PROJECT_ROOT / "data" / "models" / "catboost_multiclass_v2_fast"
BLUNDER_MODEL_DIR = PROJECT_ROOT / "data" / "models" / "catboost_binary_blunder_v1_base"
MISTAKE_MODEL_DIR = PROJECT_ROOT / "data" / "models" / "catboost_binary_mistake_v1_base"
DEFAULT_STOCKFISH_PATH = PROJECT_ROOT / "tools" / "stockfish" / "current" / "stockfish" / "stockfish-windows-x86-64-avx2.exe"
ENGINE_HASH_MB = 128
PREDICTION_CACHE_SIZE = 128


def safe_log1p(value):
    if value is None:
        return None
    return math.log1p(max(value, 0))


def safe_div(numerator, denominator):
    if numerator is None or denominator in (None, 0):
        return None
    return numerator / denominator


def clip_eval(value, bound=1500):
    if value is None:
        return None
    return max(-bound, min(bound, value))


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


def parse_time_value(value, field_name: str) -> float:
    if value is None or value == "":
        raise ValueError(f"{field_name} is required.")
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if ":" in text:
        parts = text.split(":")
        if len(parts) != 2:
            raise ValueError(f"{field_name} must be like 90 or 1:30.")
        minutes = int(parts[0])
        seconds = int(parts[1])
        if seconds < 0 or seconds >= 60:
            raise ValueError(f"{field_name} seconds must be between 0 and 59.")
        return float(minutes * 60 + seconds)
    return float(text)


def compute_derived_chess_features(board_features: dict) -> dict:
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


def compute_board64_features(board: chess.Board) -> dict:
    own_color = board.turn
    values = {f"sq_{chess.square_name(square)}": "empty" for square in chess.SQUARES}

    piece_names = {
        chess.PAWN: "pawn",
        chess.KNIGHT: "knight",
        chess.BISHOP: "bishop",
        chess.ROOK: "rook",
        chess.QUEEN: "queen",
        chess.KING: "king",
    }

    for square, piece in board.piece_map().items():
        if own_color == chess.WHITE:
            canonical_square = square
        else:
            file_idx = chess.square_file(square)
            rank_idx = chess.square_rank(square)
            canonical_square = chess.square(7 - file_idx, 7 - rank_idx)

        prefix = "own" if piece.color == own_color else "opp"
        values[f"sq_{chess.square_name(canonical_square)}"] = f"{prefix}_{piece_names[piece.piece_type]}"

    return values


def compute_time_features(time_left_secs: float, initial_time_secs: float, increment_secs: float, prev_move_secs, legal_moves_count: int):
    time_left_ratio = safe_div(time_left_secs, initial_time_secs)
    return {
        "time_left_ratio": time_left_ratio,
        "log_time_left": safe_log1p(time_left_secs),
        "log_initial_time": safe_log1p(initial_time_secs),
        "log_prev_move_time": safe_log1p(prev_move_secs),
        "is_increment_game": bool(increment_secs > 0),
        "is_low_time_60": bool(time_left_secs <= 60),
        "is_low_time_30": bool(time_left_secs <= 30),
        "is_low_time_15": bool(time_left_secs <= 15),
        "is_low_time_10": bool(time_left_secs <= 10),
        "is_low_time_5": bool(time_left_secs <= 5),
        "is_low_time_3": bool(time_left_secs <= 3),
        "effective_time_buffer": time_left_secs + 10 * increment_secs,
        "is_hard_flag_no_increment": bool(increment_secs == 0 and time_left_secs <= 10),
        "time_per_legal_move": safe_div(time_left_secs, legal_moves_count),
        "time_pressure_index": safe_div(time_left_ratio, legal_moves_count),
    }


def parse_engine_info_lines(lines: list[str]) -> list[dict]:
    results: dict[int, dict] = {}
    for line in lines:
        if not line.startswith("info ") or " score " not in line or " pv " not in line:
            continue
        parts = line.split()
        if "multipv" not in parts:
            continue
        mpv = int(parts[parts.index("multipv") + 1])
        score_idx = parts.index("score")
        score_type = parts[score_idx + 1]
        score_value = int(parts[score_idx + 2])
        pv_idx = parts.index("pv")
        pv = parts[pv_idx + 1 :]
        results[mpv] = {
            "multipv": mpv,
            "score_type": score_type,
            "score_value": score_value,
            "move_uci": pv[0] if pv else None,
        }
    return [results[key] for key in sorted(results)]


def score_to_cp_like_from_uci(score_type: str, score_value: int) -> tuple[int, bool, int | None]:
    if score_type == "cp":
        return score_value, False, None
    sign = 1 if score_value > 0 else -1
    return sign * (10000 - 100 * min(abs(score_value), 50)), True, score_value


class UciEngine:
    def __init__(self, exe_path: Path, threads: int, hash_mb: int):
        self.proc = subprocess.Popen(
            [str(exe_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._send("uci")
        self._read_until("uciok")
        self._send(f"setoption name Threads value {threads}")
        self._send(f"setoption name Hash value {hash_mb}")
        self._send("isready")
        self._read_until("readyok")

    def close(self) -> None:
        if self.proc.poll() is None:
            self._send("quit")
            self.proc.communicate(timeout=5)

    def _send(self, command: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(command + "\n")
        self.proc.stdin.flush()

    def _read_until(self, token: str) -> list[str]:
        assert self.proc.stdout is not None
        lines: list[str] = []
        while True:
            line = self.proc.stdout.readline()
            if not line:
                break
            line = line.rstrip("\n")
            lines.append(line)
            if token in line:
                return lines
        return lines

    def analyse_topk(self, fen: str, depth: int, multipv: int) -> list[dict]:
        self._send(f"position fen {fen}")
        self._send("isready")
        self._read_until("readyok")
        self._send(f"setoption name MultiPV value {multipv}")
        self._send(f"go depth {depth}")
        lines = self._read_until("bestmove")
        return parse_engine_info_lines(lines)


def compute_engine_features(engine: UciEngine, board: chess.Board) -> dict:
    multipv = min(ENGINE_MULTIPV, max(1, board.legal_moves.count()))
    info = engine.analyse_topk(board.fen(), depth=ENGINE_DEPTH, multipv=multipv)

    scored_lines = []
    for line in info:
        cp_like, is_mate, mate_distance = score_to_cp_like_from_uci(line["score_type"], line["score_value"])
        scored_lines.append(
            {
                "move": line["move_uci"],
                "eval_cp": cp_like,
                "is_mate": is_mate,
                "mate_distance": mate_distance,
            }
        )

    top_evals = [clip_eval(line["eval_cp"]) for line in scored_lines if line["eval_cp"] is not None]
    best_eval = top_evals[0] if len(top_evals) >= 1 else None
    second_eval = top_evals[1] if len(top_evals) >= 2 else None
    top3 = top_evals[2] if len(top_evals) >= 3 else None
    top5 = top_evals[4] if len(top_evals) >= 5 else None

    top5_mean = None
    top5_std = None
    top5_range = None
    gap_top1_top3 = None
    gap_top1_top5 = None
    within_30 = 0
    within_70 = 0
    within_150 = 0

    if top_evals:
        top5_mean = sum(top_evals) / len(top_evals)
        variance = sum((value - top5_mean) ** 2 for value in top_evals) / len(top_evals)
        top5_std = math.sqrt(variance)
        top5_range = max(top_evals) - min(top_evals)
        if best_eval is not None:
            for value in top_evals:
                delta = best_eval - value
                if delta <= 30:
                    within_30 += 1
                if delta <= 70:
                    within_70 += 1
                if delta <= 150:
                    within_150 += 1
    if best_eval is not None and top3 is not None:
        gap_top1_top3 = best_eval - top3
    if best_eval is not None and top5 is not None:
        gap_top1_top5 = best_eval - top5

    num_good = 0
    num_reasonable = 0
    if best_eval is not None:
        num_good = sum(1 for value in top_evals if best_eval - value <= 50)
        num_reasonable = sum(1 for value in top_evals if best_eval - value <= 100)

    top1_line = scored_lines[0] if scored_lines else {}
    return {
        "sf_best_eval_cp_clipped": best_eval,
        "sf_second_eval_cp_clipped": second_eval,
        "sf_best_eval_abs": abs(best_eval) if best_eval is not None else None,
        "sf_second_eval_abs": abs(second_eval) if second_eval is not None else None,
        "sf_eval_gap_top1_top2_cp": (best_eval - second_eval) if best_eval is not None and second_eval is not None else None,
        "sf_num_good_moves_50cp": num_good,
        "sf_num_reasonable_moves_100cp": num_reasonable,
        "sf_top1_is_mate": bool(top1_line.get("is_mate", False)),
        "sf_top1_mate_distance": top1_line.get("mate_distance"),
        "sf_gap_top1_top3": gap_top1_top3,
        "sf_gap_top1_top5": gap_top1_top5,
        "sf_top5_mean_eval": top5_mean,
        "sf_top5_std_eval": top5_std,
        "sf_top5_range": top5_range,
        "sf_num_moves_within_30cp": within_30,
        "sf_num_moves_within_70cp": within_70,
        "sf_num_moves_within_150cp": within_150,
        "engine_top_lines": scored_lines,
    }


class Predictor:
    def __init__(self) -> None:
        summary_path = MODEL_FEATURES_PATH if MODEL_FEATURES_PATH.exists() else DEMO_FEATURES_PATH
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        self.multiclass_feature_columns = summary["feature_columns"]
        self.binary_feature_columns = [column for column in self.multiclass_feature_columns if not column.startswith("sq_")]
        self.multiclass_cat_features = [
            column
            for column in self.multiclass_feature_columns
            if column in ("player_color", "phase") or column.startswith("sq_")
        ]
        self.binary_cat_features = [column for column in ("player_color", "phase") if column in self.binary_feature_columns]

        self.multiclass = CatBoostClassifier()
        self.multiclass.load_model(MULTICLASS_MODEL_DIR / "catboost_multiclass_v2_fast.cbm")
        self.multiclass_class_order = list(self.multiclass.classes_)
        self.multiclass_display_order = ["good", "inaccuracy", "mistake", "blunder"]
        self.multiclass_reorder = [self.multiclass_class_order.index(label) for label in self.multiclass_display_order]

        self.blunder = CatBoostClassifier()
        self.blunder.load_model(BLUNDER_MODEL_DIR / "blunder.cbm")
        self.blunder_threshold = 0.19

        self.mistake = CatBoostClassifier()
        self.mistake.load_model(MISTAKE_MODEL_DIR / "mistake_or_worse.cbm")
        self.mistake_threshold = 0.23
        self.cache: OrderedDict[str, dict] = OrderedDict()
        self.engine_lock = Lock()

        stockfish_path = Path(os.environ.get("STOCKFISH_PATH", str(DEFAULT_STOCKFISH_PATH)))
        if not stockfish_path.exists():
            raise FileNotFoundError(
                "Stockfish executable not found. Set STOCKFISH_PATH or place the binary at "
                f"{stockfish_path}"
            )
        self.engine = UciEngine(stockfish_path, threads=1, hash_mb=ENGINE_HASH_MB)

    def _cache_key(self, payload: dict) -> str:
        normalized = {
            "fen": str(payload.get("fen", "")).strip(),
            "rating": payload.get("rating"),
            "opponent_rating": payload.get("opponent_rating"),
            "time_left": payload.get("time_left"),
            "increment": payload.get("increment", 0),
            "initial_time": payload.get("initial_time"),
            "prev_move_time": payload.get("prev_move_time"),
        }
        return json.dumps(normalized, sort_keys=True, ensure_ascii=True)

    def _remember(self, cache_key: str, result: dict) -> None:
        self.cache[cache_key] = deepcopy(result)
        self.cache.move_to_end(cache_key)
        while len(self.cache) > PREDICTION_CACHE_SIZE:
            self.cache.popitem(last=False)

    def build_feature_row(self, payload: dict) -> tuple[dict, dict]:
        fen = str(payload.get("fen", "")).strip()
        if not fen:
            raise ValueError("FEN is required.")
        board = chess.Board(fen)

        player_rating = int(payload.get("rating"))
        opponent_rating_raw = payload.get("opponent_rating")
        opponent_rating = player_rating if opponent_rating_raw in (None, "") else int(opponent_rating_raw)

        time_left_secs = parse_time_value(payload.get("time_left"), "Clock time")
        increment_raw = payload.get("increment", 0)
        increment_secs = 0.0 if increment_raw in (None, "") else parse_time_value(increment_raw, "Increment")
        initial_time_raw = payload.get("initial_time")
        if initial_time_raw in (None, ""):
            initial_time_secs = time_left_secs
            used_initial_default = True
        else:
            initial_time_secs = parse_time_value(initial_time_raw, "Initial time")
            used_initial_default = False
        prev_move_raw = payload.get("prev_move_time")
        prev_move_secs = None if prev_move_raw in (None, "") else parse_time_value(prev_move_raw, "Previous move time")

        board_features = compute_board_features(board)
        derived_chess = compute_derived_chess_features(board_features)
        board64_features = compute_board64_features(board)
        time_features = compute_time_features(
            time_left_secs=time_left_secs,
            initial_time_secs=initial_time_secs,
            increment_secs=increment_secs,
            prev_move_secs=prev_move_secs,
            legal_moves_count=board_features["legal_moves_count"],
        )
        with self.engine_lock:
            engine_features = compute_engine_features(self.engine, board)

        fullmove = board.fullmove_number
        ply = 2 * (fullmove - 1) + (0 if board.turn == chess.WHITE else 1)

        row = {
            "player_rating": player_rating,
            "opponent_rating": opponent_rating,
            "rating_diff": player_rating - opponent_rating,
            "rating_avg": (player_rating + opponent_rating) / 2,
            "player_color": "white" if board.turn == chess.WHITE else "black",
            "phase": estimate_phase(board),
            "initial_time_secs": initial_time_secs,
            "increment_secs": increment_secs,
            "time_left_secs": time_left_secs,
            "time_left_ratio": time_features["time_left_ratio"],
            "time_spent_prev_move_secs": prev_move_secs,
            "ply": ply,
            **time_features,
            **board_features,
            **derived_chess,
            **board64_features,
            **{k: v for k, v in engine_features.items() if k != "engine_top_lines"},
        }

        feature_row = {column: row.get(column) for column in self.multiclass_feature_columns}
        meta = {
            "phase": row["phase"],
            "side_to_move": row["player_color"],
            "ply": ply,
            "used_initial_time_default": used_initial_default,
            "engine_top_lines": engine_features["engine_top_lines"],
        }
        return feature_row, meta

    def predict(self, payload: dict) -> dict:
        cache_key = self._cache_key(payload)
        cached = self.cache.get(cache_key)
        if cached is not None:
            self.cache.move_to_end(cache_key)
            result = deepcopy(cached)
            result["meta"]["cache_hit"] = True
            return result

        started = time.perf_counter()
        feature_row, meta = self.build_feature_row(payload)
        multiclass_frame = pd.DataFrame([feature_row], columns=self.multiclass_feature_columns)
        binary_frame = multiclass_frame[self.binary_feature_columns].copy()
        multiclass_pool = Pool(multiclass_frame, cat_features=self.multiclass_cat_features)
        binary_pool = Pool(binary_frame, cat_features=self.binary_cat_features)

        multiclass_proba = self.multiclass.predict_proba(multiclass_pool)[0]
        multiclass_proba = [multiclass_proba[idx] for idx in self.multiclass_reorder]
        multiclass = {
            label: float(prob)
            for label, prob in zip(self.multiclass_display_order, multiclass_proba)
        }

        blunder_prob = float(self.blunder.predict_proba(binary_pool)[0, 1])
        mistake_prob = float(self.mistake.predict_proba(binary_pool)[0, 1])

        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        result = {
            "multiclass": multiclass,
            "binary": {
                "blunder_probability": blunder_prob,
                "blunder_threshold": self.blunder_threshold,
                "blunder_alert": blunder_prob >= self.blunder_threshold,
                "mistake_or_worse_probability": mistake_prob,
                "mistake_or_worse_threshold": self.mistake_threshold,
                "mistake_or_worse_alert": mistake_prob >= self.mistake_threshold,
            },
            "meta": {
                **meta,
                "cache_hit": False,
                "inference_ms": elapsed_ms,
                "engine_depth": ENGINE_DEPTH,
                "engine_multipv": ENGINE_MULTIPV,
            },
        }
        self._remember(cache_key, result)
        return result

    def close(self) -> None:
        self.engine.close()


_PREDICTOR: Predictor | None = None
_PREDICTOR_LOCK = Lock()


def get_predictor() -> Predictor:
    global _PREDICTOR
    if _PREDICTOR is None:
        with _PREDICTOR_LOCK:
            if _PREDICTOR is None:
                _PREDICTOR = Predictor()
    return _PREDICTOR


class DemoHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(Path(__file__).resolve().parent / "static"), **kwargs)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/health":
            self._send_json({"status": "ok"})
            return
        if parsed.path == "/":
            self.path = "/index.html"
        return super().do_GET()

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/api/predict":
            self.send_error(HTTPStatus.NOT_FOUND, "Unknown endpoint.")
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(content_length)
            payload = json.loads(raw.decode("utf-8"))
            result = get_predictor().predict(payload)
            self._send_json({"ok": True, "result": result})
        except ValueError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self._send_json({"ok": False, "error": f"Internal error: {exc}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    def log_message(self, fmt, *args):
        print(f"[demo] {self.address_string()} - {fmt % args}")

    def _send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), DemoHandler)
    print(f"Demo server running at http://{HOST}:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if _PREDICTOR is not None:
            _PREDICTOR.close()


if __name__ == "__main__":
    main()
