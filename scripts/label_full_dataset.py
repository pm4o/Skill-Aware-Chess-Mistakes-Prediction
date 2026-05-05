from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import chess
import pyarrow as pa
import pyarrow.parquet as pq


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Label merged candidate positions with Stockfish.")
    parser.add_argument("--input-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stockfish-path", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--depth", type=int, default=18)
    parser.add_argument("--fallback-depth", type=int, default=17)
    parser.add_argument("--multipv", type=int, default=5)
    parser.add_argument("--hash-mb", type=int, default=128)
    parser.add_argument("--rows-per-shard", type=int, default=10000)
    parser.add_argument("--start-row", type=int, default=0)
    parser.add_argument("--limit-rows", type=int, default=None)
    return parser.parse_args()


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
        return parse_info_lines(lines)

    def analyse_searchmove(self, fen: str, move_uci: str, depth: int) -> dict | None:
        self._send(f"position fen {fen}")
        self._send("isready")
        self._read_until("readyok")
        self._send("setoption name MultiPV value 1")
        self._send(f"go depth {depth} searchmoves {move_uci}")
        lines = self._read_until("bestmove")
        infos = parse_info_lines(lines)
        return infos[0] if infos else None


def parse_info_lines(lines: list[str]) -> list[dict]:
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
            "pv_uci": " ".join(pv[:12]) if pv else None,
        }
    return [results[k] for k in sorted(results)]


def score_to_cp_like(score_type: str, score_value: int) -> tuple[int, bool, int | None]:
    if score_type == "cp":
        return score_value, False, None
    sign = 1 if score_value > 0 else -1
    return sign * (10000 - 100 * min(abs(score_value), 50)), True, score_value


def build_move_quality(eval_loss_cp: int | None) -> tuple[bool | None, bool | None, bool | None, bool | None, str | None]:
    if eval_loss_cp is None:
        return None, None, None, None, None
    if eval_loss_cp < 50:
        return True, False, False, False, "good"
    if eval_loss_cp < 150:
        return False, True, False, False, "inaccuracy"
    if eval_loss_cp < 350:
        return False, False, True, False, "mistake"
    return False, False, False, True, "blunder"


def analyze_position(row: dict, engine: UciEngine, depth: int, fallback_depth: int, multipv: int) -> dict:
    played_move = row["played_move_uci"]

    top_infos = engine.analyse_topk(row["fen_before"], depth=depth, multipv=multipv)
    top_moves = []
    top_scores = []
    top_is_mate = []
    top_mate_distance = []
    top_pvs = []
    for info in top_infos:
        cp_like, is_mate, mate_distance = score_to_cp_like(info["score_type"], info["score_value"])
        top_moves.append(info["move_uci"])
        top_scores.append(cp_like)
        top_is_mate.append(is_mate)
        top_mate_distance.append(mate_distance)
        top_pvs.append(info["pv_uci"])

    best_eval_cp = top_scores[0] if top_scores else None
    second_eval_cp = top_scores[1] if len(top_scores) > 1 else None
    if played_move in top_moves:
        played_idx = top_moves.index(played_move)
        played_eval_cp = top_scores[played_idx]
        played_eval_from_topk = True
        played_is_mate = top_is_mate[played_idx]
        played_mate_distance = top_mate_distance[played_idx]
        fallback_used = False
    else:
        fallback = engine.analyse_searchmove(row["fen_before"], played_move, depth=fallback_depth)
        if fallback is not None:
            played_eval_cp, played_is_mate, played_mate_distance = score_to_cp_like(
                fallback["score_type"], fallback["score_value"]
            )
        else:
            played_eval_cp, played_is_mate, played_mate_distance = None, False, None
        played_eval_from_topk = False
        fallback_used = True

    raw_loss_cp = None if best_eval_cp is None or played_eval_cp is None else best_eval_cp - played_eval_cp
    clipped_loss_cp = None
    if raw_loss_cp is not None:
        clipped_loss_cp = 0 if raw_loss_cp <= 20 else max(raw_loss_cp, 0)

    is_good_move, is_inaccuracy, is_mistake, is_blunder, move_quality_class = build_move_quality(clipped_loss_cp)

    good_thresholds = [50, 100]
    num_good_50 = 0
    num_good_100 = 0
    if best_eval_cp is not None:
        for score in top_scores:
            if score is None:
                continue
            delta = best_eval_cp - score
            if delta <= good_thresholds[0]:
                num_good_50 += 1
            if delta <= good_thresholds[1]:
                num_good_100 += 1

    return {
        **row,
        "sf_depth": depth,
        "sf_fallback_depth": fallback_depth,
        "sf_multipv": multipv,
        "sf_best_move_uci": top_moves[0] if top_moves else None,
        "sf_best_eval_cp": best_eval_cp,
        "sf_second_eval_cp": second_eval_cp,
        "sf_eval_gap_top1_top2_cp": (best_eval_cp - second_eval_cp)
        if best_eval_cp is not None and second_eval_cp is not None
        else None,
        "sf_top_moves_uci": "|".join(move for move in top_moves if move),
        "sf_top_evals_cp": "|".join(str(score) for score in top_scores if score is not None),
        "sf_top_pvs_uci": " || ".join(pv for pv in top_pvs if pv),
        "sf_num_good_moves_50cp": num_good_50,
        "sf_num_reasonable_moves_100cp": num_good_100,
        "sf_played_eval_cp": played_eval_cp,
        "sf_played_eval_from_topk": played_eval_from_topk,
        "sf_played_is_mate": played_is_mate,
        "sf_played_mate_distance": played_mate_distance,
        "sf_top1_is_mate": top_is_mate[0] if top_is_mate else False,
        "sf_top1_mate_distance": top_mate_distance[0] if top_mate_distance else None,
        "sf_played_in_topk": played_move in top_moves,
        "sf_played_topk_rank": (top_moves.index(played_move) + 1) if played_move in top_moves else None,
        "sf_fallback_used": fallback_used,
        "eval_loss_raw_cp": raw_loss_cp,
        "eval_loss_cp": clipped_loss_cp,
        "is_best_move": top_moves[0] == played_move if top_moves else False,
        "is_good_move": is_good_move,
        "is_inaccuracy": is_inaccuracy,
        "is_mistake": is_mistake,
        "is_blunder": is_blunder,
        "move_quality_class": move_quality_class,
    }


def load_rows(input_path: Path, start_row: int, limit_rows: int | None) -> list[dict]:
    table = pq.read_table(input_path)
    if limit_rows is None:
        return table.slice(start_row).to_pylist()
    return table.slice(start_row, limit_rows).to_pylist()


def write_shard(rows: list[dict], output_dir: Path, shard_index: int) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"labeled_{shard_index:03d}.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def process_chunk(
    chunk_rows: list[dict],
    stockfish_path: Path,
    depth: int,
    fallback_depth: int,
    multipv: int,
    hash_mb: int,
) -> tuple[list[dict], dict]:
    engine = UciEngine(stockfish_path, threads=1, hash_mb=hash_mb)
    results: list[dict] = []
    topk_hits = 0
    fallback_count = 0
    try:
        for row in chunk_rows:
            labeled = analyze_position(row, engine, depth=depth, fallback_depth=fallback_depth, multipv=multipv)
            results.append(labeled)
            topk_hits += int(labeled["sf_played_in_topk"])
            fallback_count += int(labeled["sf_fallback_used"])
    finally:
        engine.close()
    return results, {"rows": len(results), "topk_hits": topk_hits, "fallback_count": fallback_count}


def main() -> None:
    args = parse_args()
    rows = load_rows(args.input_path, args.start_row, args.limit_rows)
    total_rows = len(rows)
    if total_rows == 0:
        raise SystemExit("No rows selected for labeling.")

    started = time.perf_counter()
    shard_rows = args.rows_per_shard
    shard_index = args.start_row // shard_rows
    output_paths: list[str] = []
    stats_rows = 0
    stats_topk_hits = 0
    stats_fallback = 0

    chunk_size = args.workers
    futures = []
    buffer: list[dict] = []

    with ThreadPoolExecutor(max_workers=args.workers, thread_name_prefix="sflabel") as executor:
        for offset in range(0, total_rows, chunk_size):
            chunk = rows[offset : offset + chunk_size]
            futures.append(
                executor.submit(
                    process_chunk,
                    chunk,
                    args.stockfish_path,
                    args.depth,
                    args.fallback_depth,
                    args.multipv,
                    args.hash_mb,
                )
            )

        for future in as_completed(futures):
            labeled_rows, stats = future.result()
            buffer.extend(labeled_rows)
            stats_rows += stats["rows"]
            stats_topk_hits += stats["topk_hits"]
            stats_fallback += stats["fallback_count"]

            while len(buffer) >= shard_rows:
                shard = buffer[:shard_rows]
                buffer = buffer[shard_rows:]
                path = write_shard(shard, args.output_dir, shard_index)
                output_paths.append(str(path))
                shard_index += 1

    if buffer:
        path = write_shard(buffer, args.output_dir, shard_index)
        output_paths.append(str(path))

    elapsed = time.perf_counter() - started
    summary = {
        "input_path": str(args.input_path),
        "output_dir": str(args.output_dir),
        "rows_labeled": stats_rows,
        "workers": args.workers,
        "depth": args.depth,
        "fallback_depth": args.fallback_depth,
        "multipv": args.multipv,
        "rows_per_shard": args.rows_per_shard,
        "elapsed_sec": elapsed,
        "positions_per_sec": (stats_rows / elapsed) if elapsed > 0 else None,
        "topk_hit_rate": (stats_topk_hits / stats_rows) if stats_rows else None,
        "fallback_rate": (stats_fallback / stats_rows) if stats_rows else None,
        "output_files": output_paths,
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
