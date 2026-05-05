from __future__ import annotations


def compute_eval_loss(best_eval_cp: int | None, played_eval_cp: int | None) -> int | None:
    if best_eval_cp is None or played_eval_cp is None:
        return None
    return max(best_eval_cp - played_eval_cp, 0)


def classify_move(eval_loss_cp: int | None) -> str | None:
    if eval_loss_cp is None:
        return None
    if eval_loss_cp < 50:
        return "good"
    if eval_loss_cp < 150:
        return "inaccuracy"
    if eval_loss_cp < 300:
        return "mistake"
    return "blunder"


def build_targets(
    best_eval_cp: int | None,
    played_eval_cp: int | None,
    best_move_uci: str | None,
    played_move_uci: str,
) -> dict:
    eval_loss_cp = compute_eval_loss(best_eval_cp, played_eval_cp)
    move_quality_class = classify_move(eval_loss_cp)
    return {
        "eval_loss_cp": eval_loss_cp,
        "is_best_move": best_move_uci == played_move_uci if best_move_uci else False,
        "is_good_move": eval_loss_cp is not None and eval_loss_cp < 50,
        "is_inaccuracy": move_quality_class == "inaccuracy",
        "is_mistake": eval_loss_cp is not None and eval_loss_cp >= 150,
        "is_blunder": eval_loss_cp is not None and eval_loss_cp >= 300,
        "move_quality_class": move_quality_class,
    }
