from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from train_catboost_multiclass import get_categorical_features, prepare_xy


TARGET_LABELS = {
    "blunder": {"blunder"},
    "mistake_or_worse": {"mistake", "blunder"},
    "inaccuracy_or_worse": {"inaccuracy", "mistake", "blunder"},
    "good_move": {"good"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a dedicated binary CatBoost model for chess move quality risks.")
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target-name", type=str, choices=sorted(TARGET_LABELS.keys()), required=True)
    parser.add_argument("--iterations", type=int, default=1500)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--l2-leaf-reg", type=float, default=8.0)
    parser.add_argument("--random-strength", type=float, default=1.0)
    parser.add_argument("--bagging-temperature", type=float, default=0.5)
    parser.add_argument("--min-data-in-leaf", type=int, default=50)
    parser.add_argument("--early-stopping-rounds", type=int, default=100)
    parser.add_argument("--drop-board64", action="store_true")
    parser.add_argument("--train-row-limit", type=int, default=None)
    parser.add_argument("--class-weights-json", type=str, default=None)
    parser.add_argument("--auto-class-weights", type=str, default="None")
    return parser.parse_args()


def load_split(path: Path) -> pd.DataFrame:
    return pq.read_table(path).to_pandas()


def make_binary_target(labels: pd.Series, positive_labels: set[str]) -> pd.Series:
    return labels.isin(positive_labels).astype(int)


def compute_ece(y_true, prob, n_bins: int = 15) -> float:
    edges = [idx / n_bins for idx in range(n_bins + 1)]
    total = 0.0
    for left, right in zip(edges[:-1], edges[1:]):
        if right == 1.0:
            mask = (prob >= left) & (prob <= right)
        else:
            mask = (prob >= left) & (prob < right)
        if mask.sum() == 0:
            continue
        acc = float(y_true[mask].mean())
        conf = float(prob[mask].mean())
        total += abs(acc - conf) * (mask.sum() / len(y_true))
    return float(total)


def threshold_metrics(y_true, prob, threshold: float) -> dict:
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    specificity = tn / max(tn + fp, 1)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "specificity": float(specificity),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def best_f1_threshold(y_true, prob) -> dict:
    best = None
    for step in range(2, 99):
        threshold = step / 100.0
        current = threshold_metrics(y_true, prob, threshold)
        if best is None or current["f1"] > best["f1"]:
            best = current
    return best


def binary_metrics(y_true, prob) -> dict:
    return {
        "roc_auc": float(roc_auc_score(y_true, prob)),
        "pr_auc": float(average_precision_score(y_true, prob)),
        "logloss": float(log_loss(y_true, prob, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y_true, prob)),
        "ece_15_bins": compute_ece(y_true, prob, n_bins=15),
    }


def evaluate_split(y_true, prob) -> dict:
    return {
        "binary_metrics": binary_metrics(y_true, prob),
        "threshold_0_5": threshold_metrics(y_true, prob, 0.5),
        "best_f1_threshold": best_f1_threshold(y_true, prob),
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_df = load_split(args.split_dir / "train.parquet")
    valid_df = load_split(args.split_dir / "valid.parquet")
    test_df = load_split(args.split_dir / "test.parquet")

    if args.train_row_limit is not None:
        train_df = train_df.iloc[: args.train_row_limit].copy()

    X_train, y_train_raw = prepare_xy(train_df, drop_board64=args.drop_board64)
    X_valid, y_valid_raw = prepare_xy(valid_df, drop_board64=args.drop_board64)
    X_test, y_test_raw = prepare_xy(test_df, drop_board64=args.drop_board64)

    positive_labels = TARGET_LABELS[args.target_name]
    y_train = make_binary_target(y_train_raw, positive_labels)
    y_valid = make_binary_target(y_valid_raw, positive_labels)
    y_test = make_binary_target(y_test_raw, positive_labels)

    cat_features = get_categorical_features(list(X_train.columns))
    train_pool = Pool(X_train, y_train, cat_features=cat_features)
    valid_pool = Pool(X_valid, y_valid, cat_features=cat_features)
    test_pool = Pool(X_test, y_test, cat_features=cat_features)

    class_weights: Any = None
    if args.class_weights_json:
        parsed = json.loads(args.class_weights_json)
        if not isinstance(parsed, list) or len(parsed) != 2:
            raise SystemExit("class_weights_json must be a JSON list with 2 values for [negative, positive].")
        class_weights = parsed

    model = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="Logloss",
        custom_metric=["AUC", "PRAUC"],
        iterations=args.iterations,
        learning_rate=args.learning_rate,
        depth=args.depth,
        l2_leaf_reg=args.l2_leaf_reg,
        random_strength=args.random_strength,
        bagging_temperature=args.bagging_temperature,
        min_data_in_leaf=args.min_data_in_leaf,
        auto_class_weights=None if args.auto_class_weights.lower() == "none" else args.auto_class_weights,
        class_weights=class_weights,
        use_best_model=True,
        early_stopping_rounds=args.early_stopping_rounds,
        random_seed=17,
        verbose=100,
    )
    model.fit(train_pool, eval_set=valid_pool)

    valid_prob = model.predict_proba(valid_pool)[:, 1]
    test_prob = model.predict_proba(test_pool)[:, 1]

    valid_summary = evaluate_split(y_valid.to_numpy(), valid_prob)
    test_summary = evaluate_split(y_test.to_numpy(), test_prob)
    test_at_valid_best = threshold_metrics(y_test.to_numpy(), test_prob, valid_summary["best_f1_threshold"]["threshold"])

    model_path = args.output_dir / f"{args.target_name}.cbm"
    model.save_model(model_path)

    summary = {
        "split_dir": str(args.split_dir),
        "output_dir": str(args.output_dir),
        "target_name": args.target_name,
        "positive_labels": sorted(positive_labels),
        "rows": {
            "train": len(train_df),
            "valid": len(valid_df),
            "test": len(test_df),
        },
        "positive_rate": {
            "train": float(y_train.mean()),
            "valid": float(y_valid.mean()),
            "test": float(y_test.mean()),
        },
        "drop_board64": args.drop_board64,
        "feature_count": len(X_train.columns),
        "categorical_feature_count": len(cat_features),
        "categorical_features": cat_features,
        "params": model.get_all_params(),
        "best_iteration": model.get_best_iteration(),
        "best_score": model.get_best_score(),
        "valid_summary": valid_summary,
        "test_summary": test_summary,
        "test_at_valid_best_threshold": test_at_valid_best,
    }
    summary_path = args.output_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
