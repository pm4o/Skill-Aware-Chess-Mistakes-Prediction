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
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize


DISPLAY_CLASS_ORDER = ["good", "inaccuracy", "mistake", "blunder"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train first CatBoost multiclass model without CV.")
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--loss-function", type=str, default="MultiClass")
    parser.add_argument("--eval-metric", type=str, default=None)
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--l2-leaf-reg", type=float, default=8.0)
    parser.add_argument("--random-strength", type=float, default=1.0)
    parser.add_argument("--bagging-temperature", type=float, default=0.5)
    parser.add_argument("--min-data-in-leaf", type=int, default=50)
    parser.add_argument("--early-stopping-rounds", type=int, default=200)
    parser.add_argument("--auto-class-weights", type=str, default="Balanced")
    parser.add_argument("--class-weights-json", type=str, default=None)
    parser.add_argument("--drop-board64", action="store_true")
    parser.add_argument("--train-row-limit", type=int, default=None)
    return parser.parse_args()


def load_split(path: Path) -> pd.DataFrame:
    return pq.read_table(path).to_pandas()


def get_categorical_features(columns: list[str]) -> list[str]:
    board64 = [col for col in columns if col.startswith("sq_")]
    cats = ["player_color", "phase"] + board64
    return [col for col in cats if col in columns]


def prepare_xy(df: pd.DataFrame, drop_board64: bool = False):
    y = df["move_quality_class"].copy()
    X = df.drop(columns=["move_quality_class", "game_id"])
    if drop_board64:
        board_cols = [col for col in X.columns if col.startswith("sq_")]
        if board_cols:
            X = X.drop(columns=board_cols)
    return X, y


def reorder_and_normalize_proba(pred_proba, proba_class_order, display_class_order):
    proba_reorder = [proba_class_order.index(label) for label in display_class_order]
    pred_proba = pred_proba[:, proba_reorder]
    row_sums = pred_proba.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0.0] = 1.0
    pred_proba = pred_proba / row_sums
    return pred_proba


def labels_from_proba(pred_proba, display_class_order):
    pred_idx = pred_proba.argmax(axis=1)
    return [display_class_order[idx] for idx in pred_idx]


def multiclass_metrics(y_true, pred_proba, display_class_order):
    class_to_idx = {label: idx for idx, label in enumerate(display_class_order)}
    y_true_idx = [class_to_idx[label] for label in y_true]
    pred_labels = labels_from_proba(pred_proba, display_class_order)
    y_pred_idx = [class_to_idx[label] for label in pred_labels]
    y_true_bin = label_binarize(y_true_idx, classes=list(range(len(display_class_order))))
    metrics = {
        "accuracy": float(accuracy_score(y_true_idx, y_pred_idx)),
        "macro_f1": float(f1_score(y_true_idx, y_pred_idx, average="macro")),
        "weighted_f1": float(f1_score(y_true_idx, y_pred_idx, average="weighted")),
        "multiclass_logloss": float(log_loss(y_true_idx, pred_proba, labels=list(range(len(display_class_order))))),
        "roc_auc_ovr_macro": float(roc_auc_score(y_true_bin, pred_proba, average="macro", multi_class="ovr")),
        "roc_auc_ovr_weighted": float(roc_auc_score(y_true_bin, pred_proba, average="weighted", multi_class="ovr")),
        "pr_auc_ovr_macro": float(average_precision_score(y_true_bin, pred_proba, average="macro")),
        "pr_auc_ovr_weighted": float(average_precision_score(y_true_bin, pred_proba, average="weighted")),
        "confusion_matrix": confusion_matrix(y_true, pred_labels, labels=display_class_order).tolist(),
        "classification_report": classification_report(
            y_true, pred_labels, labels=display_class_order, output_dict=True
        ),
    }
    return metrics


def save_feature_importance(model: CatBoostClassifier, feature_names: list[str], output_path: Path) -> None:
    scores = model.get_feature_importance()
    frame = pd.DataFrame({"feature": feature_names, "importance": scores}).sort_values("importance", ascending=False)
    frame.to_csv(output_path, index=False)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    eval_metric = args.eval_metric or args.loss_function

    train_df = load_split(args.split_dir / "train.parquet")
    valid_df = load_split(args.split_dir / "valid.parquet")
    test_df = load_split(args.split_dir / "test.parquet")

    if args.train_row_limit is not None:
        train_df = train_df.iloc[: args.train_row_limit].copy()

    X_train, y_train = prepare_xy(train_df, drop_board64=args.drop_board64)
    X_valid, y_valid = prepare_xy(valid_df, drop_board64=args.drop_board64)
    X_test, y_test = prepare_xy(test_df, drop_board64=args.drop_board64)

    cat_features = get_categorical_features(list(X_train.columns))

    train_pool = Pool(X_train, y_train, cat_features=cat_features)
    valid_pool = Pool(X_valid, y_valid, cat_features=cat_features)
    test_pool = Pool(X_test, y_test, cat_features=cat_features)

    class_weights: Any = None
    if args.class_weights_json:
        parsed = json.loads(args.class_weights_json)
        if not isinstance(parsed, list) or len(parsed) != len(DISPLAY_CLASS_ORDER):
            raise SystemExit("class_weights_json must be a JSON list with 4 values in DISPLAY_CLASS_ORDER.")
        class_weights = parsed

    model = CatBoostClassifier(
        loss_function=args.loss_function,
        eval_metric=eval_metric,
        custom_metric=["Accuracy", "TotalF1:average=Macro", "TotalF1:average=Weighted"],
        classes_count=4,
        class_names=DISPLAY_CLASS_ORDER,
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

    proba_class_order = list(model.classes_)

    valid_proba_raw = model.predict_proba(valid_pool)
    test_proba_raw = model.predict_proba(test_pool)
    valid_proba = reorder_and_normalize_proba(valid_proba_raw, proba_class_order, DISPLAY_CLASS_ORDER)
    test_proba = reorder_and_normalize_proba(test_proba_raw, proba_class_order, DISPLAY_CLASS_ORDER)

    valid_metrics = multiclass_metrics(y_valid, valid_proba, DISPLAY_CLASS_ORDER)
    test_metrics = multiclass_metrics(y_test, test_proba, DISPLAY_CLASS_ORDER)

    model_path = args.output_dir / "catboost_multiclass_v1.cbm"
    model.save_model(model_path)
    save_feature_importance(model, list(X_train.columns), args.output_dir / "feature_importance.csv")

    summary = {
        "split_dir": str(args.split_dir),
        "output_dir": str(args.output_dir),
        "rows": {
            "train": len(train_df),
            "valid": len(valid_df),
            "test": len(test_df),
        },
        "drop_board64": args.drop_board64,
        "feature_count": len(X_train.columns),
        "categorical_feature_count": len(cat_features),
        "categorical_features": cat_features,
        "display_class_order": DISPLAY_CLASS_ORDER,
        "proba_class_order": proba_class_order,
        "params": model.get_all_params(),
        "best_iteration": model.get_best_iteration(),
        "best_score": model.get_best_score(),
        "valid_metrics": valid_metrics,
        "test_metrics": test_metrics,
    }
    summary_path = args.output_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
