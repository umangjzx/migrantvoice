"""
Phase I -- Concept 1: Language Identification.
Trains the ML LID classifier on train.csv, evaluates rule-based vs ML on
dev.csv and test.csv, and reports accuracy broken down by noisy/clean and
romanised/native subsets (the "reliability" axis the rubric asks for, on
top of raw accuracy).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from config import PROC_DIR, MODEL_DIR, METRIC_DIR, FIG_DIR, TAB_DIR, LID_LABELS  # noqa: E402
from src.lid import rule_based_lid, MLLidClassifier  # noqa: E402
from src.evaluation.lid_eval import evaluate_predictions, plot_confusion, save_metrics  # noqa: E402


def subset_accuracy(df: pd.DataFrame, pred_col: str) -> dict:
    out = {}
    for flag, name in [("is_noisy", "noisy"), ("is_romanised", "romanised")]:
        for val, tag in [(True, name), (False, f"not_{name}")]:
            part = df[df[flag] == val]
            if len(part):
                out[tag] = float((part[pred_col] == part["lang"]).mean())
    return out


def main():
    train = pd.read_csv(PROC_DIR / "train.csv")
    dev = pd.read_csv(PROC_DIR / "dev.csv")
    test = pd.read_csv(PROC_DIR / "test.csv")

    print(f"train={len(train)} dev={len(dev)} test={len(test)}")
    print("label set:", sorted(train.lang.unique()))

    # --- rule-based baseline ------------------------------------------
    for name, df in [("dev", dev), ("test", test)]:
        df["pred_rule"] = df["text"].map(rule_based_lid)

    # --- ML classifier --------------------------------------------------
    clf = MLLidClassifier(ngram_range=(1, 3), C=2.0)
    clf.fit(train["text"], train["lang"])
    for name, df in [("dev", dev), ("test", test)]:
        df["pred_ml"] = clf.predict(df["text"])

    clf.save(MODEL_DIR / "lid_ml_model.joblib")

    labels = sorted(set(train.lang.unique()) | set(dev.lang.unique()) | set(test.lang.unique()))

    report = {}
    for split_name, df in [("dev", dev), ("test", test)]:
        report[split_name] = {
            "rule_based": evaluate_predictions(df.lang, df.pred_rule, labels),
            "ml": evaluate_predictions(df.lang, df.pred_ml, labels),
            "rule_based_subset_accuracy": subset_accuracy(df, "pred_rule"),
            "ml_subset_accuracy": subset_accuracy(df, "pred_ml"),
        }
        plot_confusion(df.lang, df.pred_ml, labels,
                        f"LID confusion matrix (ML, {split_name})",
                        FIG_DIR / f"lid_confusion_ml_{split_name}.png")
        plot_confusion(df.lang, df.pred_rule, labels,
                        f"LID confusion matrix (rule-based, {split_name})",
                        FIG_DIR / f"lid_confusion_rule_{split_name}.png")

    save_metrics(report, METRIC_DIR / "lid_metrics.json")

    summary_rows = []
    for split_name in ("dev", "test"):
        for system in ("rule_based", "ml"):
            m = report[split_name][system]
            summary_rows.append({
                "split": split_name, "system": system,
                "accuracy": round(m["accuracy"], 4),
                "macro_precision": round(m["macro_precision"], 4),
                "macro_recall": round(m["macro_recall"], 4),
                "macro_f1": round(m["macro_f1"], 4),
            })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(TAB_DIR / "lid_summary.csv", index=False)

    print("\n=== LID summary (rule-based vs ML) ===")
    print(summary.to_string(index=False))
    print("\nML subset accuracy (test):", report["test"]["ml_subset_accuracy"])
    print("Rule subset accuracy (test):", report["test"]["rule_based_subset_accuracy"])
    print(f"\nsaved metrics -> {METRIC_DIR / 'lid_metrics.json'}")
    print(f"saved summary -> {TAB_DIR / 'lid_summary.csv'}")
    print(f"saved model   -> {MODEL_DIR / 'lid_ml_model.joblib'}")


if __name__ == "__main__":
    main()
