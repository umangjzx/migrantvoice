"""Evaluation utilities for the Language Identification module (Concept 1)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, f1_score, precision_score,
                              recall_score)


def evaluate_predictions(y_true, y_pred, labels: list[str]) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, labels=labels,
                                            average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, labels=labels,
                                      average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, labels=labels,
                              average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, labels=labels,
                                 average="weighted", zero_division=0),
        "per_class_report": classification_report(
            y_true, y_pred, labels=labels, output_dict=True, zero_division=0),
    }


def plot_confusion(y_true, y_pred, labels: list[str], title: str, out_path: Path):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = cm.astype(float) / np.clip(cm.sum(axis=1, keepdims=True), 1, None)

    plt.figure(figsize=(7, 6))
    sns.heatmap(cm_norm, annot=cm, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, cbar=False)
    plt.title(title)
    plt.xlabel("predicted"); plt.ylabel("true")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_metrics(metrics: dict, out_path: Path):
    out_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
