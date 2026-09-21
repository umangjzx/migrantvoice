"""Prints every Phase I metric/table in one place, for fast transcription
into the final written report."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
from config import METRIC_DIR, TAB_DIR  # noqa: E402


def show_csv(name):
    p = TAB_DIR / name
    if p.exists():
        print(f"\n--- {name} ---")
        print(pd.read_csv(p).to_string(index=False))
    else:
        print(f"\n--- {name} : NOT YET GENERATED ---")


def show_json(name):
    p = METRIC_DIR / name
    if p.exists():
        print(f"\n--- {name} ---")
        print(json.dumps(json.load(open(p, encoding="utf-8")), indent=2, ensure_ascii=False)[:3000])
    else:
        print(f"\n--- {name} : NOT YET GENERATED ---")


if __name__ == "__main__":
    show_csv("class_balance.csv")
    show_csv("lid_summary.csv")
    show_csv("classification_summary.csv")
    show_csv("classification_per_language_accuracy.csv")
    show_csv("translation_metrics.csv")
    show_csv("pipeline_per_language.csv")
    show_csv("generalisation_probe.csv")
    show_json("pipeline_metrics.json")
