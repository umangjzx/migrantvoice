"""
Phase I -- single entry point that reproduces the entire pipeline in order.
Run this after a fresh checkout (and after scripts/download_mt_model.py
has cached the NLLB model once) to regenerate every data file, model,
metric and figure referenced in the report.

    python scripts/download_mt_model.py     # one-off, ~2.5GB, needs network
    python scripts/run_phase1.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STEPS = [
    "scripts/generate_dataset.py",
    "scripts/fetch_real_data.py",
    "scripts/preprocess.py",
    "scripts/train_lid.py",
    "scripts/train_classification.py",
    "scripts/evaluate_translation.py",
    "scripts/evaluate_pipeline.py",
    "scripts/probe_generalization.py",
    "scripts/evaluate_pipeline_probe.py",
]


def main():
    for step in STEPS:
        print(f"\n{'=' * 70}\n>>> {step}\n{'=' * 70}")
        result = subprocess.run([sys.executable, str(ROOT / step)], cwd=str(ROOT))
        if result.returncode != 0:
            print(f"STEP FAILED: {step} (exit {result.returncode}) -- stopping.")
            return result.returncode
    print("\nAll Phase I steps completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
