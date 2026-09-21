"""
Phase I -- Integration evaluation across Concepts 1+2+3.

Runs the full LID -> MT -> Classification pipeline on the test split
(canonical-script languages only -- see scope note below) and reports:

  1. End-to-end accuracy: raw text in -> predicted domain, via the
     translate-then-classify route, using the ML LID's *predicted*
     language (so LID errors can propagate into MT language selection).
  2. An "oracle-LID" ablation: same route but using the *gold* language
     label to select the MT source language, isolating how much of the
     end-to-end error is attributable to LID mistakes vs MT/classifier
     mistakes.
  3. The no-translation route (MultilingualNativeClassifier) on the same
     rows, for direct comparison -- this is the key "integration" result:
     does adding MT actually help domain routing, or does the native
     multilingual classifier already do just as well without it?

Scope note: NLLB-200 expects native-script input, so this evaluation runs
on the 7 canonical-script test rows only (en, hi, bn, or, mr, ta, te),
excluding the *-rom romanised LID-augmentation rows and is_noisy=True rows
inherited from the LID/classification training data are still included
here since MT robustness to noisy input is itself part of what we want to
measure end-to-end.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from config import PROC_DIR, MODEL_DIR, METRIC_DIR, TAB_DIR, LANG_CODES  # noqa: E402
from src.lid import MLLidClassifier  # noqa: E402
from src.classification import EnglishPivotClassifier, MultilingualNativeClassifier  # noqa: E402
from src.translation import get_translator  # noqa: E402
from src.pipeline import MigrantVoicePipeline  # noqa: E402

SAMPLE_PER_LANG = 25  # CPU compute budget: cap rows translated per language


def main():
    test = pd.read_csv(PROC_DIR / "test.csv")
    canonical = test[test.lang.isin(LANG_CODES)].copy()

    sampled = (canonical.groupby("lang", group_keys=False)
               .apply(lambda g: g.sample(n=min(SAMPLE_PER_LANG, len(g)), random_state=42)))
    print(f"Pipeline evaluation sample: {len(sampled)} rows "
          f"across {sampled.lang.nunique()} languages")

    lid_model = MLLidClassifier.load(MODEL_DIR / "lid_ml_model.joblib")
    english_clf = EnglishPivotClassifier.load(MODEL_DIR / "classifier_english_pivot.joblib")
    native_clf = MultilingualNativeClassifier.load(MODEL_DIR / "classifier_multilingual_native.joblib")
    translator = get_translator()

    pipe = MigrantVoicePipeline(lid_model, english_clf, native_clf, translator)

    rows = []
    t0 = time.time()
    for i, r in enumerate(sampled.itertuples(), 1):
        res = pipe.run(r.text)
        res_oracle = pipe.run(r.text, use_gold_lang=r.lang)
        rows.append({
            "true_lang": r.lang, "true_domain": r.domain, "text": r.text,
            "pred_lang": res.predicted_lang,
            "pred_domain_translate": res.predicted_domain_translate_route,
            "pred_domain_translate_oracle_lang": res_oracle.predicted_domain_translate_route,
            "pred_domain_native": res.predicted_domain_native_route,
        })
        if i % 20 == 0:
            print(f"  {i}/{len(sampled)} processed ({time.time()-t0:.0f}s elapsed)")

    out = pd.DataFrame(rows)
    out.to_csv(TAB_DIR / "pipeline_predictions.csv", index=False, encoding="utf-8-sig")

    lid_acc = (out.pred_lang == out.true_lang).mean()
    acc_translate = (out.pred_domain_translate == out.true_domain).mean()
    acc_translate_oracle = (out.pred_domain_translate_oracle_lang == out.true_domain).mean()
    acc_native = (out.pred_domain_native == out.true_domain).mean()

    summary = {
        "n_rows": len(out),
        "lid_accuracy_on_sample": round(float(lid_acc), 4),
        "end_to_end_accuracy_translate_route (predicted LID)": round(float(acc_translate), 4),
        "end_to_end_accuracy_translate_route (oracle LID)": round(float(acc_translate_oracle), 4),
        "accuracy_native_route (no MT)": round(float(acc_native), 4),
        "error_attributable_to_LID": round(float(acc_translate_oracle - acc_translate), 4),
    }

    per_lang = out.groupby("true_lang").apply(lambda g: pd.Series({
        "n": len(g),
        "lid_acc": (g.pred_lang == g.true_lang).mean(),
        "translate_route_acc": (g.pred_domain_translate == g.true_domain).mean(),
        "native_route_acc": (g.pred_domain_native == g.true_domain).mean(),
    })).round(4)
    per_lang.to_csv(TAB_DIR / "pipeline_per_language.csv")

    import json
    (METRIC_DIR / "pipeline_metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== End-to-end pipeline summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print("\n=== Per-language breakdown ===")
    print(per_lang.to_string())
    print(f"\nsaved -> {TAB_DIR / 'pipeline_predictions.csv'}")
    print(f"saved -> {TAB_DIR / 'pipeline_per_language.csv'}")
    print(f"saved -> {METRIC_DIR / 'pipeline_metrics.json'}")


if __name__ == "__main__":
    main()
