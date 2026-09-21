"""
Phase I -- integration evaluation, harder variant.

evaluate_pipeline.py's in-distribution test-split run hit 100% on every
route (translate-route and native-route alike), which -- as flagged in
the report -- is expected given the synthetic corpus's bounded vocabulary
and is not a discriminating comparison. This script re-runs the SAME
translate-vs-native comparison on the 14 hand-written, out-of-template
probe sentences (scripts/probe_generalization.py), where the native
classifier alone already showed a non-trivial accuracy drop (64.3%).
This isolates the real "integration" question: does adding the MT step
help, hurt, or make no difference to domain routing once the
in-distribution ceiling is removed?
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from config import MODEL_DIR, TAB_DIR  # noqa: E402
from src.lid import MLLidClassifier  # noqa: E402
from src.classification import EnglishPivotClassifier, MultilingualNativeClassifier  # noqa: E402
from src.translation import get_translator  # noqa: E402
from src.pipeline import MigrantVoicePipeline  # noqa: E402
from scripts.probe_generalization import PROBES  # noqa: E402


def main():
    df = pd.DataFrame(PROBES)

    lid_model = MLLidClassifier.load(MODEL_DIR / "lid_ml_model.joblib")
    english_clf = EnglishPivotClassifier.load(MODEL_DIR / "classifier_english_pivot.joblib")
    native_clf = MultilingualNativeClassifier.load(MODEL_DIR / "classifier_multilingual_native.joblib")
    translator = get_translator()
    pipe = MigrantVoicePipeline(lid_model, english_clf, native_clf, translator)

    rows = []
    for r in df.itertuples():
        res = pipe.run(r.text)
        rows.append({
            "lang": r.lang, "domain": r.domain, "text": r.text,
            "pred_lang": res.predicted_lang,
            "translated_text": res.translated_text,
            "pred_domain_translate": res.predicted_domain_translate_route,
            "pred_domain_native": res.predicted_domain_native_route,
        })

    out = pd.DataFrame(rows)
    out["translate_correct"] = out.pred_domain_translate == out.domain
    out["native_correct"] = out.pred_domain_native == out.domain
    out.to_csv(TAB_DIR / "pipeline_probe_predictions.csv", index=False, encoding="utf-8-sig")

    print(f"n = {len(out)}")
    print(f"Translate-route (LID->MT->EnglishPivotClassifier) accuracy: {out.translate_correct.mean():.2%}")
    print(f"Native-route (MultilingualNativeClassifier) accuracy:       {out.native_correct.mean():.2%}")

    with pd.option_context("display.max_colwidth", 45):
        print(out[["lang", "domain", "translated_text", "pred_domain_translate",
                    "pred_domain_native", "translate_correct", "native_correct"]].to_string(index=False))

    print(f"\nsaved -> {TAB_DIR / 'pipeline_probe_predictions.csv'}")


if __name__ == "__main__":
    main()
