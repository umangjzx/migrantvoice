"""Measure how well the supervised models generalise, evaluate the zero-shot router, calibrate its threshold.

    python scripts/evaluate_semantic_router.py [--model intfloat/multilingual-e5-small]

Writes results/metrics/semantic_router_metrics.json, results/tables/semantic_router_per_language.csv,
models/semantic_router.json (threshold) and models/MANIFEST.json (sha256 of the language-ID model).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DOMAINS, METRIC_DIR, MODEL_DIR, RAW_DIR, TAB_DIR  # noqa: E402
from src.classification import EnglishPivotClassifier, MultilingualNativeClassifier  # noqa: E402
from src.lid import MLLidClassifier  # noqa: E402
from src.semantic_router import UNSUPPORTED_LANGS, SemanticRouter, calibrate_margin, sentence_transformer_encoder  # noqa: E402


def fit_acc(model, tr, te, col):
    return float((model.fit(tr.text, tr[col]).predict(te.text) == te[col]).mean())


def unseen_template_folds(d):
    """Each fold hides one of every domain's 4 templates from training and tests only on those templates."""
    tpl = d.groupby("domain").template_id.unique()
    for k in range(4):
        held = [sorted(v)[k] for v in tpl]
        yield d[~d.template_id.isin(held) & (d.split == "train")], d[d.template_id.isin(held) & (d.split != "train")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="intfloat/multilingual-e5-small")
    ap.add_argument("--target", type=float, default=0.85)
    a = ap.parse_args()
    d = pd.read_csv(RAW_DIR / "utterances.csv")
    tr, te = d[d.split == "train"], d[d.split == "test"]

    out = {"supervised_provided_split": {
        "native_all_langs": fit_acc(MultilingualNativeClassifier(), tr, te, "domain"),
        "english_pivot": fit_acc(EnglishPivotClassifier(), tr[tr.lang == "en"], te[te.lang == "en"], "domain")}}
    folds = list(unseen_template_folds(d))
    out["supervised_unseen_templates"] = {
        "native_all_langs": float(np.mean([fit_acc(MultilingualNativeClassifier(), x, y, "domain") for x, y in folds])),
        "english_pivot": float(np.mean([fit_acc(EnglishPivotClassifier(), x[x.lang == "en"], y[y.lang == "en"], "domain") for x, y in folds])),
        "language_id_ml": float(np.mean([fit_acc(MLLidClassifier(), x, y, "lang") for x, y in folds])),
        "chance": 1 / len(DOMAINS)}

    enc = sentence_transformer_encoder(a.model)
    router = SemanticRouter(enc, threshold=0.0)
    S = router.scores(d.text.tolist())
    o = np.sort(S, 1)
    d = d.assign(pred=np.array(DOMAINS)[S.argmax(1)], margin=o[:, -1] - o[:, -2])
    d["ok"] = d.pred == d.domain
    d["supported"] = ~d.lang.isin(UNSUPPORTED_LANGS)

    calib = d[(d.split != "test") & d.supported]
    thr = calibrate_margin(calib.margin.values, calib.ok.values, a.target)
    test = d[(d.split == "test")]
    kept = test[test.supported & (test.margin >= thr)]
    out["zero_shot"] = {
        "model": a.model, "accuracy_all_rows": float(d.ok.mean()), "accuracy_test_split": float(test.ok.mean()),
        "accuracy_supported_languages": float(d[d.supported].ok.mean()),
        "accuracy_romanised": float(d[~d.supported].ok.mean()),
        "calibrated_margin_threshold": thr, "target_accuracy": a.target,
        "test_coverage_routed": float(len(kept) / len(test)), "test_accuracy_when_routed": float(kept.ok.mean()) if len(kept) else None}
    per = d.groupby("lang").agg(rows=("ok", "size"), accuracy=("ok", "mean")).round(3).reset_index()
    per.to_csv(TAB_DIR / "semantic_router_per_language.csv", index=False)
    json.dump(out, open(METRIC_DIR / "semantic_router_metrics.json", "w"), indent=2)
    Path(MODEL_DIR, "semantic_router.json").write_text(json.dumps(
        {"model": a.model, "margin_threshold": thr, "calibrated_on": "train+dev rows, supported languages", "target_accuracy": a.target}, indent=2))
    lid = Path(MODEL_DIR, "lid_ml_model.joblib")
    Path(MODEL_DIR, "MANIFEST.json").write_text(json.dumps({lid.name: hashlib.sha256(lid.read_bytes()).hexdigest()}, indent=2))
    print(json.dumps(out, indent=2))
    print(per.to_string(index=False))


if __name__ == "__main__":
    main()
