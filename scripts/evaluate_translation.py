"""
Phase I -- Concept 2: Machine Translation evaluation.

Evaluates the pretrained NLLB-200 pivot translator (src/translation.py) on
TWO reference sets, in both directions needed by the deployed pipeline:
    xx -> en  (ingesting a worker's message into the English pivot)
    en -> xx  (translating a response back into the worker's language)

Reference sets
---------------
1. Synthetic parallel_pairs (dev+test split) -- our own authored parallel
   sentences (src/templates.py). Upper-bound sanity check: these sentences
   are short, grammatically simple and domain-specific.
2. Samanantar real-world sample (data/raw/samanantar_sample.csv) -- mined
   real English<->Indic sentence pairs from AI4Bharat, covering open-domain
   text. This is the *external validity* check: general-domain, more
   syntactically varied sentences than our templates.

Metrics: corpus BLEU and chrF (sacrebleu), computed per language and
per direction, plus a pooled score per reference set.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import sacrebleu  # noqa: E402

from config import RAW_DIR, METRIC_DIR, TAB_DIR, LANG_CODES, RANDOM_SEED  # noqa: E402
from src.translation import get_translator  # noqa: E402

REAL_SAMPLE_PER_LANG = 30  # cap for compute budget on CPU


def bleu_chrf(hyps: list[str], refs: list[str]) -> dict:
    bleu = sacrebleu.corpus_bleu(hyps, [refs])
    chrf = sacrebleu.corpus_chrf(hyps, [refs])
    return {"bleu": round(bleu.score, 2), "chrf": round(chrf.score, 2), "n": len(hyps)}


def evaluate_synthetic(translator, rows: list[dict]) -> pd.DataFrame:
    out_rows = []
    for lang in LANG_CODES:
        if lang == "en":
            continue
        sub = [r for r in rows if r["xx_lang"] == lang]
        if not sub:
            continue

        # xx -> en
        t0 = time.time()
        hyps = translator.translate([r["xx_text"] for r in sub], lang, "en")
        refs = [r["en_text"] for r in sub]
        m = bleu_chrf(hyps, refs)
        m.update({"direction": f"{lang}->en", "lang": lang, "reference_set": "synthetic",
                   "seconds": round(time.time() - t0, 1)})
        out_rows.append(m)
        print(f"  {lang}->en  BLEU={m['bleu']:.1f}  chrF={m['chrf']:.1f}  (n={m['n']}, {m['seconds']}s)")

        # en -> xx
        t0 = time.time()
        hyps2 = translator.translate([r["en_text"] for r in sub], "en", lang)
        refs2 = [r["xx_text"] for r in sub]
        m2 = bleu_chrf(hyps2, refs2)
        m2.update({"direction": f"en->{lang}", "lang": lang, "reference_set": "synthetic",
                    "seconds": round(time.time() - t0, 1)})
        out_rows.append(m2)
        print(f"  en->{lang}  BLEU={m2['bleu']:.1f}  chrF={m2['chrf']:.1f}  (n={m2['n']}, {m2['seconds']}s)")

    return pd.DataFrame(out_rows)


def evaluate_real(translator) -> pd.DataFrame:
    df = pd.read_csv(RAW_DIR / "samanantar_sample.csv")
    out_rows = []
    for lang in LANG_CODES:
        if lang == "en":
            continue
        sub = df[df.lang == lang].sample(
            n=min(REAL_SAMPLE_PER_LANG, (df.lang == lang).sum()), random_state=RANDOM_SEED)
        if sub.empty:
            continue

        t0 = time.time()
        hyps = translator.translate(sub.xx_text.tolist(), lang, "en")
        refs = sub.en_text.tolist()
        m = bleu_chrf(hyps, refs)
        m.update({"direction": f"{lang}->en", "lang": lang, "reference_set": "samanantar_real",
                   "seconds": round(time.time() - t0, 1)})
        out_rows.append(m)
        print(f"  {lang}->en  BLEU={m['bleu']:.1f}  chrF={m['chrf']:.1f}  (n={m['n']}, {m['seconds']}s)")

    return pd.DataFrame(out_rows)


def main():
    pp = pd.read_csv(RAW_DIR / "parallel_pairs.csv")
    devtest = pp[pp.split.isin(["dev", "test"])].to_dict("records")
    print(f"Synthetic dev+test parallel pairs: {len(devtest)}")

    translator = get_translator()

    print("\n=== Synthetic reference set ===")
    synth_df = evaluate_synthetic(translator, devtest)

    print("\n=== Samanantar real-world reference set ===")
    real_df = evaluate_real(translator)

    all_df = pd.concat([synth_df, real_df], ignore_index=True)
    all_df.to_csv(TAB_DIR / "translation_metrics.csv", index=False)
    all_df.to_json(METRIC_DIR / "translation_metrics.json", orient="records", indent=2)

    pooled = all_df.groupby(["reference_set", "direction"])[["bleu", "chrf"]].mean().round(2)
    print("\n=== Pooled scores ===")
    print(pooled)

    xx_en = all_df[all_df.direction.str.endswith("->en")]
    en_xx = all_df[all_df.direction.str.startswith("en->")]
    print(f"\nOverall xx->en:  BLEU={xx_en.bleu.mean():.2f}  chrF={xx_en.chrf.mean():.2f}")
    print(f"Overall en->xx:  BLEU={en_xx.bleu.mean():.2f}  chrF={en_xx.chrf.mean():.2f}")

    print(f"\nsaved -> {TAB_DIR / 'translation_metrics.csv'}")
    print(f"saved -> {METRIC_DIR / 'translation_metrics.json'}")


if __name__ == "__main__":
    main()
