"""
Phase I -- Data Collection step 1: synthetic corpus generation.

Produces
--------
data/raw/utterances.jsonl
    One row per (domain, template, slot-combo, language[, noise/romanisation
    variant]) with fields: id, domain, template_id, combo_index, lang, split,
    text, is_noisy, is_romanised, entities (list of {type,start,end,value}
    for clean rows only -- see docstring in generate_dataset.py:build_rows).

data/raw/utterances.csv
    Same data flattened for quick spreadsheet inspection (entities as a
    JSON string column).

data/raw/parallel_pairs.csv
    Clean (domain, template, combo) aligned English <-> Indic sentence pairs
    for every non-English language, tagged with the split inherited from the
    combo-level split assignment. This is the reference set used to evaluate
    Machine Translation (Concept 2).

Design decisions (documented for the report's "Data Collection and
Pre-processing" section)
--------------------------------------------------------------------------
* Splitting granularity: a (template_id, combo_index) pair is assigned to
  exactly one of {train, dev, test} and *every* language realisation of
  that pair inherits the same split. This prevents leakage that would occur
  if two near-identical sentences differing only by language ended up on
  opposite sides of the split, and keeps every parallel MT pair fully
  inside one split.
* Noise rows are additional rows (not replacements), so both clean and noisy
  forms of a sentence can appear -- this mirrors production traffic, where
  clean and noisy input are both received, and lets us measure model
  degradation under noise directly (evaluation script reports accuracy
  separately for is_noisy=True/False).
* Romanised rows (hi-rom/bn-rom/ta-rom) are a *language-identification*
  augmentation: they are additional rows with a distinct `lang` label, used
  only for the LID module and for classification-robustness testing, not as
  MT pairs (transliteration does not preserve char-level entity offsets).
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from config import (  # noqa: E402
    LANG_CODES, RANDOM_SEED, SPLIT_RATIOS, REALISATIONS_PER_TEMPLATE,
    NOISE_RATE, RAW_DIR, PROC_DIR,
)
from src.templates import TEMPLATES, validate_templates  # noqa: E402
from src.lexicon import SLOTS, SLOT_TO_ENTITY, ROMAN_MAPS  # noqa: E402
from src.noise import inject_noise, romanise  # noqa: E402
from src.preprocessing import basic_clean  # noqa: E402

RNG = random.Random(RANDOM_SEED)


def fill_template(sentence: str, slots: list[str], values: dict[str, str]):
    """Substitute ``{SLOT}`` placeholders left-to-right while recording the
    character span of each substituted value in the *output* string, so
    that NER training data (entity type + exact offsets) falls out for free.
    """
    entities = []
    out = []
    i, n = 0, len(sentence)
    while i < n:
        if sentence[i] == "{":
            j = sentence.index("}", i)
            slot = sentence[i + 1:j]
            value = values[slot]
            start = sum(len(s) for s in out)
            out.append(value)
            entities.append({
                "type": SLOT_TO_ENTITY[slot],
                "start": start,
                "end": start + len(value),
                "value": value,
                "slot": slot,
            })
            i = j + 1
        else:
            out.append(sentence[i])
            i += 1
    text = "".join(out)
    return basic_clean(text), entities


def assign_split(n_items: int) -> list[str]:
    """Deterministically assign a list of `n_items` combo-slots to
    train/dev/test respecting SPLIT_RATIOS, shuffled once with RANDOM_SEED."""
    idx = list(range(n_items))
    RNG.shuffle(idx)
    n_train = round(n_items * SPLIT_RATIOS["train"])
    n_dev = round(n_items * SPLIT_RATIOS["dev"])
    splits = {}
    for pos, i in enumerate(idx):
        if pos < n_train:
            splits[i] = "train"
        elif pos < n_train + n_dev:
            splits[i] = "dev"
        else:
            splits[i] = "test"
    return splits


def build_rows():
    validate_templates()
    rows = []
    parallel_rows = []
    row_id = 0

    for domain, templates in TEMPLATES.items():
        for tmpl in templates:
            tid = tmpl["id"]
            slots = tmpl["slots"]
            n_combo = min(REALISATIONS_PER_TEMPLATE, len(SLOTS[slots[0]]["en"]))
            combo_splits = assign_split(n_combo)

            for combo_idx in range(n_combo):
                split = combo_splits[combo_idx]
                per_lang_text = {}

                for lang in LANG_CODES:
                    values = {s: SLOTS[s][lang][combo_idx] for s in slots}
                    text, entities = fill_template(tmpl["text"][lang], slots, values)
                    per_lang_text[lang] = text

                    rows.append({
                        "id": row_id, "domain": domain, "template_id": tid,
                        "combo_index": combo_idx, "lang": lang, "split": split,
                        "text": text, "is_noisy": False, "is_romanised": False,
                        "entities": entities,
                    })
                    row_id += 1

                    # --- noisy variant --------------------------------
                    if RNG.random() < NOISE_RATE:
                        noisy_text, _, _ = inject_noise(text, lang, RNG)
                        rows.append({
                            "id": row_id, "domain": domain, "template_id": tid,
                            "combo_index": combo_idx, "lang": lang, "split": split,
                            "text": noisy_text, "is_noisy": True, "is_romanised": False,
                            "entities": [],
                        })
                        row_id += 1

                    # --- romanised variant (LID augmentation) ---------
                    if lang in ROMAN_MAPS and RNG.random() < 0.35:
                        rom_text = romanise(text, lang, RNG, codemix=True)
                        rows.append({
                            "id": row_id, "domain": domain, "template_id": tid,
                            "combo_index": combo_idx, "lang": f"{lang}-rom", "split": split,
                            "text": rom_text, "is_noisy": False, "is_romanised": True,
                            "entities": [],
                        })
                        row_id += 1

                # --- parallel pairs (en <-> each Indic language) -----
                en_text = per_lang_text["en"]
                for lang in LANG_CODES:
                    if lang == "en":
                        continue
                    parallel_rows.append({
                        "domain": domain, "template_id": tid, "combo_index": combo_idx,
                        "split": split, "en_text": en_text, "xx_lang": lang,
                        "xx_text": per_lang_text[lang],
                    })

    return rows, parallel_rows


def main():
    rows, parallel_rows = build_rows()

    df = pd.DataFrame(rows)
    df_csv = df.copy()
    df_csv["entities"] = df_csv["entities"].apply(json.dumps, ensure_ascii=False)
    df_csv.to_csv(RAW_DIR / "utterances.csv", index=False, encoding="utf-8-sig")

    with open(RAW_DIR / "utterances.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    pdf = pd.DataFrame(parallel_rows)
    pdf.to_csv(RAW_DIR / "parallel_pairs.csv", index=False, encoding="utf-8-sig")

    print(f"utterances: {len(df)} rows  "
          f"(clean={len(df[~df.is_noisy & ~df.is_romanised])}, "
          f"noisy={df.is_noisy.sum()}, romanised={df.is_romanised.sum()})")
    print(f"languages: {sorted(df.lang.unique())}")
    print(f"domains:   {sorted(df.domain.unique())}")
    print("split sizes:\n", df.split.value_counts())
    print(f"parallel_pairs: {len(pdf)} rows -> {RAW_DIR / 'parallel_pairs.csv'}")
    print(f"saved -> {RAW_DIR / 'utterances.csv'}")
    print(f"saved -> {RAW_DIR / 'utterances.jsonl'}")


if __name__ == "__main__":
    main()
