"""
Phase I -- Data Collection step 2: pull a real, human-translated parallel
corpus sample to use as an *authentic external* evaluation set for Machine
Translation (Concept 2), alongside the synthetic parallel_pairs.csv built
by generate_dataset.py.

Source
------
AI4Bharat Samanantar (https://huggingface.co/datasets/ai4bharat/samanantar)
-- large mined English<->Indic-language parallel corpora, released for
Indic NLP research. It is publicly downloadable with no login required
(unlike facebook/flores and ai4bharat/IN22-*, which returned HTTP 401 --
gated, requiring a Hugging Face account to accept terms, which this
non-interactive environment cannot do).

Access method
-------------
Rather than downloading each full per-language shard (~150-250MB), we
stream only the first Parquet row-group (1000 rows) of the first training
shard via HTTP range requests (fsspec + pyarrow), then take a random sample
of N_SAMPLE sentence pairs. This keeps the download to a few MB per
language while still drawing from the real, full-scale corpus.

Output: data/raw/samanantar_sample.csv with columns
    lang, en_text, xx_text
covering hi, bn, or, mr, ta, te (6 non-English languages x N_SAMPLE rows).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import fsspec  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from config import LANG_CODES, RAW_DIR, RANDOM_SEED  # noqa: E402

N_SAMPLE = 200
BASE_URL = ("https://huggingface.co/datasets/ai4bharat/samanantar/resolve/"
            "refs%2Fconvert%2Fparquet/{lang}/train/0000.parquet")


def fetch_lang_sample(lang: str) -> pd.DataFrame:
    url = BASE_URL.format(lang=lang)
    fs = fsspec.filesystem("http")
    with fs.open(url, "rb") as f:
        pf = pq.ParquetFile(f)
        table = pf.read_row_group(0)  # 1000 rows, no full-file download
    df = table.to_pandas().rename(columns={"src": "en_text", "tgt": "xx_text"})
    df = df.sample(n=min(N_SAMPLE, len(df)), random_state=RANDOM_SEED).reset_index(drop=True)
    df.insert(0, "lang", lang)
    return df[["lang", "en_text", "xx_text"]]


def main():
    frames = []
    for lang in LANG_CODES:
        if lang == "en":
            continue
        print(f"Streaming Samanantar sample for en<->{lang} ...")
        try:
            frames.append(fetch_lang_sample(lang))
        except Exception as e:
            print(f"  FAILED for {lang}: {type(e).__name__}: {e}")

    if not frames:
        print("No languages fetched -- aborting.")
        return 1

    merged = pd.concat(frames, ignore_index=True)
    out_path = RAW_DIR / "samanantar_sample.csv"
    merged.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved {len(merged)} real parallel pairs across {merged.lang.nunique()} "
          f"languages -> {out_path}")
    print(merged.groupby("lang").size())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
