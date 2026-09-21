"""
Phase I -- Data Collection and Pre-processing step 3.

Consumes data/raw/utterances.jsonl (synthetic corpus) and produces the
final modelling tables under data/processed/:
    train.csv, dev.csv, test.csv   -- columns: id, domain, lang, split,
                                       text, is_noisy, is_romanised
    class_balance.csv              -- domain x lang row counts (for the
                                       report's data-collection section)

Also renders two figures into results/figures/:
    lang_distribution.png, domain_distribution.png
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from config import RAW_DIR, PROC_DIR, FIG_DIR, TAB_DIR  # noqa: E402
from src.preprocessing import basic_clean  # noqa: E402


def main():
    df = pd.read_json(RAW_DIR / "utterances.jsonl", lines=True)
    df["text"] = df["text"].map(basic_clean)
    before = len(df)
    df = df.drop_duplicates(subset=["text", "lang", "domain"]).reset_index(drop=True)
    print(f"loaded {before} rows, {before - len(df)} exact duplicates removed -> {len(df)} rows")

    for split in ("train", "dev", "test"):
        part = df[df.split == split].drop(columns=["split"])
        part.to_csv(PROC_DIR / f"{split}.csv", index=False, encoding="utf-8-sig")
        print(f"{split}: {len(part)} rows -> {PROC_DIR / f'{split}.csv'}")

    balance = df.groupby(["domain", "lang"]).size().unstack(fill_value=0)
    balance.to_csv(TAB_DIR / "class_balance.csv", encoding="utf-8-sig")

    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(8, 4.5))
    order = df.lang.value_counts().index
    sns.countplot(data=df, y="lang", order=order, hue="split",
                  palette="viridis")
    plt.title("Utterance count by language and split")
    plt.xlabel("count"); plt.ylabel("language")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "lang_distribution.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 4.5))
    order = df.domain.value_counts().index
    sns.countplot(data=df, y="domain", order=order, hue="split",
                  palette="mako")
    plt.title("Utterance count by domain and split")
    plt.xlabel("count"); plt.ylabel("domain")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "domain_distribution.png", dpi=150)
    plt.close()

    print(f"saved -> {FIG_DIR / 'lang_distribution.png'}")
    print(f"saved -> {FIG_DIR / 'domain_distribution.png'}")
    print(f"saved -> {TAB_DIR / 'class_balance.csv'}")


if __name__ == "__main__":
    main()
