"""
Text normalisation utilities shared by every downstream module.

Kept deliberately small and dependency-light (regex + unicodedata only) so
that the *same* cleaning function can run inside the data-generation
pipeline, the LID feature extractor, the MT pre/post-processor and the
classifier's vectoriser -- consistent preprocessing across the whole system
is itself part of what is being evaluated in "Data Collection and
Pre-processing".
"""

from __future__ import annotations

import re
import unicodedata

_MULTI_SPACE = re.compile(r"\s+")
_CTRL_CHARS = re.compile(r"[​‌‍﻿]")  # ZWSP/ZWNJ/ZWJ/BOM


def normalize_unicode(text: str) -> str:
    """NFC-normalise and strip zero-width / control characters.

    Indic text copy-pasted from WhatsApp or typed via phone keyboards very
    commonly carries ZWJ/ZWNJ artefacts and mixed NFC/NFD forms of the same
    visual glyph; leaving these in silently fragments the vocabulary of
    every downstream vectoriser.
    """
    text = unicodedata.normalize("NFC", text)
    text = _CTRL_CHARS.sub("", text)
    return text


def clean_whitespace(text: str) -> str:
    return _MULTI_SPACE.sub(" ", text).strip()


def basic_clean(text: str) -> str:
    """Unicode-normalise + collapse whitespace. The minimal, safe default
    applied to every row before it enters any model."""
    return clean_whitespace(normalize_unicode(text))


def strip_terminal_punct(text: str) -> str:
    """Remove sentence-final punctuation across scripts (Latin '.', Devanagari
    danda '।', etc.) -- useful when computing exact-match / n-gram overlap
    metrics that should not be penalised by punctuation-only mismatches."""
    return re.sub(r"[।॥.!?؟]+\s*$", "", text).strip()


def char_ngrams(text: str, n_min: int = 1, n_max: int = 3) -> list[str]:
    """Character n-gram tokeniser (script-agnostic). Used as the analyzer for
    the LID and multilingual-classification TF-IDF vectorisers, since
    whitespace-based word tokenisation is unreliable across Indic scripts
    (Tamil/Telugu compounding, lack of universal segmentation)."""
    text = f" {clean_whitespace(text)} "
    grams = []
    for n in range(n_min, n_max + 1):
        grams.extend(text[i:i + n] for i in range(len(text) - n + 1))
    return grams
