"""
Realistic-noise simulator for MigrantVoice.

Motivation
----------
Real helpline transcripts and speech-to-text output are never as clean as
hand-written templates. Two noise families are simulated so that the
downstream models (LID, MT, classification) are trained and evaluated under
conditions closer to deployment:

1. ASR-style noise (English only, char/word substitutions that mimic common
   speech-recogniser confusions -- e.g. "wages" -> "wedges").
2. Low-literacy typing noise (native scripts): random vowel-sign drops,
   character duplication, extra spacing -- common in phone keypad / voice-
   typed text from users with limited formal schooling.
3. Romanisation / code-mixing: transliterates a native-script sentence into
   Latin characters (optionally splicing in a few common English loanwords),
   producing the "hi-rom" / "bn-rom" / "ta-rom" LID classes.

All randomness is seeded so the generated corpus is reproducible.
"""

from __future__ import annotations

import random
import re

from src.lexicon import ASR_CONFUSIONS_EN, ROMAN_MAPS, CODEMIX_INSERTS, FILLERS_EN, FILLERS_INDIC


def apply_asr_noise_en(text: str, rng: random.Random) -> str:
    """Randomly swap a handful of words for their ASR-confusable spelling."""
    words = text.split()
    out = []
    for w in words:
        key = re.sub(r"[.,]", "", w).lower()
        if key in ASR_CONFUSIONS_EN and rng.random() < 0.6:
            repl = rng.choice(ASR_CONFUSIONS_EN[key])
            out.append(repl if w.islower() else repl.capitalize())
        else:
            out.append(w)
    sent = " ".join(out)
    if rng.random() < 0.5:
        sent = rng.choice(FILLERS_EN) + sent
    return sent


def apply_typing_noise_indic(text: str, lang: str, rng: random.Random) -> str:
    """Simulate low-literacy phone-typing noise in a native Indic script.

    Operations (each applied with small independent probability per
    character / word so a sentence rarely becomes unreadable):
      * drop a combining vowel sign (matra)
      * duplicate a consonant
      * drop sentence-final punctuation
      * prepend a respectful filler word
    """
    chars = list(text)
    matra_re = re.compile(r"[ा-्া-্ା-୍ா-்ా-్]")
    result = []
    i = 0
    while i < len(chars):
        c = chars[i]
        if matra_re.match(c) and rng.random() < 0.08:
            i += 1
            continue  # dropped matra
        result.append(c)
        if c.isalpha() and rng.random() < 0.03:
            result.append(c)  # duplicated character
        i += 1
    sent = "".join(result)
    sent = re.sub(r"[।.]\s*$", "", sent).strip()
    if rng.random() < 0.5 and lang in FILLERS_INDIC:
        sent = rng.choice(FILLERS_INDIC[lang]) + sent
    return sent


def romanise(text: str, lang: str, rng: random.Random, codemix: bool = True) -> str:
    """Transliterate native-script text to Latin using a syllable map.

    ``lang`` must be one of the keys of ``ROMAN_MAPS`` ("hi", "bn", "ta").
    When ``codemix`` is True, a couple of high-frequency native words are
    swapped for their common English loanword instead of transliterated
    (e.g. "पैसा" -> "paisa" already looks native, but "कंपनी" -> "company"
    is how a bilingual worker would actually type it).
    """
    table = ROMAN_MAPS[lang]
    inserts = CODEMIX_INSERTS.get(lang, {})

    if codemix:
        for native, latin in inserts.items():
            if native in text and rng.random() < 0.7:
                text = text.replace(native, f"{latin}")

    # Longest-match-first transliteration over remaining native chars.
    keys_sorted = sorted(table.keys(), key=len, reverse=True)
    out = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "":  # codemix-protected span: copy verbatim
            j = text.index("", i + 1)
            out.append(text[i + 1:j])
            i = j + 1
            continue
        matched = False
        for k in keys_sorted:
            if text[i:i + len(k)] == k:
                out.append(table[k])
                i += len(k)
                matched = True
                break
        if not matched:
            out.append(text[i])
            i += 1
    romanised = "".join(out)
    romanised = re.sub(r"\s+", " ", romanised).strip()
    return romanised


def inject_noise(text: str, lang: str, rng: random.Random) -> tuple[str, bool, bool]:
    """Apply the appropriate noise family for ``lang``.

    Returns (noisy_text, is_noisy_flag, is_romanised_flag).
    """
    if lang == "en":
        return apply_asr_noise_en(text, rng), True, False
    return apply_typing_noise_indic(text, lang, rng), True, False
