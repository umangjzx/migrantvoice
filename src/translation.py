"""
Concept 2 -- Machine Translation.

Design decision (documented for the report)
---------------------------------------------
Training a competitive NMT system from scratch for 7 languages is
infeasible at course-project data scale (our synthetic corpus has only a
few hundred parallel sentences per language pair). Instead we adopt the
standard practical approach for low-resource multilingual deployment: use
a strong pretrained multilingual NMT model -- Meta's NLLB-200 (distilled
600M) -- as the pivot translator, and focus the "algorithm/technique
implementation" effort on (a) correctly driving the model for our 7
target languages via its NLLB-200 language codes, (b) building the
translation-quality evaluation harness (BLEU + chrF against two reference
sets: our synthetic parallel corpus and a real external Samanantar
sample), and (c) integrating it into the LID -> MT -> Classification
pipeline (src/pipeline.py).

NLLB-200 was chosen over alternatives (Google/Microsoft translation APIs)
because it runs fully offline/locally (no API key, no per-call cost, no
sending worker grievance text -- which can include sensitive personal and
employer information -- to a third-party cloud endpoint) and natively
covers all 7 target languages plus English in one model.
"""

from __future__ import annotations

import os
from functools import lru_cache

# This model is downloaded once (scripts/download_mt_model.py) and cached
# locally. This sandbox's network to huggingface.co is intermittently
# flaky at the HTTP level, and transformers/huggingface_hub issue a
# repo-metadata ("list_repo_tree") call on every from_pretrained() even
# when every needed file is already cached -- forcing offline mode skips
# that call entirely and loads straight from the local cache.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from config import LANGUAGES, MT_MODEL_NAME, MT_MAX_NEW_TOKENS, MT_BATCH_SIZE


class NLLBTranslator:
    """Thin wrapper around NLLB-200 for batched translation between any two
    of our 7 supported languages (using their NLLB-200 language codes from
    config.LANGUAGES)."""

    def __init__(self, model_name: str = MT_MODEL_NAME, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def _nllb_code(self, lang: str) -> str:
        if lang not in LANGUAGES:
            raise ValueError(f"Unsupported language code: {lang}")
        return LANGUAGES[lang]["nllb"]

    @torch.no_grad()
    def translate(self, texts: list[str], src_lang: str, tgt_lang: str,
                  batch_size: int = MT_BATCH_SIZE) -> list[str]:
        if not texts:
            return []
        self.tokenizer.src_lang = self._nllb_code(src_lang)
        tgt_id = self.tokenizer.convert_tokens_to_ids(self._nllb_code(tgt_lang))

        outputs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            enc = self.tokenizer(batch, return_tensors="pt", padding=True,
                                  truncation=True, max_length=128).to(self.device)
            gen = self.model.generate(**enc, forced_bos_token_id=tgt_id,
                                       max_new_tokens=MT_MAX_NEW_TOKENS, num_beams=4)
            decoded = self.tokenizer.batch_decode(gen, skip_special_tokens=True)
            outputs.extend(decoded)
        return outputs


@lru_cache(maxsize=1)
def get_translator() -> NLLBTranslator:
    """Process-wide singleton so the ~600M-parameter model is loaded once."""
    return NLLBTranslator()
