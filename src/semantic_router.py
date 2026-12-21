"""Zero-shot domain routing with a multilingual sentence encoder, plus a calibrated "ask a human" rule.

Why this exists: the supervised classifiers in src/classification.py score ~98-100% on the provided split but
only ~17% on templates they were not trained on (see scripts/evaluate_semantic_router.py): they memorise the 32
sentence templates. A multilingual encoder compared with the domain descriptions in config.py needs no training
data, so it cannot memorise them, and its similarity margin is a usable confidence signal.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from config import DOMAINS, DOMAIN_DESCRIPTIONS, MODEL_DIR

DEFAULT_MODEL = os.environ.get("MV_EMBED_MODEL", "intfloat/multilingual-e5-small")
CONFIG_PATH = Path(MODEL_DIR) / "semantic_router.json"
# Romanised Hindi/Bengali/Tamil scored 12-25% (about chance) in the evaluation, so we never auto-route them.
UNSUPPORTED_LANGS = ("hi-rom", "bn-rom", "ta-rom")

Encoder = Callable[[Sequence[str]], np.ndarray]   # -> L2-normalised (n, d)


def sentence_transformer_encoder(model_name: str = DEFAULT_MODEL) -> Encoder:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    prefix = "query: " if "e5" in model_name else ""    # e5 models expect a prefix

    def encode(texts: Sequence[str]) -> np.ndarray:
        return model.encode([prefix + t for t in texts], batch_size=64, normalize_embeddings=True, show_progress_bar=False)

    return encode


def calibrate_margin(margins: np.ndarray, correct: np.ndarray, target: float = 0.85, min_coverage: float = 0.10) -> float:
    """Smallest margin threshold whose kept predictions are >= target accurate while keeping >= min_coverage of them."""
    margins, correct = np.asarray(margins, float), np.asarray(correct, bool)
    order = np.sort(np.unique(margins))
    for t in order:
        keep = margins >= t
        if keep.mean() < min_coverage:
            break
        if correct[keep].mean() >= target:
            return float(t)
    return float("inf")      # never confident enough: always hand to a human


@dataclass
class Routed:
    domain: str | None        # None when a human should decide
    top_domain: str           # the model's best guess either way
    margin: float
    action: str               # "route" | "human"
    reason: str


class SemanticRouter:
    def __init__(self, encoder: Encoder, threshold: float, descriptions: dict[str, str] | None = None):
        self.encoder, self.threshold = encoder, float(threshold)
        desc = descriptions or DOMAIN_DESCRIPTIONS
        self.domains = list(DOMAINS)
        self.proto = np.asarray(encoder([desc[d] for d in self.domains]))

    def scores(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(self.encoder(list(texts))) @ self.proto.T

    def route(self, text: str, lang: str | None = None) -> Routed:
        s = self.scores([text])[0]
        order = np.argsort(s)[::-1]
        top, margin = self.domains[int(order[0])], float(s[order[0]] - s[order[1]])
        if lang in UNSUPPORTED_LANGS:
            return Routed(None, top, margin, "human", f"romanised text ({lang}) is not reliably supported")
        if margin < self.threshold:
            return Routed(None, top, margin, "human", "low confidence: the best two domains are too close")
        return Routed(top, top, margin, "route", "confident")

    @classmethod
    def load(cls, encoder: Encoder | None = None, path: Path = CONFIG_PATH) -> "SemanticRouter":
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(encoder or sentence_transformer_encoder(cfg["model"]), cfg["margin_threshold"])
