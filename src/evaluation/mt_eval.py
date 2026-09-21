"""Thin evaluation helpers for Machine Translation (Concept 2), kept
separate from scripts/evaluate_translation.py so the metric functions are
importable/testable on their own."""

from __future__ import annotations

import sacrebleu


def corpus_scores(hypotheses: list[str], references: list[str]) -> dict:
    """Corpus-level BLEU and chrF for one (hyp, ref) list pair."""
    bleu = sacrebleu.corpus_bleu(hypotheses, [references])
    chrf = sacrebleu.corpus_chrf(hypotheses, [references])
    return {"bleu": round(bleu.score, 2), "chrf": round(chrf.score, 2), "n": len(hypotheses)}
