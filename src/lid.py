"""
Concept 1 -- Multilingual NLP: Language Identification (LID).

Two systems are implemented and compared, which is the point of evaluating
this concept on its own before it feeds the MT/classification pipeline:

1. ``rule_based_lid`` -- a zero-training Unicode-script detector. It counts
   characters falling in each script's Unicode block and returns the
   majority script's associated language(s). This is the classical
   "multilingual NLP" baseline: cheap, deterministic, but structurally
   unable to separate languages that share a script (Hindi vs Marathi, both
   Devanagari) or to tell romanised Indic text apart from genuine English
   (both pure Latin script).

2. ``MLLidClassifier`` -- a supervised statistical classifier: character
   n-gram (1-3) TF-IDF features + a linear SVM (one-vs-rest). Character
   n-grams are used instead of word n-grams because several of our scripts
   (Tamil, Telugu) do not tokenise reliably on whitespace, and because
   short n-grams capture language-specific letter/diacritic statistics even
   under noisy or romanised input. This model is trained on the labelled
   corpus and is expected to resolve both failure modes of the rule-based
   baseline above.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.lexicon import SCRIPT_RANGES, SCRIPT_TO_LANGS
from src.preprocessing import char_ngrams


class CharNgramAnalyzer:
    """Picklable char n-gram analyzer (module-level callable, not a lambda,
    so the fitted TfidfVectorizer/Pipeline can be joblib-serialised)."""

    def __init__(self, n_min: int = 1, n_max: int = 3):
        self.n_min, self.n_max = n_min, n_max

    def __call__(self, text: str) -> list[str]:
        return char_ngrams(text, self.n_min, self.n_max)


def _script_of_char(ch: str) -> str | None:
    cp = ord(ch)
    for script, (lo, hi) in SCRIPT_RANGES.items():
        if lo <= cp <= hi:
            return script
    return None


def rule_based_lid(text: str) -> str:
    """Return the single most likely language code using pure Unicode-script
    majority voting. Ties within a script (e.g. hi/mr both Devanagari, or
    en/*-rom both Latin) are broken by returning the script's first/default
    language -- this is exactly the ambiguity the ML model is built to
    resolve, and is reported explicitly in the evaluation.
    """
    counts: dict[str, int] = {}
    for ch in text:
        script = _script_of_char(ch)
        if script:
            counts[script] = counts.get(script, 0) + 1
    if not counts:
        return "en"
    best_script = max(counts, key=counts.get)
    return SCRIPT_TO_LANGS[best_script][0]


class MLLidClassifier:
    """Char-ngram TF-IDF + Linear SVM language identifier."""

    def __init__(self, ngram_range: tuple[int, int] = (1, 3), C: float = 2.0):
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(analyzer=CharNgramAnalyzer(*ngram_range),
                                       min_df=1, sublinear_tf=True)),
            ("clf", LinearSVC(C=C, class_weight="balanced")),
        ])

    def fit(self, texts, labels):
        self.pipeline.fit(texts, labels)
        return self

    def predict(self, texts):
        return self.pipeline.predict(texts)

    def decision_function(self, texts):
        return self.pipeline.decision_function(texts)

    def save(self, path: Path):
        joblib.dump(self.pipeline, path)

    @classmethod
    def load(cls, path: Path) -> "MLLidClassifier":
        obj = cls()
        obj.pipeline = joblib.load(path)
        return obj
