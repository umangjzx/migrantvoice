"""
Concept 3 -- Text Classification: routing a worker's message into one of
the 8 service domains (config.DOMAINS).

Two classifiers are trained to support the "integration" evaluation the
rubric asks for across Concepts 2 and 3:

* ``EnglishPivotClassifier`` -- word 1-2 gram TF-IDF + Linear SVM, trained
  ONLY on English text. This is the classifier that sits *after* the
  Machine Translation module in the deployed pipeline: a non-English
  message is first translated to English (Concept 2), then routed by this
  model. Training only on English keeps this model simple and lets the
  evaluation isolate how much accuracy is lost to MT translation errors
  when the pipeline is run end-to-end (see scripts/evaluate_pipeline.py).

* ``MultilingualNativeClassifier`` -- char 1-3 gram TF-IDF + Linear SVM,
  trained on text in ALL languages (native scripts + romanised + noisy).
  This is an ablation: can domain routing work directly on native-language
  text, without any translation step at all? Comparing its accuracy to the
  translate-then-classify pipeline is the core "integration" result.
"""

from __future__ import annotations

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.lid import CharNgramAnalyzer


class EnglishPivotClassifier:
    def __init__(self, C: float = 1.0):
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(analyzer="word", ngram_range=(1, 2),
                                       lowercase=True, min_df=1, sublinear_tf=True)),
            ("clf", LinearSVC(C=C, class_weight="balanced")),
        ])

    def fit(self, texts, labels):
        self.pipeline.fit(texts, labels)
        return self

    def predict(self, texts):
        return self.pipeline.predict(texts)

    def save(self, path):
        joblib.dump(self.pipeline, path)

    @classmethod
    def load(cls, path) -> "EnglishPivotClassifier":
        obj = cls()
        obj.pipeline = joblib.load(path)
        return obj


class MultilingualNativeClassifier:
    def __init__(self, C: float = 1.0, ngram_range=(1, 3)):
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

    def save(self, path):
        joblib.dump(self.pipeline, path)

    @classmethod
    def load(cls, path) -> "MultilingualNativeClassifier":
        obj = cls()
        obj.pipeline = joblib.load(path)
        return obj
