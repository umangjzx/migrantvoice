"""
End-to-end MigrantVoice pipeline: Concept 1 (LID) -> Concept 2 (MT) ->
Concept 3 (Classification), used both for a live demo and for the
"integration" evaluation the rubric asks for across Concepts 2 and 3.

Two paths are supported for a non-English message:
  * route via translation:  text -> LID -> MT(->en) -> EnglishPivotClassifier
  * route natively:         text -> LID -> MultilingualNativeClassifier

For an English message, LID should predict "en" and the text goes to the
EnglishPivotClassifier directly (no translation needed).
"""

from __future__ import annotations

from dataclasses import dataclass

from config import LANG_CODES
from src.lid import rule_based_lid, MLLidClassifier
from src.classification import EnglishPivotClassifier, MultilingualNativeClassifier
from src.translation import NLLBTranslator

# Romanised LID labels map back to their base language for the MT step,
# since NLLB expects native-script input; this is a documented scope
# boundary (see src/translation.py docstring / report Section on scope).
_ROMAN_BASE = {"hi-rom": "hi", "bn-rom": "bn", "ta-rom": "ta"}


@dataclass
class PipelineResult:
    text: str
    predicted_lang: str
    translated_text: str | None
    predicted_domain_translate_route: str | None
    predicted_domain_native_route: str
    used_mt: bool


class MigrantVoicePipeline:
    def __init__(self, lid_model: MLLidClassifier,
                 english_clf: EnglishPivotClassifier,
                 native_clf: MultilingualNativeClassifier,
                 translator: NLLBTranslator | None = None):
        self.lid_model = lid_model
        self.english_clf = english_clf
        self.native_clf = native_clf
        self.translator = translator

    def run(self, text: str, use_gold_lang: str | None = None) -> PipelineResult:
        pred_lang = use_gold_lang or self.lid_model.predict([text])[0]
        native_domain = self.native_clf.predict([text])[0]

        translated = None
        translate_domain = None
        used_mt = False

        base_lang = _ROMAN_BASE.get(pred_lang, pred_lang)
        if base_lang in LANG_CODES and self.translator is not None:
            used_mt = True
            if base_lang == "en":
                translated = text
            else:
                translated = self.translator.translate([text], base_lang, "en")[0]
            translate_domain = self.english_clf.predict([translated])[0]

        return PipelineResult(
            text=text, predicted_lang=pred_lang, translated_text=translated,
            predicted_domain_translate_route=translate_domain,
            predicted_domain_native_route=native_domain, used_mt=used_mt,
        )
