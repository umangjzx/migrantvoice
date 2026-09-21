"""
Phase I -- generalisation probe (reliability check).

The template-generated corpus draws from a bounded, repeated slot
vocabulary, so a model reaching ~100% accuracy on its train/dev/test
splits is partly an artefact of that closed-world setup (documented as a
limitation in the report). This script hand-writes a small set of BRAND
NEW sentences -- never seen during data generation, using different
phrasing and, where possible, different vocabulary -- and runs them
through the trained LID and classification models, to sanity-check that
performance is not purely a memorisation artefact.

This is a qualitative/small-n spot check, not a statistically powered
evaluation (n=14, 2 per language) -- reported as such.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from config import MODEL_DIR, TAB_DIR  # noqa: E402
from src.lid import MLLidClassifier, rule_based_lid  # noqa: E402
from src.classification import MultilingualNativeClassifier  # noqa: E402

PROBES = [
    {"lang": "en", "domain": "healthcare",
     "text": "The doctor at the clinic near my room refused to see me without an appointment slip."},
    {"lang": "en", "domain": "transport",
     "text": "Every Sunday the shared van to the highway junction is too crowded for me to board."},
    {"lang": "hi", "domain": "wages",
     "text": "फैक्ट्री मालिक ने इस महीने मेरी पूरी तनख्वाह देने से इनकार कर दिया है।"},
    {"lang": "hi", "domain": "housing",
     "text": "बगल वाले कमरे में बिजली नहीं आती और मालिक शिकायत सुनने को तैयार नहीं है।"},
    {"lang": "bn", "domain": "legal_aid",
     "text": "একজন দালাল আমার সমস্ত জমানো টাকা নিয়ে পালিয়ে গেছে এবং ফোনও ধরছে না।"},
    {"lang": "bn", "domain": "workplace_safety",
     "text": "মেশিনের কাছে কোনো সতর্কতা চিহ্ন নেই এবং একজন সহকর্মী গতকাল হাত কেটে ফেলেছে।"},
    {"lang": "or", "domain": "govt_schemes",
     "text": "ମୋ ପିଲାର ଜନ୍ମ ପ୍ରମାଣପତ୍ର ଏଠାରେ ନାହିଁ, ସ୍କୁଲରେ ନାଁ ଲେଖାଇବାକୁ କଣ କରିବି?"},
    {"lang": "or", "domain": "healthcare",
     "text": "ରାତିରେ ଜ୍ୱର ବଢିଗଲେ ନିକଟସ୍ଥ କ୍ଲିନିକ୍ ବନ୍ଦ ରହିଥାଏ, ଏହା ପାଇଁ କେଉଁଠି ଯିବି?"},
    {"lang": "mr", "domain": "employment",
     "text": "ठेकेदाराने माझे ओळखपत्र अजून बनवले नाही आणि साईटवर तेच सतत मागतात."},
    {"lang": "mr", "domain": "transport",
     "text": "गावाकडे जाणाऱ्या शेवटच्या बसचे तिकीट आजकाल आधीच संपलेले असते."},
    {"lang": "ta", "domain": "legal_aid",
     "text": "எனது கையொப்பம் இல்லாமல் ஒரு ஒப்பந்தத்தில் என் பெயரை பயன்படுத்தியிருக்கிறார்கள்."},
    {"lang": "ta", "domain": "workplace_safety",
     "text": "மேலிடத்தில் இருந்து இறங்கும்போது பாதுகாப்பு கட்டு இல்லாததால் நேற்று ஒருவர் விழுந்தார்."},
    {"lang": "te", "domain": "govt_schemes",
     "text": "నా ఆధార్‌లో ఉన్న చిరునామా వేరే రాష్ట్రానిది, ఇక్కడ నమోదు చేసుకోవడం ఎలా?"},
    {"lang": "te", "domain": "wages",
     "text": "ప్రతి నెలా జీతం ఇచ్చే తేదీ మారుతూ ఉంటుంది, దీనివల్ల అద్దె కట్టడం కష్టమైంది."},
]


def main():
    df = pd.DataFrame(PROBES)

    lid_ml = MLLidClassifier.load(MODEL_DIR / "lid_ml_model.joblib")
    native_clf = MultilingualNativeClassifier.load(MODEL_DIR / "classifier_multilingual_native.joblib")

    df["pred_lang_rule"] = df.text.map(rule_based_lid)
    df["pred_lang_ml"] = lid_ml.predict(df.text)
    df["pred_domain_ml"] = native_clf.predict(df.text)

    df["lang_correct_rule"] = df.pred_lang_rule == df.lang
    df["lang_correct_ml"] = df.pred_lang_ml == df.lang
    df["domain_correct"] = df.pred_domain_ml == df.domain

    df.to_csv(TAB_DIR / "generalisation_probe.csv", index=False, encoding="utf-8-sig")

    print(f"n = {len(df)} hand-written, out-of-template probe sentences\n")
    print(f"LID rule-based accuracy: {df.lang_correct_rule.mean():.2%}")
    print(f"LID ML accuracy:         {df.lang_correct_ml.mean():.2%}")
    print(f"Domain classification accuracy: {df.domain_correct.mean():.2%}\n")

    with pd.option_context("display.max_colwidth", 60):
        print(df[["lang", "domain", "pred_lang_ml", "pred_domain_ml",
                   "lang_correct_ml", "domain_correct"]].to_string(index=False))

    print(f"\nsaved -> {TAB_DIR / 'generalisation_probe.csv'}")


if __name__ == "__main__":
    main()
