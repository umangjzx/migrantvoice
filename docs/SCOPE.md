# MigrantVoice -- Abstract & Scope (Phase I)

## Abstract

*(as submitted; see project cover page)* MigrantVoice: Multilingual Worker
Assistant is an AI-powered NLP system addressing the communication,
language and information-access challenges faced by migrant workers, via
a voice- and text-based multilingual interface. Phase I of the project
implements and evaluates the first three of the six planned NLP concepts:
**Multilingual NLP (Language Identification)**, **Machine Translation**,
and **Text Classification**.

## Scope of Phase I

### In scope

1. **Languages (7):** English, Hindi, Bengali, Odia, Marathi, Tamil,
   Telugu -- chosen to cover the dominant source states of internal
   labour migration in India (Hindi/Bengali/Odia belts) and the dominant
   destination states (Marathi/Tamil/Telugu regions), with English as the
   pivot/administrative language.
2. **Service domains (8):** wages, employment, healthcare, housing,
   legal_aid, govt_schemes, transport, workplace_safety.
3. **Concept 1 -- Multilingual NLP (Language Identification):** detect
   which of the 7 languages (plus 3 romanised/code-mixed variants:
   Hinglish, Banglish, Tanglish) an incoming message is written in, as the
   entry gate of the pipeline.
4. **Concept 2 -- Machine Translation:** translate a worker's message from
   their language into English (the pivot for downstream processing) and,
   symmetrically, translate a system response from English back into the
   worker's language.
5. **Concept 3 -- Text Classification:** route a message into one of the
   8 service domains, both (a) after translation to English and (b)
   directly on native-language text, to evaluate whether translation is
   actually necessary for this task.
6. **Data collection & pre-processing:** a parallel, slot-templated
   synthetic corpus (with simulated noise and romanisation) plus a real
   external parallel-corpus sample (AI4Bharat Samanantar), unicode
   normalisation, deduplication, and leakage-safe train/dev/test
   splitting.
7. **Integration evaluation:** the full LID -> MT -> Classification
   pipeline is evaluated end-to-end, with an ablation isolating LID error
   propagation from MT/classification error.

### Out of scope for Phase I (planned for Phase II)

* **Named Entity Recognition** over the extracted MONEY/DATE/DURATION/
  LOCATION/ORG/DOCUMENT/SCHEME/OCCUPATION entity types (entity-span
  annotations are already captured during data generation so Phase II can
  reuse the same corpus).
* **Question Answering** over a curated worker-rights knowledge base.
* **Speech Processing** (ASR front-end / TTS response output) -- Concept 1
  currently simulates ASR-style *text* noise (common speech-recogniser
  word confusions) as a stand-in signal for downstream robustness, but no
  audio I/O is implemented in Phase I.
* Any deployment-facing UI/API layer.

### Explicit non-goals / limitations (documented for evaluation honesty)

* The 8-domain x 7-language grievance-classification label space has no
  existing public benchmark; the synthetic corpus is a deliberate,
  documented design choice, not a substitute for one. Its *bounded slot
  vocabulary* means in-distribution accuracy is expected to be very high
  (near-ceiling for some models) and is validated further with a small
  hand-written out-of-template probe set to check for pure memorisation.
* Romanised text is used only to train/evaluate Language Identification;
  the Machine Translation model expects native-script input, so the
  end-to-end pipeline evaluation is scoped to the 7 canonical scripts.
* NLLB-200-distilled-600M is used pretrained/unmodified -- no fine-tuning
  was performed, for the reasons given in `src/translation.py`.
