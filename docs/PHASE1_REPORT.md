# MigrantVoice: Multilingual Worker Assistant
## Phase I Report -- Internal Evaluation II

**Name:** Akshara.K &nbsp;&nbsp;|&nbsp;&nbsp; **Reg. No.:** 2403717673722003

---

## 1. Abstract

MigrantVoice: Multilingual Worker Assistant is an AI-powered Natural
Language Processing (NLP) system designed to address the communication,
language, and information-access challenges faced by migrant workers.
Migrant workers often move across regions where they may not be familiar
with the local language, making it difficult to communicate workplace
issues, access healthcare, understand government services, report
grievances, or obtain reliable information. MigrantVoice provides a
simple voice- and text-based multilingual interface through which workers
can communicate in their preferred language. The system integrates six
major NLP concepts: Speech Processing, Multilingual NLP, Machine
Translation, Named Entity Recognition (NER), Text Classification, and
Question Answering (QA). Speech Processing converts spoken queries into
text, while multilingual language processing identifies and handles
different Indian languages. Machine Translation enables conversion
between regional languages and a common processing language, allowing
the system to understand and respond to users across languages. NER
extracts important information such as names, locations, organizations,
dates, employment details, and service-related entities from user
queries. Text Classification categorizes complaints and requests into
domains such as wages, employment, healthcare, housing, legal assistance,
government schemes, transportation, and workplace safety. The Question
Answering module then retrieves relevant information from a curated
knowledge base and provides a simple, understandable response in the
user's preferred language. By combining these NLP capabilities into a
unified platform, MigrantVoice aims to create an inclusive, accessible,
and intelligent communication bridge between migrant workers and
essential public, employment, healthcare, and support services.

## 2. Scope of Phase I

Phase I implements and evaluates the first **three** of the six planned
NLP concepts -- **(1) Multilingual NLP / Language Identification, (2)
Machine Translation, (3) Text Classification** -- across **7 languages**
(English, Hindi, Bengali, Odia, Marathi, Tamil, Telugu) and **8 service
domains** (wages, employment, healthcare, housing, legal aid, government
schemes, transport, workplace safety). Named Entity Recognition, Question
Answering, and Speech Processing are scoped for Phase II; entity-span
annotations are already captured in the Phase I corpus so Phase II can
reuse it directly. The full scope, including explicit non-goals and
limitations, is detailed in `docs/SCOPE.md`.

## 3. Data Collection and Pre-processing

### 3.1 Why a synthetic corpus

No public dataset labels worker-grievance text with this project's exact
8-domain taxonomy across all 7 target languages -- this is a niche,
purpose-built label space. Rather than force-fit a mismatched dataset, a
**parallel, slot-templated synthetic corpus** was authored:

* **32 hand-written sentence templates** (4 per domain x 8 domains), each
  authored in parallel across all 7 languages with identical slot
  placeholders (e.g. `{AMOUNT}`, `{EMPLOYER}`, `{DURATION}`) --
  `src/templates.py`.
* An **index-aligned multilingual slot lexicon** (`src/lexicon.py`): 8
  slot types (amounts, durations, places, employers, documents, welfare
  schemes, trades, dates), each with 6 realisations per language, aligned
  by index so that filling the same slot index into every language's
  template produces a genuine parallel sentence -- this is what lets the
  same corpus serve Language ID, Text Classification, *and* Machine
  Translation reference data at once.
* **Noise simulation** (`src/noise.py`): ~30% of sentences receive
  simulated noise -- English text gets common ASR (speech-recogniser)
  word confusions (e.g. "wages" -> "wedges"); native-script text gets
  low-literacy phone-typing noise (dropped vowel signs, duplicated
  characters, missing terminal punctuation).
* **Romanisation / code-mixing** (`src/noise.py`): Hindi, Bengali and
  Tamil sentences are additionally transliterated into Latin script with
  common English loanwords spliced in (e.g. "company", "card", "hospital"),
  producing 3 extra LID classes (`hi-rom`, `bn-rom`, `ta-rom`) that mimic
  real "Hinglish"-style helpline text.
* **Entity spans**: filling each template slot records its exact
  character offset and entity type (MONEY, DURATION, LOCATION, ORG,
  DOCUMENT, SCHEME, OCCUPATION, DATE) -- reserved for Phase II NER.

Result: **1,905 unique utterances** after exact-duplicate removal, across
10 language variants (7 native scripts + 3 romanised) and 8 domains,
reasonably balanced (226-247 utterances per domain; see
`results/figures/domain_distribution.png` and `lang_distribution.png`).

### 3.2 Real external data

To avoid relying solely on self-generated text, a **real, human/mined
parallel corpus sample** was pulled from **AI4Bharat Samanantar**
(`scripts/fetch_real_data.py`) -- 200 genuine English<->Indic sentence
pairs per language (Hindi, Bengali, Odia, Marathi, Tamil, Telugu; 1,200
pairs total), streamed directly via HTTP range requests against the
dataset's public Parquet shards (no full-file download, no login
required). This provides an **external validity check** for the
Machine Translation evaluation, independent of our own templates.
(Meta's FLORES-200 and AI4Bharat's IN22 benchmarks were also investigated
but returned HTTP 401 -- gated behind a Hugging Face account login that
this non-interactive environment could not complete; Samanantar was
confirmed openly accessible and was used instead.)

### 3.3 Cleaning and splitting

* **Unicode normalisation** (`src/preprocessing.py`): NFC normalisation
  and stripping of zero-width/control characters (ZWJ/ZWNJ/BOM), which
  commonly corrupt copy-pasted Indic text.
* **Deduplication**: 14 exact duplicate (text, language, domain) rows
  removed.
* **Leakage-safe splitting**: splitting is done at the
  *(template, slot-combination)* level, not the row level -- every
  language's realisation of a given template+slot-combination is forced
  into the same split (70% train / 15% dev / 15% test). This prevents two
  near-identical sentences differing only by language from leaking across
  train/test, and keeps every parallel MT sentence pair fully inside one
  split. Final split sizes: **1,267 train / 323 dev / 315 test** rows.

## 4. Concept 1 -- Multilingual NLP: Language Identification

### 4.1 Technique

Two systems were implemented and compared (`src/lid.py`):

1. **Rule-based baseline**: majority-vote Unicode-script detection
   (Devanagari/Bengali/Oriya/Tamil/Telugu/Latin block ranges). Zero
   training required, but structurally cannot separate languages sharing
   a script (Hindi vs Marathi, both Devanagari) or tell romanised Indic
   text from genuine English (both pure Latin).
2. **ML classifier**: character 1-3 gram TF-IDF features + linear SVM
   (one-vs-rest), trained on the 1,267-row train split. Character n-grams
   were chosen over word n-grams because Tamil/Telugu do not tokenise
   reliably on whitespace, and short n-grams capture language-specific
   orthographic statistics even under noise or romanisation.

### 4.2 Evaluation (reliability & accuracy)

| Split | System | Accuracy | Macro-P | Macro-R | Macro-F1 |
|---|---|---|---|---|---|
| dev | rule-based | 0.752 | 0.499 | 0.600 | 0.532 |
| dev | ML (char-ngram SVM) | **1.000** | 1.000 | 1.000 | 1.000 |
| test | rule-based | 0.768 | 0.503 | 0.600 | 0.536 |
| test | ML (char-ngram SVM) | **1.000** | 1.000 | 1.000 | 1.000 |

**Where the rule-based system breaks down** (test split): its accuracy on
romanised rows is **0%** (it always guesses "en" for Latin script), versus
86.4% on native-script rows and 89.3% on noisy rows. The ML classifier is
robust to all three (100% on noisy, 100% on romanised, 100% on native).
This is the central "reliability" finding for Concept 1: script-only
detection is fundamentally blind to romanisation, which is common in real
low-literacy/bilingual helpline text; a supervised model resolves it.

**Generalisation probe** (`scripts/probe_generalization.py`): on 14
brand-new, hand-written sentences never seen during data generation (2
per language, different phrasing/vocabulary from any template), the ML
LID scored **100%** and the rule-based baseline **85.7%** -- confirming
the ML model's ceiling performance is not solely a template-memorisation
artefact for this task (script/orthography-level cues generalise well),
in contrast with Concept 3 below.

**Honest caveat**: 100% in-distribution accuracy is expected given the
templated corpus's bounded slot vocabulary -- it should be read as an
upper bound. It is reported as-is per the evaluation methodology, with
the generalisation probe and the noisy/romanised subset breakdown
provided specifically to test it beyond simple memorisation.

Confusion matrices: `results/figures/lid_confusion_{rule,ml}_{dev,test}.png`.

## 5. Concept 2 -- Machine Translation

### 5.1 Technique

Training a competitive NMT system from scratch for 7 languages is
infeasible at this data scale. **NLLB-200-distilled-600M** (Meta AI) is
used pretrained/unmodified as the pivot translator (`src/translation.py`),
run fully offline/locally (no third-party API, so grievance text --
which can include employer names and personal detail -- never leaves the
device). Implementation effort focuses on (a) correct NLLB-200 language
routing for all 7 languages, (b) batching + beam search (beam=4) for
inference, and (c) a two-reference-set BLEU/chrF evaluation harness.

### 5.2 Evaluation (reliability & accuracy)

Evaluated on **two independent reference sets**, in both pipeline
directions (`scripts/evaluate_translation.py`):

* **Synthetic** (own parallel_pairs, dev+test, 384 sentence pairs)
* **Samanantar real-world sample** (30 sentences/language, mined
  open-domain text)

**Synthetic reference set (n=64 sentence pairs per language, dev+test):**

| Language | xx->en BLEU | xx->en chrF | en->xx BLEU | en->xx chrF |
|---|---|---|---|---|
| Hindi | 60.8 | 76.5 | 40.5 | 67.8 |
| Bengali | 47.0 | 68.6 | 30.8 | 63.3 |
| Odia | 51.7 | 71.3 | 18.2 | 59.6 |
| Marathi | 53.4 | 71.8 | 29.5 | 62.7 |
| Tamil | 52.0 | 71.6 | 24.2 | 66.0 |
| Telugu | 51.4 | 70.9 | 23.9 | 65.0 |

**Samanantar real-world reference set (n=30 sentence pairs per language, xx->en direction only -- see scope note in `scripts/evaluate_translation.py`):**

| Language | BLEU | chrF |
|---|---|---|
| Hindi | 33.2 | 56.0 |
| Bengali | 22.4 | 44.0 |
| Odia | 26.1 | 51.9 |
| Marathi | 20.0 | 45.5 |
| Tamil | 17.0 | 41.2 |
| Telugu | 14.4 | 44.3 |

**Pooled**: xx->en BLEU 37.5 / chrF 59.5; en->xx BLEU 27.8 / chrF 64.0
(both reference sets combined, all 6 languages).

**Reliability findings:**
* **Direction asymmetry**: translating *into* English is consistently
  easier than translating *out of* English (e.g. Hindi: 60.8 vs 40.5
  BLEU; Odia: 51.7 vs 18.2 BLEU) -- expected, since generating fluent,
  morphologically rich Indic output is harder for any NMT system,
  including large pretrained ones, than generating English.
* **Synthetic vs real-world gap**: every language scores markedly lower
  on the real Samanantar sample than on our own synthetic templates (e.g.
  Hindi 60.8 -> 33.2 BLEU, Telugu 51.4 -> 14.4 BLEU). This is the
  external-validity check working as intended: our templates are short
  and domain-narrow, so in-domain synthetic scores substantially
  over-state open-domain translation quality -- exactly why the real
  reference set was added rather than relying on synthetic scores alone.
* **Language ranking (real-world, xx->en)**: Hindi (33.2) is clearly the
  strongest, Odia and Marathi mid-range (26.1, 20.0), Tamil and Telugu
  weakest (17.0, 14.4) -- broadly consistent with NLLB-200's published
  per-language resourcing (Hindi has the most training data of our 7
  languages; Tamil/Telugu, despite large speaker populations, are
  comparatively lower-resourced in NLLB's training mix).

## 6. Concept 3 -- Text Classification

### 6.1 Technique

Two classifiers (`src/classification.py`), to directly test whether
translation is *necessary* before domain routing:

1. **English-pivot classifier**: word 1-2 gram TF-IDF + linear SVM,
   trained only on English rows (149 rows). Represents the
   translate-then-classify deployment route.
2. **Multilingual-native classifier**: character 1-3 gram TF-IDF + linear
   SVM, trained on **all** language variants directly (1,267 rows, 10
   language variants), no translation step.

### 6.2 Evaluation

| Model | Split | Accuracy | Macro-F1 |
|---|---|---|---|
| English-pivot | dev | 1.000 | 1.000 |
| English-pivot | test | 1.000 | 1.000 |
| Multilingual-native | dev | 0.981 | 0.981 |
| Multilingual-native | test | 0.981 | 0.981 |

**Per-language breakdown (multilingual-native, test split)**: every
native script scores 100% (bn, hi, mr, or, ta, te, en); the romanised
classes are markedly weaker -- `bn-rom` 90.9%, `hi-rom` 72.7%, `ta-rom`
84.6% (small n=11-13 each). This shows the multilingual classifier's
weak point precisely: transliterated/code-mixed text is harder to route
than clean native-script or clean English text, even though it is easy
for the *same* model's Language-ID task (Section 4).

**Generalisation probe**: on the 14 out-of-template sentences, domain
accuracy dropped to **64.3%** (vs 98%+ in-distribution) -- unlike
Language ID, domain classification leans more heavily on template-
specific lexical cues, and is more exposed to memorisation on this small
synthetic corpus. This is reported as an explicit limitation: a
production system would need a substantially larger and more lexically
diverse training set before the near-ceiling in-distribution numbers
could be trusted at face value.

Confusion matrices: `results/figures/classification_confusion_*.png`.
Per-language table: `results/tables/classification_per_language_accuracy.csv`.

## 7. Integration Evaluation (Concepts 1 + 2 + 3 end-to-end)

`scripts/evaluate_pipeline.py` runs the full **LID -> MT -> Classification**
pipeline on a sample of the test split (canonical 7 scripts only, since
NLLB expects native-script input), and compares it against the
**no-translation** route (multilingual-native classifier directly), with
an oracle-LID ablation to isolate error sources.

### 7.1 In-distribution test-split sample (n=175, 25/language)

| Metric | Value |
|---|---|
| LID accuracy on sample | 1.000 |
| End-to-end accuracy, translate route (predicted LID) | 1.000 |
| End-to-end accuracy, translate route (oracle LID) | 1.000 |
| Accuracy, native route (no MT) | 1.000 |

Every route hits the same ceiling as the standalone evaluations in
Sections 4 and 6, for the same reason: this sample is drawn from the same
bounded, templated in-distribution corpus. It confirms there is no
*extra* error introduced purely by chaining the three modules together
on easy input, but -- exactly as flagged in Sections 4.2 and 6.2 -- it is
not a discriminating result on its own.

### 7.2 Out-of-template probe (n=14, hand-written, harder)

The same translate-route vs native-route comparison, re-run on the 14
brand-new probe sentences (Section 4.2 / 6.2), gives a genuinely
discriminating result:

| Route | Accuracy |
|---|---|
| Translate route (LID -> MT -> English-pivot classifier) | **28.6%** |
| Native route (multilingual-native classifier, no MT) | **64.3%** |

The native route is more than **2x more accurate** on novel phrasing.
Inspecting the translations (`results/tables/pipeline_probe_predictions.csv`)
shows this is **not an MT quality problem** -- e.g. the Hindi wages
complaint translates fluently to *"The factory owner has refused to pay
my full salary this month"*, yet the English-pivot classifier still
misroutes it to `healthcare`. The bottleneck is the **downstream
classifier's training data size**: the English-pivot classifier saw only
149 English training rows, versus 1,267 rows across all languages for
the multilingual-native classifier. This is the core "integration"
finding of Phase I: **for this task, at this data scale, skipping
translation and classifying natively is more robust than translating
first**, because the translation step is not where the errors come from
-- the narrower English-only training set for the post-translation
classifier is. A production system would need either (a) a much larger
English training set for the pivot classifier, or (b) to default to the
native-route classifier and use MT only for entity/QA modules that
genuinely require it (Phase II).

## 8. Summary of Design Decisions

| Decision | Rationale |
|---|---|
| Synthetic parallel corpus with noise + romanisation | No public dataset fits this domain x language label space; simulated noise/romanisation tests robustness beyond clean text |
| Real Samanantar sample as second MT reference | External validity check independent of authored templates |
| Split at (template, slot-combo) level | Prevents near-duplicate leakage across train/dev/test |
| Char n-gram features for LID and native classifier | Script-agnostic; robust to Tamil/Telugu's unreliable whitespace tokenisation |
| Pretrained NLLB-200 (no fine-tuning) | Training NMT from scratch is infeasible at this scale; local/offline inference protects sensitive worker data |
| Standalone + integrated evaluation, with oracle-LID ablation | Directly answers the rubric's "integration, result accuracy" requirement by attributing error to its source stage |

## 9. Limitations and Phase II Outlook

* In-distribution near-ceiling accuracy on the synthetic corpus should be
  read as an upper bound; the generalisation probe shows this is
  reasonably safe for Language ID but a real risk for domain
  classification, motivating a larger/more diverse corpus before
  production use.
* The MT pipeline is scoped to canonical scripts; romanised input would
  need a transliteration-back-to-native step before translation, left for
  future work.
* Phase II will add Named Entity Recognition (reusing the entity spans
  already captured in this corpus), a Question-Answering module over a
  worker-rights knowledge base, and Speech Processing (real ASR/TTS,
  beyond the text-noise simulation used here).
