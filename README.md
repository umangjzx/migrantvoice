# MigrantVoice: Multilingual Worker Assistant

**Phase I implementation** -- Multilingual NLP (Language Identification),
Machine Translation, and Text Classification for an AI assistant that lets
migrant workers describe grievances/requests in their own language (English,
Hindi, Bengali, Odia, Marathi, Tamil, Telugu) and be routed to the right
service domain.

Name: Akshara.K &nbsp;&nbsp;|&nbsp;&nbsp; Reg. No.: 2403717673722003

## Upgrade: honest evaluation, zero-shot router, API

**The measurement that matters.** All 32 sentence templates appear in train, dev and test (only the slot fillers differ), so the
supervised classifiers memorise templates. Holding out whole templates (4 folds, one template per domain each time):

| | Provided split | Unseen templates |
|---|---|---|
| Native-script classifier (all languages) | 98.1% | **16.8%** |
| English-pivot classifier | 100% | **18.2%** |
| Language ID (ML) | | 100% (script cues, so it is fine) |
| Chance | | 12.5% |

The 100% results in `results/metrics/` therefore measure memorisation, not routing quality.

**What I added** (`src/semantic_router.py`, `src/api.py`, `scripts/evaluate_semantic_router.py`): a zero-shot router that compares a
multilingual sentence encoder (`intfloat/multilingual-e5-small`, free, local; set `MV_EMBED_MODEL` for `-base`, about 4 points better) with the
domain descriptions in `config.py`. It uses no training data, so there is nothing to memorise. On all 1,919 synthetic rows:
66.5% overall, 72.3% in native script (bn/hi/mr/or/ta/te 68-72%, English 84%), but **12-23% for romanised text**, so romanised messages are
always handed to a person. A margin threshold calibrated on train+dev rows (target 85%) sends about 61% of test messages on at 82.8% accuracy
and passes the rest to a human.

**Limits, stated plainly.** The data is synthetic and templated. On the 14 hand-written probe sentences the zero-shot router got 36% (the
old SVM got 64%) and routed only 5, 3 of them correctly; n=14 is far too small to rank them, but it means neither is ready to act
unsupervised. Real labelled grievances are the missing ingredient. Treat `/route` as triage.

```bash
python scripts/evaluate_semantic_router.py     # reproduces the table, recalibrates the threshold
python -m src.api                              # POST /route {"text": "..."}, GET /health
python -m pytest tests -q                      # 9 tests, no model download needed
```
`/route` returns the language, `action` (`route` or `human`), the domain (null when a human should decide), the best guess and the confidence margin.
The language-ID model is loaded only if its sha256 matches `models/MANIFEST.json`.

## Architecture

Two code paths share the language-ID step: the served `/route` API (zero-shot router) and the Phase I research pipeline (LID, then MT, then supervised classifiers) that the scripts evaluate.

```mermaid
flowchart LR
    User["Client"] -->|"POST /route"| API["FastAPI app<br/>src/api.py"]
    API --> LID["MLLidClassifier<br/>char n-gram TF-IDF + LinearSVC"]
    Manifest["models/MANIFEST.json<br/>sha256 check"] -.->|"verifies before load"| LIDM[("lid_ml_model.joblib")]
    LIDM --> LID
    LID -->|"language"| Router["SemanticRouter<br/>src/semantic_router.py"]
    Cfg[("models/semantic_router.json<br/>margin threshold")] --> Router
    Desc["DOMAIN_DESCRIPTIONS<br/>config.py"] --> Router
    Enc["sentence-transformers encoder<br/>multilingual-e5-small"] --> Router
    Router -->|"margin ok"| Route["action: route + domain"]
    Router -->|"low margin or romanised hi/bn/ta"| Human["action: human"]

    subgraph phase1["Phase I evaluation pipeline"]
        Scripts["scripts/*.py"] --> Data[("data/raw and data/processed")]
        Data --> Pipe["MigrantVoicePipeline<br/>src/pipeline.py"]
        Pipe --> PLID["LID"]
        PLID --> MT["NLLBTranslator<br/>src/translation.py"]
        MT --> EN["EnglishPivotClassifier"]
        PLID --> NAT["MultilingualNativeClassifier"]
        Pipe --> Results[("results/metrics and results/tables")]
    end
```

```mermaid
sequenceDiagram
    participant C as Client
    participant A as src/api.py
    participant L as MLLidClassifier
    participant R as SemanticRouter
    C->>A: POST /route {text}
    A->>L: predict(text)
    L-->>A: language
    A->>R: route(text, language)
    R-->>A: action, domain, margin, reason
    A-->>C: JSON with caveat
```

- `src/api.py`: FastAPI app (`GET /health`, `POST /route`); loads the LID model only if its sha256 matches `models/MANIFEST.json`.
- `src/lid.py`: rule-based script detector and the ML language identifier.
- `src/semantic_router.py`: zero-shot router comparing encoder embeddings with the domain descriptions in `config.py`; hands off to a human on low margin or romanised hi/bn/ta.
- `src/pipeline.py`, `src/translation.py`, `src/classification.py`: Phase I LID, NLLB-200 translation and the two supervised classifiers.
- `scripts/`: one script per stage, producing `data/`, `models/` and `results/`.
- `Dockerfile` and `.github/workflows/ci.yml`: the API image (`python -m src.api`) and the pytest run.

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm   # only needed for later phases
python scripts/download_mt_model.py       # one-off: caches NLLB-200 (~2.5GB, needs network)
```

## Reproduce everything

```bash
python scripts/run_phase1.py
```

Or run each step individually (in this order):

| Step | Script | Produces |
|---|---|---|
| Data generation | `scripts/generate_dataset.py` | `data/raw/utterances.{jsonl,csv}`, `data/raw/parallel_pairs.csv` |
| Real data fetch | `scripts/fetch_real_data.py` | `data/raw/samanantar_sample.csv` |
| Pre-processing | `scripts/preprocess.py` | `data/processed/{train,dev,test}.csv`, distribution figures |
| Concept 1: LID | `scripts/train_lid.py` | `models/lid_ml_model.joblib`, `results/metrics/lid_metrics.json` |
| Concept 3: Classification | `scripts/train_classification.py` | `models/classifier_*.joblib`, `results/metrics/classification_metrics.json` |
| Concept 2: MT evaluation | `scripts/evaluate_translation.py` | `results/tables/translation_metrics.csv` |
| Integration (1+2+3) | `scripts/evaluate_pipeline.py` | `results/tables/pipeline_predictions.csv` |
| Generalisation probe | `scripts/probe_generalization.py` | `results/tables/generalisation_probe.csv` |

## Project layout

```
config.py                 languages, domains, entity types, paths, seeds
src/
  lexicon.py               index-aligned multilingual slot vocabulary
  templates.py              32 domain-labelled sentence templates x 7 languages
  noise.py                  ASR/typing-noise + romanisation simulators
  preprocessing.py          text normalisation shared by every module
  lid.py                    Concept 1: rule-based + ML language ID
  translation.py            Concept 2: NLLB-200 pivot translator
  classification.py         Concept 3: domain classifiers
  pipeline.py                end-to-end LID -> MT -> Classification
  evaluation/                metric + plotting helpers per concept
scripts/                    one script per pipeline stage (see table above)
data/{raw,processed}/       generated + fetched datasets
models/                     trained sklearn pipelines (joblib)
results/{figures,tables,metrics}/  everything the report cites
docs/                        written report(s)
```

## Design decisions (see `docs/` for full write-up)

* **Synthetic + real data**: the 8 grievance domains x 7 languages label
  space has no ready-made public dataset, so a parallel, slot-templated
  synthetic corpus was authored (`src/templates.py`, `src/lexicon.py`) with
  simulated ASR/typing noise and romanised (code-mixed) variants. This is
  supplemented with a real, human/mined parallel corpus sample
  (AI4Bharat Samanantar) as an external validity check for translation
  quality.
* **Pretrained pivot MT**: NLLB-200-distilled-600M is used as-is (no
  fine-tuning) -- training competitive NMT from scratch is infeasible at
  this data scale; the implementation effort instead goes into correct
  multilingual routing and a rigorous two-reference-set BLEU/chrF
  evaluation harness, run fully offline/locally for data privacy.
* **Integration evaluation**: Concepts 1-3 are evaluated both standalone
  and as an end-to-end pipeline, with an oracle-LID ablation to separate
  language-identification errors from translation/classification errors.
