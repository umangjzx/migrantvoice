# MigrantVoice: Multilingual Worker Assistant

**Phase I implementation** -- Multilingual NLP (Language Identification),
Machine Translation, and Text Classification for an AI assistant that lets
migrant workers describe grievances/requests in their own language (English,
Hindi, Bengali, Odia, Marathi, Tamil, Telugu) and be routed to the right
service domain.

Name: Akshara.K &nbsp;&nbsp;|&nbsp;&nbsp; Reg. No.: 2403717673722003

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
