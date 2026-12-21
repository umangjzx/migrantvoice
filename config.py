"""
MigrantVoice: Multilingual Worker Assistant
Central configuration for paths, languages, label spaces and model choices.

Author : Akshara.K   (Reg. 2403717673722003)
Course : Natural Language Processing -- Internal Evaluation II
"""

from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"
FIG_DIR = RESULT_DIR / "figures"
TAB_DIR = RESULT_DIR / "tables"
METRIC_DIR = RESULT_DIR / "metrics"
DOC_DIR = ROOT / "docs"

for _d in (RAW_DIR, PROC_DIR, MODEL_DIR, FIG_DIR, TAB_DIR, METRIC_DIR, DOC_DIR):
    try:
        _d.mkdir(parents=True, exist_ok=True)
    except OSError:  # read-only filesystem (e.g. the API container); only the scripts need these folders
        pass

# --------------------------------------------------------------------------
# Languages in scope
#   Chosen to cover the dominant *source* states of internal labour migration
#   in India (UP/Bihar -> Hindi, West Bengal -> Bengali, Odisha -> Odia) and
#   the dominant *destination*/second-language states (Maharashtra -> Marathi,
#   Tamil Nadu -> Tamil, Telangana/AP -> Telugu), plus English as the pivot.
# --------------------------------------------------------------------------
LANGUAGES = {
    "en": {"name": "English",  "script": "Latin",      "nllb": "eng_Latn", "iso3": "eng"},
    "hi": {"name": "Hindi",    "script": "Devanagari", "nllb": "hin_Deva", "iso3": "hin"},
    "bn": {"name": "Bengali",  "script": "Bengali",    "nllb": "ben_Beng", "iso3": "ben"},
    "or": {"name": "Odia",     "script": "Oriya",      "nllb": "ory_Orya", "iso3": "ory"},
    "mr": {"name": "Marathi",  "script": "Devanagari", "nllb": "mar_Deva", "iso3": "mar"},
    "ta": {"name": "Tamil",    "script": "Tamil",      "nllb": "tam_Taml", "iso3": "tam"},
    "te": {"name": "Telugu",   "script": "Telugu",     "nllb": "tel_Telu", "iso3": "tel"},
}

LANG_CODES = list(LANGUAGES.keys())

# Romanised / code-mixed variants are treated as *separate* LID classes,
# because script alone cannot disambiguate them.  e.g. "hi-rom" = Hinglish.
ROMANISED_CODES = ["hi-rom", "bn-rom", "ta-rom"]
LID_LABELS = LANG_CODES + ROMANISED_CODES

PIVOT_LANG = "en"  # common processing language for downstream NLP modules

# --------------------------------------------------------------------------
# Text-classification label space (worker-service domains)
# --------------------------------------------------------------------------
DOMAINS = [
    "wages",
    "employment",
    "healthcare",
    "housing",
    "legal_aid",
    "govt_schemes",
    "transport",
    "workplace_safety",
]

DOMAIN_DESCRIPTIONS = {
    "wages":            "Unpaid / underpaid / delayed wages, minimum wage, deductions, overtime",
    "employment":       "Job search, contracts, registration, termination, skilling, labour cards",
    "healthcare":       "Illness, hospitals, insurance cards, maternity, medicines, ESIC",
    "housing":          "Rent, deposits, labour camps, sanitation, eviction, shelters",
    "legal_aid":        "Legal help, police, document seizure, fraud by agents, labour court",
    "govt_schemes":     "Welfare schemes, ration portability, pensions, Aadhaar, bank accounts",
    "transport":        "Travel home, tickets, buses, fares, lost luggage, travel allowance",
    "workplace_safety": "PPE, accidents, injury compensation, hazardous work, working hours",
}

# --------------------------------------------------------------------------
# Entity types (used by the gazetteer built in Phase I, consumed by NER in
# Phase II).  Declared here so the label space stays stable across phases.
# --------------------------------------------------------------------------
ENTITY_TYPES = [
    "PERSON", "LOCATION", "ORG", "DATE", "DURATION",
    "MONEY", "DOCUMENT", "SCHEME", "OCCUPATION",
]

# --------------------------------------------------------------------------
# Dataset construction
# --------------------------------------------------------------------------
RANDOM_SEED = 42
SPLIT_RATIOS = {"train": 0.70, "dev": 0.15, "test": 0.15}

# Number of slot-filled realisations generated per (template, language) pair
REALISATIONS_PER_TEMPLATE = 6

# Fraction of utterances that receive simulated ASR / typing noise
NOISE_RATE = 0.30

# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
MT_MODEL_NAME = "facebook/nllb-200-distilled-600M"
MT_MAX_NEW_TOKENS = 96
MT_BATCH_SIZE = 8

# --------------------------------------------------------------------------
# Phase plan (documented so the report and the code stay in sync)
# --------------------------------------------------------------------------
PHASE_PLAN = {
    "phase_1": [
        "C1: Multilingual NLP  -- language identification & script normalisation",
        "C2: Machine Translation -- Indic <-> English pivot translation",
        "C3: Text Classification -- 8-way grievance/service domain routing",
    ],
    "phase_2": [
        "C4: Named Entity Recognition -- worker-domain entity extraction",
        "C5: Question Answering -- knowledge-base QA over worker rights",
        "C6: Speech Processing -- ASR front-end and TTS response output",
    ],
}
