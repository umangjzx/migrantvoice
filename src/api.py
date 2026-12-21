"""FastAPI: POST /route {text} -> language, domain (or "human"), confidence margin. GET /health."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from config import MODEL_DIR
from src.lid import MLLidClassifier, rule_based_lid
from src.semantic_router import SemanticRouter

app = FastAPI(title="MigrantVoice Routing API", version="2.0.0")
CAVEAT = ("Triage aid only. On synthetic template text the router sends about 60% of messages on at roughly 83% accuracy; "
          "on a 14-sentence hand-written probe only 5 were routed and 3 of those were right. Have a person review anything important.")
_state: dict = {}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_lid(models_dir: Path = Path(MODEL_DIR)) -> MLLidClassifier:
    """Load the language-ID model only if it matches models/MANIFEST.json (joblib files can run code when loaded)."""
    manifest = json.loads((models_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    path = models_dir / "lid_ml_model.joblib"
    if manifest.get(path.name) != _sha256(path):
        raise ValueError("lid_ml_model.joblib does not match MANIFEST.json; refusing to load")
    return MLLidClassifier.load(path)


def get_components():
    if "router" not in _state:
        try:
            _state["lid"], _state["router"] = load_lid(), SemanticRouter.load()
        except Exception as exc:     # missing model files, no encoder download, hash mismatch
            raise HTTPException(503, f"models unavailable ({type(exc).__name__})") from exc
    return _state["lid"], _state["router"]


class Req(BaseModel):
    text: str = Field(min_length=3, max_length=1000)


@app.get("/health")
def health():
    return {"status": "ok", "loaded": "router" in _state, "encoder": os.environ.get("MV_EMBED_MODEL", "intfloat/multilingual-e5-small")}


@app.post("/route")
def route(req: Req):
    lid, router = get_components()
    lang = str(lid.predict([req.text])[0])
    r = router.route(req.text, lang)
    return {"language": lang, "language_rule_based": rule_based_lid(req.text), "action": r.action, "domain": r.domain,
            "best_guess": r.top_domain, "margin": round(r.margin, 4), "reason": r.reason, "caveat": CAVEAT}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.api:app", host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")))
