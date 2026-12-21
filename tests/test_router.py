import hashlib
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import api  # noqa: E402
from src.semantic_router import SemanticRouter, calibrate_margin  # noqa: E402

DESC = {"wages": "unpaid wages salary", "employment": "job contractor", "healthcare": "doctor clinic hospital",
        "housing": "room landlord rent", "legal_aid": "police fraud lawyer", "govt_schemes": "ration scheme certificate",
        "transport": "bus train ticket", "workplace_safety": "machine injury safety"}


def stub_encoder(texts, dim=256):
    """Hashed bag of words, L2-normalised: enough structure to test routing logic without downloading a model."""
    out = np.zeros((len(texts), dim))
    for i, t in enumerate(texts):
        for w in t.lower().split():
            out[i, zlib.crc32(w.encode()) % dim] += 1
    n = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(n == 0, 1, n)


def router(threshold=0.1):
    return SemanticRouter(stub_encoder, threshold, DESC)


def test_confident_text_is_routed():
    r = router().route("the doctor at the clinic refused me", "en")
    assert r.action == "route" and r.domain == "healthcare" and r.margin > 0.1


def test_close_call_goes_to_a_human():
    r = router(threshold=0.9).route("the doctor at the clinic refused me", "en")
    assert r.action == "human" and r.domain is None and r.top_domain == "healthcare" and "low confidence" in r.reason


def test_romanised_text_always_goes_to_a_human():
    r = router(threshold=0.0).route("doctor clinic hospital doctor", "hi-rom")
    assert r.action == "human" and r.domain is None and "romanised" in r.reason


def test_calibrate_margin_picks_smallest_threshold_meeting_target():
    margins = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    correct = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1], bool)
    assert calibrate_margin(margins, correct, target=0.95, min_coverage=0.1) == 0.5
    assert calibrate_margin(margins, np.zeros(10, bool), target=0.9) == float("inf")


def test_unknown_confidence_never_routes_when_threshold_is_inf():
    assert router(threshold=float("inf")).route("doctor clinic", "en").action == "human"


class FakeLid:
    def predict(self, texts):
        return ["en" for _ in texts]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "get_components", lambda: (FakeLid(), router()))
    return TestClient(api.app)


def test_api_route(client):
    j = client.post("/route", json={"text": "no doctor at the clinic will see me"}).json()
    assert j["action"] == "route" and j["domain"] == "healthcare" and "Triage aid" in j["caveat"]
    assert client.post("/route", json={"text": "hi"}).status_code == 422
    assert client.get("/health").json()["status"] == "ok"


def test_api_503_when_models_missing(monkeypatch):
    monkeypatch.setattr(api, "_state", {})
    monkeypatch.setattr(api, "load_lid", lambda: (_ for _ in ()).throw(FileNotFoundError()))
    assert TestClient(api.app).post("/route", json={"text": "some grievance text"}).status_code == 503


def test_lid_hash_is_checked(tmp_path):
    (tmp_path / "lid_ml_model.joblib").write_bytes(b"not a model")
    (tmp_path / "MANIFEST.json").write_text(json.dumps({"lid_ml_model.joblib": hashlib.sha256(b"something else").hexdigest()}))
    with pytest.raises(ValueError, match="MANIFEST"):
        api.load_lid(tmp_path)


def test_shipped_lid_model_matches_manifest():
    m = Path(__file__).resolve().parent.parent / "models"
    assert json.loads((m / "MANIFEST.json").read_text())["lid_ml_model.joblib"] == hashlib.sha256((m / "lid_ml_model.joblib").read_bytes()).hexdigest()
