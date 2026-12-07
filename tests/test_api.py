import json

from fastapi.testclient import TestClient

from src.api import create_app
from src.infer import finalize


class FakeTriager:
    """Stands in for the real model so API tests need no GPU / weights / torch."""
    def __init__(self, raw):
        self.raw = raw

    def predict(self, text):
        return finalize(text, self.raw, 0.01)


GOOD = json.dumps({"products": ["library_patching"], "systems": [{"name": "Ubuntu", "version": "20.04"}],
                   "server_count": 30, "reboot_constraint": True, "urgency": "medium", "needs_human": False})


def test_health_and_triage_applies_rules():
    with TestClient(create_app(FakeTriager(GOOD))) as c:
        assert c.get("/health").json() == {"status": "ok", "model_loaded": True}
        r = c.post("/triage", json={"text": "Ubuntu 20.04 fleet, 30 nodes"})
        assert r.status_code == 200
        body = r.json()
        assert body["valid"] is True
        assert "extended_os_support" in body["triage"]["products"]   # rule layer added it (20.04 is EOL)


def test_invalid_model_output_falls_back_to_human():
    with TestClient(create_app(FakeTriager("sorry, I cannot do that"))) as c:
        body = c.post("/triage", json={"text": "hello"}).json()
        assert body["valid"] is False and body["triage"]["needs_human"] is True


def test_rejects_empty_text():
    with TestClient(create_app(FakeTriager(GOOD))) as c:
        assert c.post("/triage", json={"text": ""}).status_code == 422


def test_home_page_is_served():
    with TestClient(create_app(FakeTriager(GOOD))) as c:
        r = c.get("/")
        assert r.status_code == 200 and "Request triage" in r.text and "fetch(" in r.text
