from src.agent import build_graph, draft_reply, run
from src.infer import finalize
import json


def fake(label: dict, valid_json=True):
    def triage_fn(text):
        raw = json.dumps(label) if valid_json else "not json"
        return finalize(text, raw, 0.0)
    return triage_fn


BASE = {"products": ["live_kernel_patching"], "systems": [{"name": "RHEL", "version": "9"}],
        "server_count": 50, "reboot_constraint": True, "urgency": "medium", "needs_human": False}


def never_asked(_):
    raise AssertionError("human should not be asked")


def test_routine_request_gets_auto_draft():
    out = run(build_graph(fake(BASE)), "RHEL 9, 50 servers", never_asked)
    assert out["status"] == "auto_draft" and out["draft"]


def test_high_urgency_is_escalated():
    out = run(build_graph(fake({**BASE, "urgency": "high"})), "urgent", never_asked)
    assert out["status"] == "escalated_with_draft" and out["escalated"] is True


def test_needs_human_pauses_and_resumes_with_reply():
    asked = []
    def ask(payload):
        asked.append(payload)
        return "reply"
    out = run(build_graph(fake({**BASE, "needs_human": True})), "weird request", ask)
    assert len(asked) == 1 and out["status"] == "approved_with_draft" and out["draft"]


def test_human_can_discard():
    out = run(build_graph(fake({**BASE, "products": [], "needs_human": True})), "sell me servers", lambda p: "discard")
    assert out["status"] == "discarded_by_human" and out["draft"] is None


def test_invalid_model_output_goes_to_human():
    asked = []
    out = run(build_graph(fake(BASE, valid_json=False)), "hello", lambda p: asked.append(p) or "discard")
    assert asked and asked[0]["valid"] is False and out["status"] == "discarded_by_human"


def test_draft_asks_for_missing_information():
    d = draft_reply({"products": ["live_kernel_patching"], "systems": [], "server_count": None, "reboot_constraint": None})
    assert "operating systems" in d and "how many servers" in d and "reboots" in d


def test_out_of_scope_draft_does_not_ask_quote_questions():
    d = draft_reply({"products": [], "systems": [], "server_count": None, "reboot_constraint": None})
    assert "outside that scope" in d and "how many servers" in d.lower().replace("roughly ", "")
    assert "could you tell us" not in d
