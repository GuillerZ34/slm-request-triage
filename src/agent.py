"""Support-inbox agent built with LangGraph around the triage model.

    message -> triage (small model) -> route
        needs_human or invalid output ->  human_review (graph PAUSES, a person decides) -> reply | discard
        urgency == high               ->  escalate (flagged for the on-call team) -> draft reply
        otherwise                     ->  draft reply
The model only classifies. Replies are deterministic templates, and nothing is ever sent:
the agent prepares drafts and a human sends them.

Usage:
    python -m src.agent "We run CentOS 7 on 200 servers and cannot afford reboots."          # loads the model locally
    python -m src.agent --api http://127.0.0.1:8000 "Do you sell Dell servers?"              # uses the running API
"""
import argparse
import uuid
from typing import Callable, Optional, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

PRODUCT_NAMES = {
    "live_kernel_patching": "live kernel patching",
    "extended_os_support": "extended support for end-of-life operating systems",
    "library_patching": "live library patching (glibc, OpenSSL)",
    "enterprise_support": "enterprise support for AlmaLinux / Rocky Linux",
}


class State(TypedDict, total=False):
    text: str
    triage: dict
    valid: bool
    escalated: bool
    human_decision: str      # "reply" | "discard"
    draft: Optional[str]
    status: str


def draft_reply(triage: dict) -> str:
    products = [PRODUCT_NAMES[p] for p in triage.get("products", []) if p in PRODUCT_NAMES]
    if not products:
        # nothing we sell matched: do not ask quote questions that do not apply
        return "\n".join([
            "Hello,", "", "Thanks for reaching out.",
            "We provide live patching and extended security support for Linux systems, and this request",
            "looks outside that scope. If you have Linux servers you need to keep patched, tell us which",
            "operating systems and roughly how many servers, and we will be glad to help.",
            "", "Best regards,", "Support team"])
    lines = ["Hello,", "", "Thanks for reaching out."]
    if products:
        lines.append("Based on your message, this looks like a fit for: " + "; ".join(products) + ".")
    questions = []
    if not triage.get("systems"):
        questions.append("Which operating systems and versions do you run?")
    if triage.get("server_count") is None:
        questions.append("Roughly how many servers are involved?")
    if triage.get("reboot_constraint") is None and "live_kernel_patching" in triage.get("products", []):
        questions.append("Are reboots acceptable in your maintenance windows?")
    if questions:
        lines += ["", "To prepare an accurate quote, could you tell us:"] + [f"- {q}" for q in questions]
    lines += ["", "Best regards,", "Support team"]
    return "\n".join(lines)


def build_graph(triage_fn: Callable[[str], dict]):
    def triage_node(state: State) -> State:
        out = triage_fn(state["text"])
        return {"triage": out["triage"], "valid": out["valid"]}

    def route(state: State) -> str:
        if not state["valid"] or state["triage"]["needs_human"]:
            return "human_review"
        if state["triage"]["urgency"] == "high":
            return "escalate"
        return "draft"

    def escalate_node(state: State) -> State:
        return {"escalated": True}

    def human_review_node(state: State) -> State:
        decision = interrupt({"text": state["text"], "triage": state["triage"], "valid": state["valid"],
                              "question": "Reply to this message or discard it? ('reply' / 'discard')"})
        return {"human_decision": decision}

    def after_human(state: State) -> str:
        return "draft" if state["human_decision"] == "reply" else "discard"

    def draft_node(state: State) -> State:
        status = "escalated_with_draft" if state.get("escalated") else (
            "approved_with_draft" if state.get("human_decision") == "reply" else "auto_draft")
        return {"draft": draft_reply(state["triage"]), "status": status}

    def discard_node(state: State) -> State:
        return {"draft": None, "status": "discarded_by_human"}

    g = StateGraph(State)
    g.add_node("triage", triage_node)
    g.add_node("escalate", escalate_node)
    g.add_node("human_review", human_review_node)
    g.add_node("draft", draft_node)
    g.add_node("discard", discard_node)
    g.add_edge(START, "triage")
    g.add_conditional_edges("triage", route, {"human_review": "human_review", "escalate": "escalate", "draft": "draft"})
    g.add_edge("escalate", "draft")
    g.add_conditional_edges("human_review", after_human, {"draft": "draft", "discard": "discard"})
    g.add_edge("draft", END)
    g.add_edge("discard", END)
    return g.compile(checkpointer=MemorySaver())


def run(graph, text: str, ask_human: Callable[[dict], str]) -> State:
    """Run one message. If the graph pauses for a human, ask_human(payload) returns 'reply' or 'discard'."""
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
    result = graph.invoke({"text": text}, cfg)
    while result.get("__interrupt__"):
        payload = result["__interrupt__"][0].value
        result = graph.invoke(Command(resume=ask_human(payload)), cfg)
    return result


def api_triage(url: str) -> Callable[[str], dict]:
    import requests

    def call(text: str) -> dict:
        r = requests.post(url.rstrip("/") + "/triage", json={"text": text}, timeout=120)
        r.raise_for_status()
        return r.json()
    return call


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("--api", help="base URL of a running API; if omitted the model is loaded locally")
    ap.add_argument("--adapter", default="models/adapter_v2")
    args = ap.parse_args()

    if args.api:
        triage_fn = api_triage(args.api)
    else:
        from src.infer import Triager
        triage_fn = Triager(args.adapter).predict

    def ask(payload: dict) -> str:
        print("\n--- HUMAN REVIEW NEEDED ---")
        print("Message:", payload["text"])
        print("Triage :", payload["triage"], "(valid)" if payload["valid"] else "(INVALID model output)")
        while True:
            a = input(payload["question"] + " > ").strip().lower()
            if a in ("reply", "discard"):
                return a

    out = run(build_graph(triage_fn), args.text, ask)
    print("\nStatus :", out["status"])
    print("Triage :", out["triage"])
    if out.get("draft"):
        print("\nDraft reply (NOT sent):\n" + out["draft"])


if __name__ == "__main__":
    main()
