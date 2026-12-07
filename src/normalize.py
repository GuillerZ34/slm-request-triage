"""Deterministic label cleanup, applied identically to train / val / test.

Rules (written from principles, not tuned to any model's outputs):
1. macOS versions are not tracked (handled in schema.System).
2. For messages with NO supported product (off-topic, unsupported OS, hardware, HR...),
   urgency is decided by the text only:
       explicit urgency word (urgent, asap, immediately, critical, emergency) -> high
       an explicit deadline (by friday, end of month, next week, ...)           -> medium
       otherwise                                                                -> low
   Messages with a supported product keep their urgency (it is judged by the
   writer's stakes, see the generation prompt).

3. With --relabel-urgency, messages WITH a supported product also get a rule-based urgency
   (see supported_urgency). Use it on train/val only: the test set's urgency labels were
   reviewed one by one and must not be rewritten by a rule.

Usage:
    python -m src.normalize data/test_verified.jsonl
    python -m src.normalize data/train.jsonl data/val.jsonl --relabel-urgency
Each file is rewritten in place from its backup (<file>.bak, created on the first run),
so the command can be repeated safely.
"""
import argparse
import re
import shutil
from pathlib import Path

from src.schema import Example

URGENT = re.compile(r"\b(urgent|urgently|asap|immediately|critical|emergency)\b", re.I)
DEADLINE = re.compile(
    r"\b(by (monday|tuesday|wednesday|thursday|friday|saturday|sunday|tomorrow|tonight|end of (the )?(day|week|month|quarter))"
    r"|end of (the )?(week|month|quarter)|this week|next week|today|tomorrow|deadline|cob)\b",
    re.I,
)


HIGH = re.compile(
    r"\b(urgent|urgently|asap|immediately|critical|emergency|high[- ]priority|audits?|auditors?|legal"
    r"|furious|unacceptable|blocking|quickly|move fast|compliance mandate)\b", re.I)
NEGATED_HIGH = re.compile(r"\bnot (an? )?(emergency|urgent|critical)\b", re.I)
LOW = re.compile(
    r"\b(no rush|not urgent|no immediate|no pressure|just exploring|exploring|planning|proactive"
    r"|next (quarter|fiscal year)|evaluating|reboots are (actually )?fine|okay with scheduled reboots"
    r"|can schedule maintenance|reboots acceptable)\b", re.I)


def supported_urgency(text: str, products: list[str]) -> str:
    """high: explicit urgency / audit / escalation. low: exploring, planning, or a plain
    support-contract inquiry. medium: everything else (pressure without a stated emergency)."""
    if NEGATED_HIGH.search(text):
        return "low"
    if HIGH.search(text):
        return "high"
    if LOW.search(text) or products == ["enterprise_support"]:
        return "low"
    return "medium"


def no_product_urgency(text: str) -> str:
    if URGENT.search(text):
        return "high"
    if DEADLINE.search(text):
        return "medium"
    return "low"


def normalize(ex: Example, relabel_urgency: bool = False) -> Example:
    data = ex.model_dump()
    if not data["label"]["products"]:
        data["label"]["urgency"] = no_product_urgency(ex.text)
    elif relabel_urgency:
        data["label"]["urgency"] = supported_urgency(ex.text, data["label"]["products"])
    return Example.model_validate(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--relabel-urgency", action="store_true", help="rule-based urgency for supported-product messages (train/val only)")
    args = ap.parse_args()
    for name in args.files:
        path = Path(name)
        bak = path.with_suffix(path.suffix + ".bak")
        if not bak.exists():
            shutil.copy(path, bak)
        rows = [Example.model_validate_json(l) for l in bak.read_text(encoding="utf-8").splitlines() if l.strip()]
        out = [normalize(r, args.relabel_urgency) for r in rows]
        changed = sum(a.label != b.label for a, b in zip(rows, out))
        path.write_text("".join(e.model_dump_json() + "\n" for e in out), encoding="utf-8")
        print(f"{name}: {len(out)} examples, {changed} labels changed (backup: {bak.name})")


if __name__ == "__main__":
    main()
