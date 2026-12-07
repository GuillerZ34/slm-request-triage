"""Hand-verify the test set, one example at a time. Resumable.

Usage:
    python -m src.review_test data/test.jsonl data/test_verified.jsonl

For each example you see the message and its label. Then:
    Enter  -> label is correct, keep it
    e      -> paste a corrected label (one line of JSON); it is validated before saving
    d      -> drop the example (ambiguous or bad)
    q      -> quit (progress is saved; run the same command to continue)
"""
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from src.schema import Example, label_ok


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python -m src.review_test <test.jsonl> <verified.jsonl>")
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    items = [Example.model_validate_json(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    seen = set()
    stats = {"kept": 0, "edited": 0, "dropped": 0}
    if dst.exists():
        for l in dst.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                seen.add(r["text"].strip())
    log = dst.with_suffix(".dropped.jsonl")
    if log.exists():
        seen |= {json.loads(l)["text"].strip() for l in log.read_text(encoding="utf-8").splitlines() if l.strip()}

    todo = [e for e in items if e.text.strip() not in seen]
    print(f"{len(seen)} reviewed, {len(todo)} to go\n")
    for i, ex in enumerate(todo, 1):
        print("=" * 70)
        print(f"[{i}/{len(todo)}] {ex.text}\n")
        print(json.dumps(ex.label.model_dump(), ensure_ascii=False, indent=2))
        while True:
            a = input("\nEnter=ok | e=edit | d=drop | q=quit > ").strip().lower()
            if a in ("", "e", "d", "q"):
                break
        if a == "q":
            break
        if a == "d":
            with open(log, "a", encoding="utf-8") as f:
                f.write(ex.model_dump_json() + "\n")
            stats["dropped"] += 1
            continue
        final = ex
        if a == "e":
            while True:
                raw = input("New label JSON > ").strip()
                try:
                    cand = Example(text=ex.text, label=json.loads(raw))
                    if not label_ok(cand):
                        print("Violates a rule (EOL / reboot). Fix it or press Ctrl+C.")
                        continue
                    final = cand
                    break
                except (json.JSONDecodeError, ValidationError) as e:
                    print("Invalid:", str(e)[:200])
            stats["edited"] += 1
        else:
            stats["kept"] += 1
        with open(dst, "a", encoding="utf-8") as f:
            f.write(final.model_dump_json() + "\n")
    print(f"\nThis session: {stats}. Verified file: {dst}")


if __name__ == "__main__":
    main()
