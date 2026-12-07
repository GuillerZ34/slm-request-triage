"""Build the results table from results/*_metrics.json and write it into README.md.

Usage:  python -m src.make_report
Replaces everything between <!-- RESULTS:START --> and <!-- RESULTS:END --> in README.md.
"""
import json
from pathlib import Path

ROWS = [
    ("LLM baseline: Nemotron 3 Ultra 550B, 6-shot prompt (API, free tier)", "baseline_rules"),
    ("Fine-tuned v1: Qwen2.5-0.5B + LoRA (T4 GPU)", "finetuned_rules"),
    ("Fine-tuned v2: urgency labels cleaned (T4 GPU)", "finetuned_v2_rules"),
    ("Fine-tuned v2 on a laptop CPU (8 threads, merged fp32)", "finetuned_cpu"),
]
COLUMNS = [
    ("Exact match", lambda m: pct(m["exact_match"])),
    ("Exact, excl. urgency", lambda m: pct(m.get("exact_match_excl_urgency"))),
    ("Products F1", lambda m: "n/a" if m["products_micro_f1"] is None else f"{m['products_micro_f1']:.3f}"),
    ("Systems", lambda m: pct(m["field_accuracy"]["systems"])),
    ("Server count", lambda m: pct(m["field_accuracy"]["server_count"])),
    ("Reboot", lambda m: pct(m["field_accuracy"]["reboot_constraint"])),
    ("Urgency", lambda m: pct(m["field_accuracy"]["urgency"])),
    ("Valid JSON", lambda m: pct(m["json_valid_rate"])),
    ("Latency p50 / p95", lambda m: f"{m['latency_p50_s']:.1f} s / {m['latency_p95_s']:.1f} s"),
]


def pct(x):
    return "n/a" if x is None else f"{x * 100:.0f}%"


def render(rows) -> str:
    """rows: list of (label, metrics dict)."""
    head = "| Model | " + " | ".join(c for c, _ in COLUMNS) + " |"
    sep = "|---|" + "---|" * len(COLUMNS)
    lines = [head, sep]
    for label, m in rows:
        lines.append(f"| {label} | " + " | ".join(f(m) for _, f in COLUMNS) + " |")
    return "\n".join(lines)


def main():
    rows = []
    for label, name in ROWS:
        p = Path("results") / f"{name}_metrics.json"
        if p.exists():
            rows.append((label, json.loads(p.read_text(encoding="utf-8"))))
        else:
            print(f"skipping {name}: {p} not found")
    table = render(rows)
    readme = Path("README.md")
    text = readme.read_text(encoding="utf-8")
    a, b = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
    if a not in text or b not in text:
        raise SystemExit("README.md has no RESULTS markers")
    new = text[: text.index(a) + len(a)] + "\n" + table + "\n" + text[text.index(b):]
    readme.write_text(new, encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
