"""Quick look at a generated split: random samples + label distribution.

Usage:
    python -m src.inspect_data data/train.jsonl --n 8
"""
import argparse
import json
import random
from collections import Counter

ap = argparse.ArgumentParser()
ap.add_argument("path")
ap.add_argument("--n", type=int, default=8)
args = ap.parse_args()

rows = [json.loads(l) for l in open(args.path, encoding="utf-8") if l.strip()]
print(f"{len(rows)} examples\n")

for r in random.Random(0).sample(rows, min(args.n, len(rows))):
    lab = r["label"]
    print("TEXT :", r["text"])
    print("LABEL:", json.dumps(lab, ensure_ascii=False))
    print("-" * 60)

prods = Counter(p for r in rows for p in r["label"]["products"])
print("products     :", dict(prods), "| no product:", sum(1 for r in rows if not r["label"]["products"]))
print("urgency      :", dict(Counter(r["label"]["urgency"] for r in rows)))
print("needs_human  :", dict(Counter(r["label"]["needs_human"] for r in rows)))
print("systems      :", dict(Counter(len(r["label"]["systems"]) for r in rows)), "(number of systems per example)")
print("has server_count:", sum(1 for r in rows if r["label"]["server_count"]))
