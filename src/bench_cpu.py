"""Run the fine-tuned model on CPU over the test set: latency + predictions.

Usage:
    python -m src.bench_cpu models/adapter_v2 data/test_verified.jsonl results/finetuned_cpu.jsonl
Then:
    python -m src.evaluate data/test_verified.jsonl results/finetuned_cpu.jsonl --name finetuned_cpu --rules
"""
import json
import sys
import time
from pathlib import Path

from src.infer import Triager
from src.schema import Example


def main():
    if len(sys.argv) != 4:
        raise SystemExit("Usage: python -m src.bench_cpu <adapter_dir> <test.jsonl> <output.jsonl>")
    adapter, test_path, out_path = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    gold = [Example.model_validate_json(l) for l in test_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    import torch
    print(f"CPU threads: {torch.get_num_threads()} | loading model...")
    triager = Triager(adapter)
    triager.raw("warm-up")  # first call is slower (allocations); not counted
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for i, ex in enumerate(gold, 1):
            t0 = time.perf_counter()
            raw = triager.raw(ex.text)
            dt = time.perf_counter() - t0
            f.write(json.dumps({"text": ex.text, "raw": raw, "latency_s": round(dt, 3), "model": "qwen2.5-0.5b-lora-v2 (cpu, merged, fp32)"}, ensure_ascii=False) + "\n")
            if i % 10 == 0:
                print(f"{i}/{len(gold)}")
    print("Saved", out_path)


if __name__ == "__main__":
    main()
