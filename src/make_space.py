"""Assemble a ready-to-upload Hugging Face Space (Docker) in ./space

Usage:  python -m src.make_space [--github USER/REPO]
Then upload the contents of ./space to a new Space (SDK: Docker).
"""
import argparse
import shutil
from pathlib import Path

FRONT_MATTER = """---
title: Request Triage SLM
emoji: 🛠️
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8000
pinned: false
---

# Request triage with a fine-tuned small language model

Live demo of a Qwen2.5-0.5B + LoRA model that returns a structured JSON triage for customer messages
(products, operating systems, server count, reboot constraint, urgency, needs-human flag).
It runs on the free CPU tier, so a response takes a few seconds to half a minute. The data is synthetic.

Code, evaluation against a 550B LLM baseline, limitations and the training notebook:
https://github.com/{github}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--github", default="GuillerZ34/slm-request-triage")
    args = ap.parse_args()
    out = Path("space")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir()
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree("src", out / "src", ignore=ignore)
    shutil.copytree("models/adapter_v2", out / "models" / "adapter_v2", ignore=shutil.ignore_patterns("README.md"))
    for f in ("Dockerfile", "requirements-serve.txt"):
        shutil.copy(f, out / f)
    (out / "README.md").write_text(FRONT_MATTER.format(github=args.github), encoding="utf-8")
    print("Created ./space with:")
    for p in sorted(out.rglob("*")):
        if p.is_file():
            print("  ", p.relative_to(out), f"({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
