"""Assemble a ready-to-upload Hugging Face Space (Gradio + ZeroGPU) in ./space

Hugging Face's free tier only allows Gradio Spaces on ZeroGPU (Docker / CPU Basic need PRO).

Usage:  python -m src.make_space [--github USER/REPO]
Then upload the CONTENTS of ./space to a new Space (SDK: Gradio, hardware: ZeroGPU).
"""
import argparse
import shutil
from pathlib import Path

FRONT_MATTER = """---
title: Request Triage SLM
emoji: 🛠️
colorFrom: blue
colorTo: green
sdk: gradio
app_file: app.py
pinned: false
---

# Request triage with a fine-tuned small language model

Live demo of a Qwen2.5-0.5B + LoRA model that returns a structured JSON triage for customer messages
(products, operating systems, server count, reboot constraint, urgency, needs-human flag).
The data is synthetic.

Code, evaluation against a 550B LLM baseline, limitations and the training notebook:
https://github.com/{github}
"""

SRC_FILES = ["__init__.py", "schema.py", "postprocess.py", "evaluate.py", "infer.py"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--github", default="GuillerZ34/slm-request-triage")
    args = ap.parse_args()
    out = Path("space")
    if out.exists():
        shutil.rmtree(out)
    (out / "src").mkdir(parents=True)
    for f in SRC_FILES:
        shutil.copy(Path("src") / f, out / "src" / f)
    shutil.copytree("models/adapter_v2", out / "models" / "adapter_v2", ignore=shutil.ignore_patterns("README.md"))
    shutil.copy("hf_space/app.py", out / "app.py")
    shutil.copy("hf_space/requirements.txt", out / "requirements.txt")
    (out / "README.md").write_text(FRONT_MATTER.format(github=args.github), encoding="utf-8")
    print("Created ./space with:")
    for p in sorted(out.rglob("*")):
        if p.is_file():
            print("  ", p.relative_to(out).as_posix(), f"({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
