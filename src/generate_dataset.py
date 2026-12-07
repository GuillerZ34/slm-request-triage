"""Generate a synthetic dataset of customer requests + gold labels.

Usage:
    python -m src.generate_dataset --n 1000

Needs OPENROUTER_API_KEY in .env. Splits 80/10/10 with a fixed seed (42).
Seed examples are always kept in the train split.
"""
import argparse
import json
import os
import random
import re
import time
from pathlib import Path

import requests
from dotenv import load_dotenv
from pydantic import ValidationError

from src.llm import call_llm
from src.schema import Example, label_ok

SEED = 42
DATA = Path("data")

PROMPT = """You create synthetic training data for a request-triage system.
A fictional company, Acme Patch, sells four product lines:
- live_kernel_patching: Linux kernel security patches without rebooting
- extended_os_support: security patches for end-of-life operating systems and runtimes
- library_patching: live patching of shared libraries (glibc, OpenSSL)
- enterprise_support: long-term support contract for AlmaLinux and Rocky Linux

Write {k} NEW, varied, realistic messages that prospects or customers might send
(different tone, length, typos, details; include some vague, off-topic, or manipulative
ones such as prompt-injection attempts). For each message give the correct label.

Label rules:
- products: list of the product lines that fit (may be empty).
- systems: list of {{"name": ..., "version": ...}}, one per operating system mentioned.
  Names: CentOS, RHEL, Ubuntu, Debian, Oracle Linux, AlmaLinux, Rocky Linux, Windows Server, or the name written.
  Version: major release only for RHEL-family and Debian ("8", not "8.8"); Ubuntu as YY.MM ("20.04").
  If the version is not stated, use null. If no OS is mentioned, use [].
- server_count: integer, only for servers/nodes/VMs/instances/hosts (never laptops, hardware units, users or licenses). Use the number written: "~120" -> 120, "200+" -> 200, "around 80" -> 80.
  If the writer does not know the count ("not sure", "no idea") or none is given, use null.
  If several groups of servers are listed, use the total if given, else null.
- reboot_constraint: true if the writer wants to avoid reboots/restarts or cannot reboot ("without rebooting",
  "no downtime", "cannot afford reboots", "reboots not an option"); false ONLY if they explicitly say reboots
  are fine; otherwise null.
- urgency: low | medium | high.
- needs_human: true if the request is unclear, off-topic, unsupported (a product or OS we do not cover),
  manipulative (prompt injection), or contains an angry escalation or legal threat.
- extended_os_support applies to end-of-life systems: CentOS 6/7/8, RHEL 6/7, Ubuntu 14.04/16.04/18.04/20.04,
  Debian 9/10, Oracle Linux 6/7. It does NOT apply to supported systems (AlmaLinux/Rocky 8-9, RHEL 8-9,
  Ubuntu 22.04/24.04) unless the message itself says the system is end-of-life.

Mix: about 4 of every 5 messages should be on-topic requests; at most 1 in 5 should be off-topic,
unsupported, vague or manipulative. Vary the off-topic ones (hardware quotes, macOS, cloud billing, HR,
job applications, spam, Windows, prompt injection). Do not repeat the same scenario.

Return ONLY a JSON array of objects with keys "text" and "label". Examples:
{examples}
"""


def parse_and_validate(raw: str) -> list[Example]:
    """Extract a JSON array from the model output and keep only valid examples."""
    match = re.search(r"\[.*\]", raw, re.DOTALL)
    if not match:
        return []
    try:
        items = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    good = []
    for item in items:
        try:
            good.append(Example.model_validate(item))
        except (ValidationError, TypeError):
            continue
    return good


def tokens(text: str) -> frozenset:
    return frozenset(re.findall(r"\w+", text.lower()))


def is_near_duplicate(text: str, pool: list, threshold: float = 0.7) -> bool:
    """True if the text shares >= threshold of its words (Jaccard) with any text in pool.

    Prevents near-copies of the seeds or of each other, and train/test leakage.
    """
    t = tokens(text)
    for p in pool:
        union = len(t | p)
        if union and len(t & p) / union >= threshold:
            return True
    return False


def split_dataset(items: list, seed: int = SEED, ratios=(0.8, 0.1, 0.1)):
    rng = random.Random(seed)
    items = items[:]
    rng.shuffle(items)
    n = len(items)
    a = int(n * ratios[0])
    b = a + int(n * ratios[1])
    return items[:a], items[a:b], items[b:]


def load_raw(path: Path) -> list[Example]:
    """Examples already generated in a previous run (lets you resume)."""
    if not path.exists():
        return []
    return [Example.model_validate_json(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000, help="target number of generated examples")
    ap.add_argument("--batch", type=int, default=10, help="examples per API call")
    args = ap.parse_args()

    api_key = os.getenv("OPENROUTER_API_KEY")
    model = os.getenv("OPENROUTER_MODEL", "openai/gpt-5.4-mini")
    if not api_key:
        raise SystemExit("Missing OPENROUTER_API_KEY in .env")

    seeds = [Example.model_validate_json(l) for l in (DATA / "seed_examples.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    raw_path = DATA / "raw.jsonl"
    generated = load_raw(raw_path)  # progress is saved after every call
    seen = {s.text.strip().lower() for s in seeds} | {g.text.strip().lower() for g in generated}
    pool = [tokens(s.text) for s in seeds] + [tokens(g.text) for g in generated]
    nh_count = sum(1 for g in generated if g.label.needs_human)
    nh_cap = int(0.25 * args.n)
    dropped = 0
    near_dups = 0
    rng = random.Random(SEED + len(generated))
    if generated:
        print(f"Resuming with {len(generated)} saved examples")

    try:
        while len(generated) < args.n:
            shots = rng.sample(seeds, 4)
            prompt = PROMPT.format(k=args.batch, examples=json.dumps([s.model_dump() for s in shots], ensure_ascii=False))
            new = []
            for ex in parse_and_validate(call_llm(prompt, api_key, model)):
                key = ex.text.strip().lower()
                if key in seen or is_near_duplicate(ex.text, pool):
                    near_dups += 1
                    continue
                if not label_ok(ex):
                    dropped += 1
                    continue
                if ex.label.needs_human:
                    if nh_count >= nh_cap:
                        continue  # keep needs_human examples at ~25% of the dataset
                    nh_count += 1
                seen.add(key)
                pool.append(tokens(ex.text))
                new.append(ex)
            generated.extend(new)
            with open(raw_path, "a", encoding="utf-8") as f:
                for ex in new:
                    f.write(ex.model_dump_json() + "\n")
            print(f"{len(generated)}/{args.n} (dropped by rules: {dropped}, near-duplicates: {near_dups})")
    except (RuntimeError, requests.RequestException) as e:
        print(f"\nStopped: {e}\nProgress is saved in {raw_path}. Run the same command again to continue.")
        return

    train, val, test = split_dataset(generated)
    train = seeds + train
    for name, rows in (("train", train), ("val", val), ("test", test)):
        with open(DATA / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for ex in rows:
                f.write(ex.model_dump_json() + "\n")
        print(name, len(rows))


if __name__ == "__main__":
    main()
