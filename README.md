# Request triage with a fine-tuned small language model

A 0.5B-parameter model (Qwen2.5-0.5B + LoRA) that reads an incoming customer message and returns a
**structured JSON triage**: which product lines apply, which operating systems are mentioned, how many
servers, whether reboots are a constraint, how urgent it is, and whether a human must look at it.
It is compared against a 550B-parameter LLM used through an API, on a hand-reviewed test set.

**Live demo:** https://huggingface.co/spaces/guillez34/request-triage-slm (Hugging Face Space on a shared free GPU;
the first request after a quiet period can take a few seconds).

The business setting is a fictional Linux live-patching vendor ("Acme Patch") with four product lines,
so the whole project is synthetic and contains no real customer data.

```json
{"products":["live_kernel_patching","extended_os_support"],
 "systems":[{"name":"CentOS","version":"7"}],
 "server_count":200,"reboot_constraint":true,"urgency":"high","needs_human":false}
```

## Results

Test set: 100 hand-reviewed messages (not used for training or model selection). All rows apply the rule layer
described below. With n = 100, a difference of a few points between two rows is within noise
(the 95% interval of a 80% score is roughly +/- 8 points).

<!-- RESULTS:START -->
| Model | Exact match | Exact, excl. urgency | Products F1 | Systems | Server count | Reboot | Urgency | Valid JSON | Latency p50 / p95 |
|---|---|---|---|---|---|---|---|---|---|
| LLM baseline: Nemotron 3 Ultra 550B, 6-shot prompt (API, free tier) | 79% | 89% | 0.990 | 96% | 98% | 96% | 89% | 100% | 8.1 s / 28.4 s |
| Fine-tuned v1: Qwen2.5-0.5B + LoRA (T4 GPU) | 74% | 85% | 0.962 | 100% | 94% | 97% | 86% | 100% | 2.3 s / 2.8 s |
| Fine-tuned v2: urgency labels cleaned (T4 GPU) | 81% | 87% | 0.961 | 100% | 95% | 97% | 92% | 100% | 2.3 s / 2.8 s |
| Fine-tuned v2 on a laptop CPU (8 threads, merged fp32) | 81% | 87% | 0.961 | 100% | 95% | 97% | 92% | 100% | 4.9 s / 5.7 s |
<!-- RESULTS:END -->

How to read it:
- **Exact match** = every field is correct. **Excl. urgency** drops the most subjective field, and is the fairest
  comparison between the two systems (the LLM baseline's prompt does not know the urgency convention the
  fine-tuned model learned from the training labels).
- The fine-tuned 0.5B model reaches roughly the same accuracy as the 550B LLM on the objective fields,
  always returns valid JSON, and runs on a laptop CPU with no per-request cost and no data sent to a third party.
- It is **not** faster than a fast paid API. The baseline latency above comes from a large model on a free API
  tier, so it says little about what a paid small-LLM API would do. The point of the small model is cost,
  privacy and control, not winning a latency race.

## How it was built

1. **Synthetic data.** 12 hand-written seed examples + a teacher LLM (Nemotron 3 Ultra via OpenRouter) generating
   ~1,000 messages with labels. The generator prompt includes off-topic requests, unsupported systems
   (Windows, macOS), unclear requests, angry or legal escalations, and prompt-injection attempts.
2. **Validation of every generated example.** Pydantic schema; a table of end-of-life OS versions; a regex for
   "no reboot" phrasing; near-duplicate filtering (Jaccard similarity); caps on class balance. Invalid or duplicate
   examples are dropped. Generation is resumable, so rate limits only pause it.
3. **Split.** 812 / 100 / 101 (train / validation / test), fixed seed. Seeds always go to train.
4. **Test-set review.** All 101 test labels were reviewed with LLM assistance and spot-checked by hand:
   20 labels corrected and 1 example dropped (ambiguous), leaving 100. Corrections are documented below.
5. **Label normalization** (`src/normalize.py`): macOS versions are not tracked; urgency follows a written rule
   (high only with explicit urgency or an audit/escalation; low for exploration or a plain contract inquiry;
   medium otherwise). Applied to train/val, and for messages with no supported product also to the test set.
6. **Baseline** (`src/run_baseline.py`): the 550B LLM with a detailed prompt and 6 examples, temperature 0.
7. **Fine-tuning**: Qwen2.5-0.5B-Instruct, LoRA r=16 on all linear layers (8.8M trainable parameters, 1.7%),
   3 epochs, learning rate 2e-4, batch size 8, fp32, loss only on the JSON answer. About 4 minutes on a Kaggle T4.
   Notebook: `notebooks/train_lora_kaggle.ipynb`.
8. **Rule layer** (`src/postprocess.py`): two rules are deterministic by definition and are enforced in code
   instead of left to a model: `extended_os_support` iff the OS version is end-of-life, and
   `reboot_constraint = true` when the text explicitly rules out reboots. If the model ever returns invalid JSON,
   the service falls back to `needs_human = true`.

9. **Support-inbox agent** (`src/agent.py`, LangGraph): the model's triage drives a small workflow.
   Messages the model flags as `needs_human` (or whose output is not valid JSON) **pause the graph** until a
   person chooses *reply* or *discard*; `urgency = high` is escalated; everything else gets an automatic draft
   reply that asks for the information the triage found missing (OS version, server count, reboot windows).
   The model only classifies, replies are deterministic templates, and **nothing is ever sent**: the agent
   prepares drafts for a human to send.

## Limitations (please read)

- **Small, synthetic test set** (n = 100): good for comparing approaches, not for claiming production accuracy.
- **Shared bias.** The teacher that generated the labels and the baseline are the same model family, which
  favours the baseline somewhat. A second baseline from another vendor would reduce that.
- **Labels were partly LLM-assisted.** Test labels were reviewed with an LLM and spot-checked, not independently
  annotated by several people.
- **Urgency is subjective**, and the urgency rule was written after looking at model errors on the test set, so
  urgency scores partly measure agreement with that rule. That is why "exact match excluding urgency" is reported.
- **Server counts across several systems** ("300 and 200 nodes") are sometimes mis-added by the 0.5B model.
- The Docker image is built and smoke-tested in CI (GitHub Actions starts the container and sends a real request);
  I have not run it on a local machine.

## Run it

```bash
pip install -r requirements.txt            # data tools + tests
pytest                                     # 33 tests, no GPU or model weights needed

# data (needs an OpenRouter key in .env, see .env.example)
python -m src.generate_dataset --n 1000 --batch 20
python -m src.normalize data/train.jsonl data/val.jsonl --relabel-urgency
python -m src.review_test data/test.jsonl data/test_verified.jsonl

# evaluation
python -m src.run_baseline data/test_verified.jsonl results/baseline.jsonl
python -m src.evaluate data/test_verified.jsonl results/baseline.jsonl --name baseline_rules --rules

# serving the fine-tuned model on CPU
pip install -r requirements-serve.txt      # plus torch
python -m uvicorn src.api:app --port 8000
curl -X POST localhost:8000/triage -H "content-type: application/json" \
     -d '{"text":"We run CentOS 7 on 200 servers and cannot afford reboots. Need patches ASAP."}'

# agent (LangGraph): triage -> route -> human approval / escalation / draft reply
pip install -r requirements-agent.txt
python -m src.agent --api http://127.0.0.1:8000 "Do you sell Dell servers? Need a quote."

# docker
docker build -t request-triage-slm . && docker run -p 8000:8000 request-triage-slm   # demo page at http://localhost:8000/

# Hugging Face Space (Gradio + ZeroGPU; Docker / CPU Spaces now require a paid plan)
python -m src.make_space        # builds ./space, upload its contents to a new Gradio Space
```

## Repository layout

```
src/schema.py          label schema, normalization, rule checks (EOL table, reboot regex)
src/generate_dataset.py  synthetic data generation with validation and de-duplication
src/normalize.py       deterministic label cleanup
src/review_test.py     tool to review test labels by hand
src/run_baseline.py    LLM baseline on the test set
src/evaluate.py        metrics and error files
src/postprocess.py     rule layer applied on top of model predictions
src/infer.py, api.py   CPU inference and the FastAPI service
src/agent.py           LangGraph workflow: routing, human approval, draft replies
hf_space/              Gradio app for the Hugging Face Space (src/make_space.py assembles it)
src/bench_cpu.py       latency / accuracy check on CPU
notebooks/             LoRA training notebook (Kaggle)
models/adapter_v2/     the trained LoRA adapter (35 MB)
data/                  train / val / reviewed test set
results/               metrics and error analysis
```
