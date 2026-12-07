"""Local inference with the fine-tuned model (CPU).

The model proposes a JSON triage, the rule layer enforces the deterministic rules,
and if the model ever returns something that is not valid JSON the result falls back
to a safe default: needs_human=True (a person looks at it).
"""
import threading
import time

from src.evaluate import parse_prediction
from src.postprocess import repair
from src.schema import Triage

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
# Must be identical to the prompt used for training.
PROMPT = "Classify this customer message for a Linux patching company. Reply with one JSON object.\nMessage: {text}\nJSON: "


def finalize(text: str, raw: str, latency_s: float) -> dict:
    pred = parse_prediction(raw)
    if pred is None:
        return {"triage": Triage(needs_human=True).model_dump(), "valid": False, "raw": raw, "latency_s": round(latency_s, 3)}
    return {"triage": repair(text, pred).model_dump(), "valid": True, "raw": raw, "latency_s": round(latency_s, 3)}


class Triager:
    def __init__(self, adapter_dir: str, base_model: str = BASE_MODEL, device: str = "cpu"):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device
        self.lock = threading.Lock()
        self.tok = AutoTokenizer.from_pretrained(base_model)
        base = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.float32)
        self.model = PeftModel.from_pretrained(base, adapter_dir, torch_device="cpu").merge_and_unload().to(device).eval()

    def raw(self, text: str) -> str:
        enc = self.tok(PROMPT.format(text=text), return_tensors="pt", add_special_tokens=False).to(self.device)
        with self.lock, self.torch.no_grad():
            gen = self.model.generate(
                **enc, max_new_tokens=200, do_sample=False,
                pad_token_id=self.tok.pad_token_id, eos_token_id=self.tok.eos_token_id,
            )
        return self.tok.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)

    def predict(self, text: str) -> dict:
        t0 = time.perf_counter()
        raw = self.raw(text)
        return finalize(text, raw, time.perf_counter() - t0)
