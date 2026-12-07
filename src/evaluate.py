"""Score model predictions against the gold test set.

Predictions file (JSONL), one line per test example:
    {"text": "<message>", "raw": "<model output string>", "latency_s": 1.2, "cost_usd": 0.0001}
(latency_s and cost_usd are optional)

Usage:
    python -m src.evaluate data/test.jsonl results/baseline.jsonl --name baseline
"""
import argparse
import json
import re
import statistics
from pathlib import Path

from pydantic import ValidationError

from src.postprocess import repair
from src.schema import Example, Triage

FIELDS = ["products", "systems", "server_count", "reboot_constraint", "urgency", "needs_human"]


def parse_prediction(raw: str):
    """Return a Triage if the raw model output holds one valid JSON object, else None."""
    if not isinstance(raw, str):
        return None
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        return None
    try:
        return Triage.model_validate(json.loads(m.group(0)))
    except (json.JSONDecodeError, ValidationError, TypeError):
        return None


def field_value(label: Triage, field: str):
    if field == "systems":
        return frozenset((s.name, s.version) for s in label.systems)
    if field == "products":
        return frozenset(label.products)
    return getattr(label, field)


def percentile(values, q):
    values = sorted(values)
    if not values:
        return None
    k = min(len(values) - 1, int(round(q * (len(values) - 1))))
    return values[k]


def evaluate(gold: list[Example], preds: dict[str, dict], rules: bool = False) -> tuple[dict, list[dict]]:
    n = len(gold)
    valid = 0
    exact = 0
    exact_nu = 0
    correct = {f: 0 for f in FIELDS}
    tp = fp = fn = 0  # products, micro-averaged
    nh_tp = nh_fp = nh_fn = 0  # needs_human positive class
    latencies, costs, errors = [], [], []

    for ex in gold:
        rec = preds.get(ex.text.strip())
        pred = parse_prediction(rec["raw"]) if rec else None
        if pred is not None and rules:
            pred = repair(ex.text, pred)
        if rec and rec.get("latency_s") is not None:
            latencies.append(rec["latency_s"])
        if rec and rec.get("cost_usd") is not None:
            costs.append(rec["cost_usd"])

        gold_nh = ex.label.needs_human
        if pred is None:
            fn += len(ex.label.products)
            if gold_nh:
                nh_fn += 1
            errors.append({"text": ex.text, "gold": ex.label.model_dump(), "pred": None, "raw": rec["raw"] if rec else None})
            continue

        valid += 1
        ok_all = True
        wrong = []
        for f in FIELDS:
            same = field_value(pred, f) == field_value(ex.label, f)
            correct[f] += same
            if not same:
                ok_all = False
                wrong.append(f)
        exact += ok_all
        exact_nu += all(f == "urgency" for f in wrong)

        gp, pp = set(ex.label.products), set(pred.products)
        tp += len(gp & pp)
        fp += len(pp - gp)
        fn += len(gp - pp)
        if pred.needs_human and gold_nh:
            nh_tp += 1
        elif pred.needs_human and not gold_nh:
            nh_fp += 1
        elif not pred.needs_human and gold_nh:
            nh_fn += 1
        if not ok_all:
            errors.append({"text": ex.text, "wrong_fields": wrong, "gold": ex.label.model_dump(), "pred": pred.model_dump()})

    def ratio(a, b):
        return a / b if b else None

    prec, rec_ = ratio(tp, tp + fp), ratio(tp, tp + fn)
    f1 = ratio(2 * prec * rec_, prec + rec_) if prec and rec_ else 0.0 if (prec is not None and rec_ is not None) else None
    metrics = {
        "n": n,
        "json_valid_rate": valid / n,
        "exact_match": exact / n,
        "exact_match_excl_urgency": exact_nu / n,
        "field_accuracy": {f: correct[f] / n for f in FIELDS},
        "products_micro_precision": prec,
        "products_micro_recall": rec_,
        "products_micro_f1": f1,
        "needs_human_precision": ratio(nh_tp, nh_tp + nh_fp),
        "needs_human_recall": ratio(nh_tp, nh_tp + nh_fn),
        "latency_p50_s": percentile(latencies, 0.5),
        "latency_p95_s": percentile(latencies, 0.95),
        "mean_cost_usd": statistics.mean(costs) if costs else None,
    }
    return metrics, errors


def load_gold(path: Path) -> list[Example]:
    return [Example.model_validate_json(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_preds(path: Path) -> dict[str, dict]:
    out = {}
    for l in path.read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            out[r["text"].strip()] = r
    return out


def fmt(x):
    return "n/a" if x is None else f"{x:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gold")
    ap.add_argument("preds")
    ap.add_argument("--name", default="run")
    ap.add_argument("--rules", action="store_true", help="apply the rule layer (src/postprocess.py) before scoring")
    args = ap.parse_args()

    gold = load_gold(Path(args.gold))
    preds = load_preds(Path(args.preds))
    missing = sum(1 for ex in gold if ex.text.strip() not in preds)
    if missing:
        print(f"WARNING: {missing} of {len(gold)} test examples have no prediction (counted as invalid)\n")

    metrics, errors = evaluate(gold, preds, rules=args.rules)
    print(f"== {args.name} on {metrics['n']} test examples ==")
    print("JSON valid        :", fmt(metrics["json_valid_rate"]))
    print("Exact match (all) :", fmt(metrics["exact_match"]))
    print("Exact, no urgency :", fmt(metrics["exact_match_excl_urgency"]))
    for f, v in metrics["field_accuracy"].items():
        print(f"  {f:<18}: {fmt(v)}")
    print("Products P / R / F1:", fmt(metrics["products_micro_precision"]), "/", fmt(metrics["products_micro_recall"]), "/", fmt(metrics["products_micro_f1"]))
    print("needs_human P / R  :", fmt(metrics["needs_human_precision"]), "/", fmt(metrics["needs_human_recall"]))
    print("Latency p50 / p95  :", fmt(metrics["latency_p50_s"]), "/", fmt(metrics["latency_p95_s"]), "s")
    print("Mean cost / request:", fmt(metrics["mean_cost_usd"]), "USD")

    out = Path("results")
    out.mkdir(exist_ok=True)
    (out / f"{args.name}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with open(out / f"{args.name}_errors.jsonl", "w", encoding="utf-8") as f:
        for e in errors:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"\nSaved results/{args.name}_metrics.json and results/{args.name}_errors.jsonl ({len(errors)} examples to review)")


if __name__ == "__main__":
    main()
