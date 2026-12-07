import json
from pathlib import Path

from src.generate_dataset import parse_and_validate, split_dataset
from src.schema import Example, Triage, eol_consistent, label_ok, reboot_consistent


def test_seed_examples_are_valid():
    lines = Path("data/seed_examples.jsonl").read_text(encoding="utf-8").splitlines()
    examples = [Example.model_validate_json(l) for l in lines if l.strip()]
    assert len(examples) >= 10


def test_parse_keeps_only_valid_items():
    good = {"text": "We run CentOS 7 on 50 servers, need patches.", "label": {"products": ["extended_os_support"], "urgency": "high"}}
    bad_product = {"text": "Something unrelated here ok", "label": {"products": ["made_up"]}}
    raw = "Sure!\n" + json.dumps([good, bad_product])
    result = parse_and_validate(raw)
    assert len(result) == 1


def test_parse_handles_garbage():
    assert parse_and_validate("no json here") == []
    assert parse_and_validate("[not valid json") == []


def test_split_is_deterministic_and_complete():
    items = list(range(100))
    a = split_dataset(items)
    b = split_dataset(items)
    assert a == b
    assert sum(len(x) for x in a) == 100


def _ex(text, systems, products):
    return Example(text=text, label={"products": products, "systems": systems})


def test_products_are_sorted_and_unique():
    t = Triage(products=["extended_os_support", "live_kernel_patching", "extended_os_support"])
    assert t.products == ["live_kernel_patching", "extended_os_support"]


def test_systems_are_normalized():
    t = Triage(systems=[{"name": "red hat", "version": "9.2"}, {"name": "ubuntu", "version": "20.04.6"}, {"name": "alma linux", "version": "8.8"}])
    got = {(s.name, s.version) for s in t.systems}
    assert got == {("RHEL", "9"), ("Ubuntu", "20.04"), ("AlmaLinux", "8")}


def test_eol_rule():
    centos = [{"name": "CentOS", "version": "7"}]
    ubuntu22 = [{"name": "Ubuntu", "version": "22.04"}]
    assert eol_consistent(_ex("We run CentOS 7 on 50 servers", centos, ["extended_os_support"]))
    assert not eol_consistent(_ex("We run CentOS 7 on 50 servers", centos, ["live_kernel_patching"]))
    assert not eol_consistent(_ex("We run Ubuntu 22.04 on 50 servers", ubuntu22, ["extended_os_support"]))
    assert eol_consistent(_ex("Ubuntu 22.04 is out of support for us", ubuntu22, ["extended_os_support"]))
    assert eol_consistent(_ex("Some mystery distro in use here", [], []))
    mixed = [{"name": "Ubuntu", "version": "18.04"}, {"name": "Ubuntu", "version": "22.04"}]
    assert not eol_consistent(_ex("Mix of Ubuntu 18.04 and 22.04 servers", mixed, ["live_kernel_patching"]))


def test_reboot_rule():
    ok = Example(text="Looking for live library patching without restarts.", label={"reboot_constraint": True})
    bad = Example(text="Looking for live library patching without restarts.", label={"reboot_constraint": False})
    neutral = Example(text="We need kernel patches for our fleet soon.", label={"reboot_constraint": None})
    assert reboot_consistent(ok) and not reboot_consistent(bad) and reboot_consistent(neutral)


def test_seeds_follow_eol_rule():
    lines = Path("data/seed_examples.jsonl").read_text(encoding="utf-8").splitlines()
    for l in lines:
        if l.strip():
            assert label_ok(Example.model_validate_json(l))


def test_load_raw_missing_file(tmp_path):
    from src.generate_dataset import load_raw
    assert load_raw(tmp_path / "nope.jsonl") == []


def test_near_duplicates():
    from src.generate_dataset import is_near_duplicate, tokens
    pool = [tokens("We run CentOS 7 on 80 servers and cannot afford reboots, need patches.")]
    assert is_near_duplicate("We run CentOS 7 on 120 servers and cannot afford reboots, need patches.", pool)
    assert not is_near_duplicate("Looking for a long-term support contract for AlmaLinux 8 across 40 servers.", pool)


# ---------------- evaluation ----------------
def _gold():
    return [
        Example(text="We run CentOS 7 on 50 servers and cannot afford reboots.", label={
            "products": ["live_kernel_patching", "extended_os_support"], "systems": [{"name": "CentOS", "version": "7"}],
            "server_count": 50, "reboot_constraint": True, "urgency": "high", "needs_human": False}),
        Example(text="Do you sell Dell hardware? Need a quote please.", label={
            "products": [], "systems": [], "urgency": "low", "needs_human": True}),
    ]


def test_evaluate_perfect_and_invalid():
    import json as _json
    from src.evaluate import evaluate
    gold = _gold()
    perfect = {ex.text: {"raw": "Sure: " + ex.label.model_dump_json(), "latency_s": 1.0} for ex in gold}
    m, errs = evaluate(gold, perfect)
    assert m["json_valid_rate"] == 1 and m["exact_match"] == 1 and m["products_micro_f1"] == 1
    assert m["needs_human_recall"] == 1 and not errs

    bad = dict(perfect)
    bad[gold[1].text] = {"raw": "I cannot answer that"}
    m, errs = evaluate(gold, bad)
    assert m["json_valid_rate"] == 0.5 and m["exact_match"] == 0.5
    assert m["needs_human_recall"] == 0  # invalid output counts as a missed needs_human
    assert len(errs) == 1


def test_evaluate_wrong_fields_and_order_insensitive():
    from src.evaluate import evaluate
    gold = _gold()
    swapped = '{"products": ["extended_os_support", "live_kernel_patching"], "systems": [{"name": "centos", "version": "7.9"}], "server_count": 50, "reboot_constraint": true, "urgency": "medium", "needs_human": false}'
    preds = {gold[0].text: {"raw": swapped}, gold[1].text: {"raw": gold[1].label.model_dump_json()}}
    m, errs = evaluate(gold, preds)
    assert m["field_accuracy"]["products"] == 1.0     # order does not matter
    assert m["field_accuracy"]["systems"] == 1.0      # normalized (centos 7.9 -> CentOS 7)
    assert m["field_accuracy"]["urgency"] == 0.5
    assert errs[0]["wrong_fields"] == ["urgency"]


def test_baseline_prompt_has_message_and_examples():
    from src.run_baseline import build_prompt
    seeds = [Example.model_validate_json(l) for l in Path("data/seed_examples.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()][:2]
    p = build_prompt("Hello, need patches for CentOS 7.", seeds)
    assert "Hello, need patches for CentOS 7." in p and p.count("JSON:") == 3


# ---------------- normalization ----------------
def test_macos_version_is_dropped():
    from src.schema import System
    assert System(name="macOS", version="Ventura").version is None
    assert System(name="macos", version="13").version is None


def test_no_product_urgency_rule():
    from src.normalize import no_product_urgency
    assert no_product_urgency("Urgent. Need a quote for servers.") == "high"
    assert no_product_urgency("Please ship them by Friday.") == "medium"
    assert no_product_urgency("Our AWS bill exploded last month.") == "low"


def test_normalize_only_touches_no_product_examples():
    from src.normalize import normalize
    a = Example(text="Do you sell Dell servers? Urgent.", label={"products": [], "urgency": "low", "needs_human": True})
    assert normalize(a).label.urgency == "high"
    b = Example(text="RHEL 8, 50 servers, no reboots. Next week audit.", label={
        "products": ["live_kernel_patching"], "systems": [{"name": "RHEL", "version": "8"}],
        "server_count": 50, "reboot_constraint": True, "urgency": "high", "needs_human": False})
    assert normalize(b).label.urgency == "high"


# ---------------- rule layer ----------------
def test_postprocess_adds_and_removes_extended_support():
    from src.postprocess import repair
    from src.schema import Triage
    eol = Triage.model_validate({"products": ["library_patching"], "systems": [{"name": "Ubuntu", "version": "20.04"}]})
    assert "extended_os_support" in repair("Ubuntu 20.04 fleet", eol).products
    ok = Triage.model_validate({"products": ["extended_os_support", "library_patching"], "systems": [{"name": "RHEL", "version": "9"}]})
    assert "extended_os_support" not in repair("RHEL 9 servers", ok).products
    # text says the system is end of life -> leave the model's choice alone
    assert "extended_os_support" in repair("RHEL 9 is end of life for us", ok).products


def test_postprocess_reboot_and_noop():
    from src.postprocess import repair
    from src.schema import Triage
    t = Triage.model_validate({"products": ["live_kernel_patching"], "reboot_constraint": None})
    assert repair("we cannot reboot these hosts", t).reboot_constraint is True
    assert repair("we need patches", t).reboot_constraint is None
    assert repair("we need patches", t).urgency == t.urgency


def test_supported_urgency_rule():
    from src.normalize import supported_urgency as u
    assert u("Urgent: RHEL 8, audit next week.", ["live_kernel_patching"]) == "high"
    assert u("Not urgent, just exploring options.", ["library_patching"]) == "low"
    assert u("Not an emergency, planning for next quarter.", ["enterprise_support"]) == "low"
    assert u("We need kernel patches without downtime.", ["live_kernel_patching"]) == "medium"
    assert u("Send pricing for a support contract.", ["enterprise_support"]) == "low"


def test_exact_match_excluding_urgency():
    from src.evaluate import evaluate
    g = _gold()
    wrong_urgency = '{"products":["extended_os_support","live_kernel_patching"],"systems":[{"name":"CentOS","version":"7"}],"server_count":50,"reboot_constraint":true,"urgency":"low","needs_human":false}'
    preds = {g[0].text: {"raw": wrong_urgency}, g[1].text: {"raw": g[1].label.model_dump_json()}}
    m, _ = evaluate(g, preds)
    assert m["exact_match"] == 0.5 and m["exact_match_excl_urgency"] == 1.0


def test_make_report_table():
    from src.make_report import render
    m = {"exact_match": 0.81, "exact_match_excl_urgency": 0.87, "products_micro_f1": 0.961,
         "field_accuracy": {"systems": 1.0, "server_count": 0.95, "reboot_constraint": 0.97, "urgency": 0.92},
         "json_valid_rate": 1.0, "latency_p50_s": 4.865, "latency_p95_s": 5.709}
    t = render([("model A", m)])
    assert "| model A | 81% | 87% | 0.961 | 100% | 95% | 97% | 92% | 100% | 4.9 s / 5.7 s |" in t
