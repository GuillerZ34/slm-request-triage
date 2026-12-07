"""Rule layer on top of a model's prediction ("the model proposes, the rules enforce").

Two rules that are deterministic by definition and therefore should not be left to a model:
1. extended_os_support  <->  the OS version is end-of-life (table in schema.EOL).
2. reboot_constraint    ->   True when the text explicitly says reboots must be avoided.
Everything else (products, urgency, counts, ...) is left exactly as the model predicted.
"""
from src.schema import EOL, EOL_WORDS, NO_REBOOT, SUPPORTED, Triage


def repair(text: str, pred: Triage) -> Triage:
    data = pred.model_dump()
    products = set(data["products"])
    systems = pred.systems

    if any(s.version in EOL.get(s.name, set()) for s in systems):
        products.add("extended_os_support")
    elif systems and all(s.version in SUPPORTED.get(s.name, set()) for s in systems):
        if not EOL_WORDS.search(text):
            products.discard("extended_os_support")

    data["products"] = list(products)
    if NO_REBOOT.search(text):
        data["reboot_constraint"] = True
    return Triage.model_validate(data)
