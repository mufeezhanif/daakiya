#!/usr/bin/env python3
"""Deterministic clean-up the demo app applies after the model, the same way for both models.

Only one rule: a Pakistani mobile number written with a country code (+92, 92, 0092, with or without
dashes, dots or spaces) is rewritten to the courier format 03XXXXXXXXX. Anything else is left as the
model wrote it. The README reports scores without this step (the model alone) and with it (the app).

  python eval/postprocess.py results/comparison_eval_ood.jsonl
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score  # noqa: E402


def normalize_phone(value):
    if not isinstance(value, str):
        return value
    digits = re.sub(r"\D", "", value)
    for prefix in ("0092", "92"):
        if digits.startswith(prefix) and len(digits) == len(prefix) + 10 and digits[len(prefix)] == "3":
            digits = "0" + digits[len(prefix):]
    return digits if re.fullmatch(r"03\d{9}", digits) else value


def apply(parsed):
    """Return (cleaned copy, list of fields the code changed)."""
    if not isinstance(parsed, dict):
        return parsed, []
    out, changed = dict(parsed), []
    phone = normalize_phone(parsed.get("phone"))
    if phone != parsed.get("phone"):
        out["phone"], changed = phone, ["phone"]
    return out, changed


def apply_text(text):
    parsed = score.parse(text)
    return text if parsed is None else json.dumps(apply(parsed)[0], ensure_ascii=False)


def main():
    for path in sys.argv[1:]:
        rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
        for field in [k for k in ("base_output", "finetuned_output") if k in rows[0]]:
            raw = score.aggregate([score.score_one(r[field], r["reference"]) for r in rows])
            app = score.aggregate([score.score_one(apply_text(r[field]), r["reference"]) for r in rows])
            print(f"{Path(path).stem} {field}: booking-ready {raw['critical_exact']}% -> {app['critical_exact']}% "
                  f"with the app's phone rule")


if __name__ == "__main__":
    main()
