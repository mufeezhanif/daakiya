#!/usr/bin/env python3
"""Field-level scoring for Daakiya outputs. Used unchanged in Colab and for local GGUF runs.

A prediction counts only if it parses as one JSON object. Comparisons:
  phone, payment          exact string
  cod_amount              exact integer
  customer_name, city     case- and whitespace-insensitive
  area, address, landmark letters and digits only, case-insensitive ("Block 13-D" == "block 13D")
  items                   same multiset of (name key, qty)
  missing                 same set
critical = every field a courier needs to book: all except area and landmark.
"""

import json
import re
import sys

KEYS = ["customer_name", "phone", "city", "area", "address", "landmark", "items",
        "cod_amount", "payment", "missing"]
CRITICAL = ["customer_name", "phone", "city", "address", "items", "cod_amount", "payment", "missing"]


def parse(text):
    if not isinstance(text, str):
        return None
    t = text.strip()
    t = re.sub(r"^<think>.*?</think>", "", t, flags=re.S).strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t).strip()
    try:
        obj = json.loads(t)
    except ValueError:
        start, end = t.find("{"), t.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            obj = json.loads(t[start:end + 1])
        except ValueError:
            return None
    return obj if isinstance(obj, dict) else None


def loose(v):
    return None if v is None else " ".join(str(v).lower().split())


def key(v):
    return None if v is None else re.sub(r"[^0-9a-z]", "", str(v).lower())


def items_key(v):
    if not isinstance(v, list):
        return None
    out = []
    for it in v:
        if not isinstance(it, dict):
            return None
        q = it.get("qty")
        out.append((key(it.get("name")), q if isinstance(q, int) and not isinstance(q, bool) else None))
    return sorted(out, key=str)


def amount(v):
    if isinstance(v, bool):
        return "bad"
    if isinstance(v, (int, float)) and float(v).is_integer():
        return int(v)
    return None if v is None else "bad"


def field_ok(name, pred, ref):
    p, r = pred.get(name), ref.get(name)
    if name in ("phone", "payment"):
        return p == r
    if name == "cod_amount":
        return amount(p) == amount(r)
    if name in ("customer_name", "city"):
        return loose(p) == loose(r)
    if name in ("area", "address", "landmark"):
        return key(p) == key(r)
    if name == "items":
        return items_key(p) == items_key(r)
    if name == "missing":
        return isinstance(p, list) and set(map(str, p)) == set(r)
    raise KeyError(name)


def score_one(output, reference):
    ref = json.loads(reference) if isinstance(reference, str) else reference
    pred = parse(output)
    if pred is None:
        fields = {k: False for k in KEYS}
        return {"valid_json": False, "fields": fields, "critical": False, "all": False}
    fields = {k: field_ok(k, pred, ref) for k in KEYS}
    return {"valid_json": True, "fields": fields,
            "critical": all(fields[k] for k in CRITICAL), "all": all(fields.values())}


def aggregate(scores):
    n = len(scores) or 1
    pct = lambda c: round(100.0 * c / n, 1)
    return {
        "n": len(scores),
        "valid_json": pct(sum(s["valid_json"] for s in scores)),
        "critical_exact": pct(sum(s["critical"] for s in scores)),
        "all_fields_exact": pct(sum(s["all"] for s in scores)),
        "field_accuracy": {k: pct(sum(s["fields"][k] for s in scores)) for k in KEYS},
        "mean_field_accuracy": round(sum(pct(sum(s["fields"][k] for s in scores)) for k in KEYS) / len(KEYS), 1),
    }


def main():
    """Usage: python score.py predictions.jsonl [output_field]  (rows need 'reference' and the output field)"""
    path, field = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "output")
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    print(json.dumps(aggregate([score_one(r[field], r["reference"]) for r in rows]), indent=2))


if __name__ == "__main__":
    main()
