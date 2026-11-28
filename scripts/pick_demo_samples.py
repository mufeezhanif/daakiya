#!/usr/bin/env python3
"""List held-out unseen-city orders that the released model gets fully right and the base model does not.

Used to choose the demo app's "Unseen city" sample from evidence instead of by hand.
  python scripts/pick_demo_samples.py results/v2/comparison_eval_ood.jsonl
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import score  # noqa: E402

rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
picks = []
for r in rows:
    ref = json.loads(r["reference"])
    tuned, base = score.score_one(r["finetuned_output"], ref), score.score_one(r["base_output"], ref)
    if tuned["all"] and not base["fields"]["city"] and ref["city"] and "\n" not in r["message"]:
        base_city = (score.parse(r["base_output"]) or {}).get("city")
        picks.append((len(r["message"]), ref["city"], base_city, r["message"]))
for n, city, base_city, msg in sorted(picks, key=lambda p: (" " not in p[1], p[0]))[:12]:
    print(f"{city!r:22} base said {base_city!r:18} {n:3} chars | {msg}")
