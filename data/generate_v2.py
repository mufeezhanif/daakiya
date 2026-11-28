#!/usr/bin/env python3
"""Daakiya v2 training data: the v1 training set plus orders aimed at v1's measured failures.

What v1 got wrong on the unseen-city test (results/comparison_eval_ood.jsonl):
  - City was wrong in 30 of 52 failed orders. v1 saw only 9 cities in training, so it snapped
    unseen cities to a known one (Mardan -> Multan, Rahim Yar Khan -> Multan).
  - Multi-word cities were read as people ("Rahim Yar Khan" as customer_name).
  - COD totals with delivery charges or advances were sometimes added up wrong.

v2 adds orders from 70+ other Pakistani cities and towns (including multi-word ones such as
Dera Ghazi Khan and Toba Tek Singh), so the model learns to copy the written city instead of
choosing from a list, plus more delivery-charge and advance arithmetic.

Honesty rules, all asserted below:
  - valid, eval, eval_ood and eval_handwritten stay byte-identical to v1 (this script never writes them)
  - the 7 held-out cities, their areas, aliases, items, landmarks and OOD-only phrase pools never
    appear in v2 training data
  - no v2 training prompt equals any validation or test prompt
"""

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate as G  # noqa: E402

DATA = G.ROOT / "data"

# Cities and towns that are NOT in the held-out list. Aliases are spellings people actually type.
NEW_CITIES = {
    # Punjab
    "Gujrat": ["Gujrat", "gujrat"], "Jhelum": ["Jhelum", "jhelum"], "Sheikhupura": ["Sheikhupura", "sheikhupura"],
    "Kasur": ["Kasur", "kasur", "Qasur"], "Okara": ["Okara", "okara"], "Sahiwal": ["Sahiwal", "sahiwal"],
    "Vehari": ["Vehari", "vehari"], "Khanewal": ["Khanewal", "khanewal"], "Pakpattan": ["Pakpattan", "pakpattan"],
    "Bahawalnagar": ["Bahawalnagar", "bahawalnagar"], "Chishtian": ["Chishtian", "chishtian"],
    "Burewala": ["Burewala", "burewala"], "Lodhran": ["Lodhran", "lodhran"], "Layyah": ["Layyah", "layyah", "Leiah"],
    "Bhakkar": ["Bhakkar", "bhakkar"], "Mianwali": ["Mianwali", "mianwali"], "Khushab": ["Khushab", "khushab"],
    "Attock": ["Attock", "attock"], "Chakwal": ["Chakwal", "chakwal"], "Wazirabad": ["Wazirabad", "wazirabad"],
    "Hafizabad": ["Hafizabad", "hafizabad"], "Chiniot": ["Chiniot", "chiniot"], "Jhang": ["Jhang", "jhang"],
    "Kamalia": ["Kamalia", "kamalia"], "Toba Tek Singh": ["Toba Tek Singh", "toba tek singh", "TT Singh"],
    "Mandi Bahauddin": ["Mandi Bahauddin", "mandi bahauddin", "Mandi Bahaudin"],
    "Muzaffargarh": ["Muzaffargarh", "muzaffargarh"],
    "Dera Ghazi Khan": ["Dera Ghazi Khan", "dera ghazi khan", "DG Khan", "D.G Khan"],
    "Rajanpur": ["Rajanpur", "rajanpur"], "Kot Addu": ["Kot Addu", "kot addu"],
    "Pind Dadan Khan": ["Pind Dadan Khan", "pind dadan khan"], "Taxila": ["Taxila", "taxila"],
    "Murree": ["Murree", "murree", "Mari"], "Gojra": ["Gojra", "gojra"], "Arifwala": ["Arifwala", "arifwala"],
    "Narowal": ["Narowal", "narowal"], "Kharian": ["Kharian", "kharian"], "Lala Musa": ["Lala Musa", "lalamusa"],
    "Jaranwala": ["Jaranwala", "jaranwala"], "Pattoki": ["Pattoki", "pattoki"],
    "Renala Khurd": ["Renala Khurd", "renala khurd"], "Hasilpur": ["Hasilpur", "hasilpur"],
    "Ahmedpur East": ["Ahmedpur East", "ahmedpur east"], "Khanpur": ["Khanpur", "khanpur"],
    "Sadiqabad": ["Sadiqabad", "sadiqabad"], "Daska": ["Daska", "daska"], "Shakargarh": ["Shakargarh", "shakargarh"],
    # Khyber Pakhtunkhwa
    "Nowshera": ["Nowshera", "nowshera"], "Charsadda": ["Charsadda", "charsadda"], "Swabi": ["Swabi", "swabi"],
    "Kohat": ["Kohat", "kohat"], "Bannu": ["Bannu", "bannu"], "Mingora": ["Mingora", "mingora"],
    "Mansehra": ["Mansehra", "mansehra"], "Haripur": ["Haripur", "haripur"], "Chitral": ["Chitral", "chitral"],
    "Dera Ismail Khan": ["Dera Ismail Khan", "dera ismail khan", "DI Khan", "D.I Khan"],
    "Batkhela": ["Batkhela", "batkhela"], "Timergara": ["Timergara", "timergara"], "Karak": ["Karak", "karak"],
    "Lakki Marwat": ["Lakki Marwat", "lakki marwat"],
    # Sindh
    "Sukkur": ["Sukkur", "sukkur"], "Larkana": ["Larkana", "larkana"], "Nawabshah": ["Nawabshah", "nawabshah"],
    "Mirpur Khas": ["Mirpur Khas", "mirpur khas", "Mirpurkhas"], "Khairpur": ["Khairpur", "khairpur"],
    "Jacobabad": ["Jacobabad", "jacobabad"], "Shikarpur": ["Shikarpur", "shikarpur"], "Dadu": ["Dadu", "dadu"],
    "Thatta": ["Thatta", "thatta"], "Badin": ["Badin", "badin"], "Tando Allahyar": ["Tando Allahyar", "tando allahyar"],
    "Tando Adam": ["Tando Adam", "tando adam"], "Umerkot": ["Umerkot", "umerkot"], "Ghotki": ["Ghotki", "ghotki"],
    # Balochistan, Gilgit-Baltistan, Azad Kashmir
    "Turbat": ["Turbat", "turbat"], "Gwadar": ["Gwadar", "gwadar"], "Khuzdar": ["Khuzdar", "khuzdar"],
    "Zhob": ["Zhob", "zhob"], "Chaman": ["Chaman", "chaman"], "Sibi": ["Sibi", "sibi"], "Loralai": ["Loralai", "loralai"],
    "Gilgit": ["Gilgit", "gilgit"], "Skardu": ["Skardu", "skardu"], "Muzaffarabad": ["Muzaffarabad", "muzaffarabad"],
    "Mirpur": ["Mirpur", "mirpur", "Mirpur AJK"], "Kotli": ["Kotli", "kotli"], "Rawalakot": ["Rawalakot", "rawalakot"],
}

# Locality names found in many towns. None of them is a held-out area or a v1 area that implies a city.
GENERIC_AREAS = ["Main Bazar", "Civil Lines", "Gulshan Colony", "Officers Colony", "Railway Colony", "Muslim Town",
                 "Jinnah Colony", "Iqbal Colony", "Madina Colony", "Farooq Colony", "Garden Town", "Ghalla Mandi",
                 "Islampura", "New Town", "Gulistan Colony", "Faisal Colony", "Rehman Town", "Green Town",
                 "Fatima Jinnah Colony", "Station Road", "College Road", "Hospital Road", "GT Road", "Kutchery Road",
                 "Circular Road", "Al-Noor Town"]

# Extra train-only phrasings. None of them equals an OOD-only pool entry.
EXTRA_POOLS = {
    "qty": ["{q}x {i}", "{i} * {q}", "{i} (qty: {q})"],
    "qty1": ["one {i}", "{i} (1 pc)"],
    "city_sep": ["deliver in {c}", "shehar ka naam {c}", "{c} ke address pe"],
    "form_city": ["City name:"],
    "name": ["{n} naam hai mera", "ji main {n}"],
}

AUG_MONEY_WEIGHTS = [0.45, 0.2, 0.12, 0.15, 0.08]


def city_areas(city):
    rng = random.Random(f"daakiya-v2-areas-{city}")
    return [(a, [a, a.lower()], False, None, []) for a in rng.sample(GENERIC_AREAS, 3)]


def held_out_terms():
    """Everything that must never reach training: held-out cities, aliases, areas and area spellings."""
    terms = set()
    for city in G.OOD_CITIES:
        aliases, areas = G.CITIES[city]
        terms.update(a.lower() for a in aliases if len(a) > 3)
        for area in areas:
            if area[2]:  # areas unique to a held-out city
                terms.update(v.lower() for v in area[1])
    return terms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261128 + 2)
    ap.add_argument("--new-city", type=int, default=560, help="extra orders from cities not seen in v1")
    ap.add_argument("--old-city", type=int, default=220, help="extra orders from the v1 cities")
    a = ap.parse_args()

    assert not set(NEW_CITIES) & set(G.CITIES), "a v2 city already exists in v1"
    assert not set(GENERIC_AREAS) & {area[0] for _, (_, areas) in G.CITIES.items() for area in areas}
    for k, extra in EXTRA_POOLS.items():
        assert not set(extra) & set(G.OOD_POOLS.get(k, [])), k

    frozen = {s: (DATA / f"{s}.jsonl").read_bytes() for s in ["train", "valid", "eval", "eval_ood", "eval_handwritten"]}
    rows = lambda s: [json.loads(l) for l in frozen[s].decode("utf-8").splitlines() if l.strip()]
    v1_train = rows("train")
    test_prompts = {r["messages"][1]["content"] for s in ["valid", "eval", "eval_ood", "eval_handwritten"] for r in rows(s)}
    seen = test_prompts | {r["messages"][1]["content"] for r in v1_train}

    # patch the v1 generator for augmentation only (v1 files are untouched)
    for city, aliases in NEW_CITIES.items():
        G.CITIES[city] = (aliases, city_areas(city))
    G.TRAIN_POOLS = {k: v + EXTRA_POOLS.get(k, []) for k, v in G.TRAIN_POOLS.items()}
    G.MONEY_WEIGHTS = AUG_MONEY_WEIGHTS
    v1_cities = list(G.TRAIN_CITIES)

    rng = random.Random(a.seed)
    banned = held_out_terms()
    new_rows, cities_used, skipped = [], {}, 0
    for pool, n in [(list(NEW_CITIES), a.new_city), (v1_cities, a.old_city)]:
        G.TRAIN_CITIES = pool
        made = 0
        while made < n:
            text, label = G.make_example(rng, ood=False)
            if text in seen:
                continue
            low = text.lower()
            if any(re.search(r"(?<![a-z])" + re.escape(t) + r"(?![a-z])", low) for t in banned):
                skipped += 1  # e.g. "Model Town A block" reads like a held-out area name; drop it
                continue
            G.check(text, label)
            seen.add(text)
            new_rows.append(G.to_row(text, label))
            cities_used[label["city"]] = cities_used.get(label["city"], 0) + 1
            made += 1
    G.TRAIN_CITIES = v1_cities

    out = DATA / "train_v2.jsonl"
    all_rows = v1_train + new_rows
    with out.open("w", encoding="utf-8", newline="\n") as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_rows))
    assert not {r["messages"][1]["content"] for r in all_rows} & test_prompts
    for s, blob in frozen.items():
        assert (DATA / f"{s}.jsonl").read_bytes() == blob, f"{s} changed"

    manifest = {
        "generator": "data/generate_v2.py", "seed": a.seed, "based_on": "data/train.jsonl (v1, unchanged)",
        "rows": {"v1_train": len(v1_train), "new_city_orders": a.new_city, "v1_city_orders": a.old_city,
                 "train_v2": len(all_rows)},
        "new_cities": sorted(NEW_CITIES), "held_out_cities_excluded": G.OOD_CITIES,
        "aug_money_weights": dict(zip(["total", "delivery", "advance", "prepaid", "none"], AUG_MONEY_WEIGHTS)),
        "extra_train_phrasings": EXTRA_POOLS,
        "sha256": {"train_v2": hashlib.sha256(out.read_bytes()).hexdigest(),
                   **{s: hashlib.sha256(b).hexdigest() for s, b in frozen.items()}},
    }
    (DATA / "manifest_v2.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                          encoding="utf-8", newline="\n")
    top = sorted(cities_used.items(), key=lambda kv: -kv[1])
    print(f"train_v2: {len(all_rows)} rows ({len(new_rows)} new), {len(cities_used)} distinct city labels, "
          f"{skipped} candidates dropped by the held-out name filter")
    print("most common city labels in new rows:", top[:8])


if __name__ == "__main__":
    main()
