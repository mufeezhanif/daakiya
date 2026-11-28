#!/usr/bin/env python3
"""Compare v1 and v2 on the same held-out sets, apply the pre-registered rule, and rewrite the README results.

  python scripts/compare_versions.py                  download v2 evidence, print the comparison and the decision
  python scripts/compare_versions.py --write          also rewrite README.md between the RESULTS markers
  python scripts/compare_versions.py --cpu FILE.json  add a CPU benchmark (cpu_benchmark.json from the demo notebook)

Rule (README, committed before v2 finished): v2 replaces v1 only if unseen-city booking-ready improves by at least
5 points and neither the in-distribution nor the hand-written set loses more than one order.
"""

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import postprocess  # noqa: E402
import score  # noqa: E402

SETS = {"eval": "In-distribution (100)", "eval_ood": "Unseen cities and phrasing (80)",
        "eval_handwritten": "Hand-written messages (28)"}
REPOS = {"v1": "someone786/daakiya-qwen3-1.7b-lora", "v2": "someone786/daakiya-qwen3-1.7b-v2-lora"}
PLATFORM = {"v1": "Colab", "v2": "Kaggle"}
DIRS = {"v1": ROOT / "results", "v2": ROOT / "results" / "v2"}


def fetch(version, name):
    path = DIRS[version] / name
    if version == "v1" and path.exists():
        return path
    url = f"https://huggingface.co/{REPOS[version]}/resolve/main/evidence/{name}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(urllib.request.urlopen(url, timeout=120).read())
    return path


def load(version):
    run = json.loads(fetch(version, "run.json").read_text(encoding="utf-8"))
    rows = {s: [json.loads(l) for l in fetch(version, f"comparison_{s}.jsonl").read_text(encoding="utf-8").splitlines()
                if l.strip()] for s in SETS}
    return run, rows


def booking_ready(rows, field, with_rule=False):
    out = [postprocess.apply_text(r[field]) if with_rule else r[field] for r in rows]
    return score.aggregate([score.score_one(o, r["reference"]) for o, r in zip(out, rows)])


def overlap_rows(rows):
    """Hand-written messages that mention a town v2 added to training (Larkana; Sahiwal as a district)."""
    sys.path.insert(0, str(ROOT / "data"))
    import generate_v2
    names = [c.lower() for c in generate_v2.NEW_CITIES]
    return [i for i, r in enumerate(rows)
            if any(re.search(r"(?<![a-z])" + re.escape(n) + r"(?![a-z])", r["message"].lower()) for n in names)]


def decide(m1, m2, n):
    count = lambda pct, s: round(pct * n[s] / 100)
    gain_ood = m2["eval_ood"]["critical_exact"] - m1["eval_ood"]["critical_exact"]
    lost = {s: count(m1[s]["critical_exact"], s) - count(m2[s]["critical_exact"], s) for s in ["eval", "eval_handwritten"]}
    ship = gain_ood >= 5 and all(v <= 1 for v in lost.values())
    return {"ship_v2": ship, "unseen_city_gain_points": round(gain_ood, 1), "orders_lost": lost}


def results_block(winner, runs, metrics, app, cpu, decision):
    b = metrics["base"]
    lines = ["Same system prompt, same held-out orders, greedy decoding. Base is the 4-bit Qwen3-1.7B with the adapter "
             "disabled. v1 and v2 are the same base with each adapter, before GGUF export. "
             f"**{winner} is the released model** (rule above).", "",
             "| Test set | Booking-ready: base → v1 → v2 | Mean field accuracy: base → v1 → v2 | Valid JSON (v2) |",
             "| --- | --- | --- | --- |"]
    for s, label in SETS.items():
        v1, v2 = metrics["v1"][s], metrics["v2"][s]
        bold = lambda v, who: f"**{v}%**" if who == winner else f"{v}%"
        lines.append(f"| {label} | {b[s]['critical_exact']}% → {bold(v1['critical_exact'], 'v1')} → "
                     f"{bold(v2['critical_exact'], 'v2')} | {b[s]['mean_field_accuracy']}% → "
                     f"{bold(v1['mean_field_accuracy'], 'v1')} → {bold(v2['mean_field_accuracy'], 'v2')} | "
                     f"{v2['valid_json']}% |")
    w = metrics[winner]
    lines += ["", f"<details><summary>Per-field accuracy, base → {winner}</summary>", "",
              "| Field | " + " | ".join(SETS.values()) + " |", "| --- |" + " --- |" * len(SETS)]
    for f in score.KEYS:
        lines.append(f"| `{f}` | " + " | ".join(f"{b[s]['field_accuracy'][f]}% → {w[s]['field_accuracy'][f]}%"
                                                 for s in SETS) + " |")
    lines += ["", "</details>", ""]
    a = app[winner]
    lines.append(f"**The app adds one code rule** after the model: `+92`/`0092` phone numbers are rewritten to "
                 f"`03XXXXXXXXX` ([eval/postprocess.py](eval/postprocess.py)), the same way for both models. "
                 f"With it, {winner} booking-ready is {a['eval']}% in-distribution, {a['eval_ood']}% on unseen cities and "
                 f"{a['eval_handwritten']}% hand-written. Every number in the table above is the model alone.")
    h = decision["handwritten_without_v2_town_overlap"]
    lines += ["", f"{h['rows_excluded']} hand-written messages name a town that v2 added to training (Larkana, and "
              f"Sahiwal as the district of a Chichawatni address). Without them, hand-written booking-ready is "
              f"{h['v1']}% for v1 and {h['v2']}% for v2."]
    lines.append("")
    for v in ["v1", "v2"]:
        r = runs[v]
        lines.append(f"- {v}: {r['split_sizes']['train']} training examples, {r['settings']['epochs']} epochs, "
                     f"{round(r['training_seconds'] / 60, 1)} minutes on a free {PLATFORM[v]} {r['gpu']}, peak "
                     f"{r['peak_gpu_allocated_gb']} GB GPU memory. [Outputs and settings]"
                     f"(https://huggingface.co/{REPOS[v]}/tree/main/evidence).")
    if cpu:
        v = cpu.get("model_version", winner)
        label = {f"finetuned-{q}": f"Daakiya {v} {q}" for q in ["Q4_K_M", "Q5_K_M", "Q8_0"]}
        label["base-Q4_K_M"] = "Base Qwen3-1.7B Q4_K_M"
        lines += ["", f"**CPU only, no GPU:** llama.cpp {cpu.get('llama_cpp', '')} server, `-ngl 0`, {cpu['threads']} "
                  f"threads on {cpu['cpu']} ({cpu.get('platform', '')}, {cpu.get('ram_gb', '?')} GB RAM), "
                  "28 hand-written orders, model alone, greedy decoding:", "",
                  "| GGUF | File | RAM used | Seconds per order (median) | Generation speed | Booking-ready | Mean field accuracy |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for name, res in cpu["results"].items():
            r = res["eval_handwritten"]
            lines.append(f"| {label.get(name, name)} | {r['file_gb']} GB | {r['server_rss_gb']} GB | "
                         f"{r['median_seconds_per_order']} s | {r['mean_generation_tokens_per_s']} tok/s | "
                         f"{r['critical_exact']}% | {r['mean_field_accuracy']}% |")
        q4 = cpu["results"].get("finetuned-Q4_K_M", {}).get("eval_handwritten")
        if q4:
            before = metrics[winner]["eval_handwritten"]["critical_exact"]
            lost = round(before * 28 / 100) - round(q4["critical_exact"] * 28 / 100)
            lines += ["", f"Exporting to Q4_K_M costs a net {lost} of the 28 hand-written orders: {before}% booking-ready for the "
                      f"adapter before export, {q4['critical_exact']}% for the GGUF on CPU. "
                      f"[cpu_benchmark.json](results/{v}/cpu_benchmark.json) has every number, made with "
                      "[demo/daakiya_cpu_demo.ipynb](demo/daakiya_cpu_demo.ipynb)."]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--cpu", type=Path)
    a = ap.parse_args()
    runs, rows = {}, {}
    for v in ["v1", "v2"]:
        runs[v], rows[v] = load(v)
    for s in SETS:  # same prompts and references, so the comparison is like for like
        assert [r["reference"] for r in rows["v1"][s]] == [r["reference"] for r in rows["v2"][s]], s
    assert runs["v1"]["data_sha256"]["eval_ood"] == runs["v2"]["data_sha256"]["eval_ood"]
    n = {s: len(rows["v1"][s]) for s in SETS}
    metrics = {"base": {s: booking_ready(rows["v1"][s], "base_output") for s in SETS},
               "v1": {s: booking_ready(rows["v1"][s], "finetuned_output") for s in SETS},
               "v2": {s: booking_ready(rows["v2"][s], "finetuned_output") for s in SETS}}
    app = {v: {s: booking_ready(rows[v][s], "finetuned_output", True)["critical_exact"] for s in SETS} for v in ["v1", "v2"]}
    d = decide(metrics["v1"], metrics["v2"], n)
    winner = "v2" if d["ship_v2"] else "v1"
    skip = set(overlap_rows(rows["v1"]["eval_handwritten"]))
    clean = {v: booking_ready([r for i, r in enumerate(rows[v]["eval_handwritten"]) if i not in skip],
                              "finetuned_output")["critical_exact"] for v in ["v1", "v2"]}
    d["handwritten_without_v2_town_overlap"] = {"rows_excluded": len(skip), **clean}
    print(f"hand-written without the {len(skip)} messages naming a v2 training town: v1 {clean['v1']}%, v2 {clean['v2']}%")
    for s, label in SETS.items():
        print(f"{label:34} base {metrics['base'][s]['critical_exact']:5}%  v1 {metrics['v1'][s]['critical_exact']:5}%  "
              f"v2 {metrics['v2'][s]['critical_exact']:5}%   (app rule: v1 {app['v1'][s]}%, v2 {app['v2'][s]}%)")
    print("city accuracy, unseen cities:", metrics["v1"]["eval_ood"]["field_accuracy"]["city"], "->",
          metrics["v2"]["eval_ood"]["field_accuracy"]["city"])
    print("decision:", json.dumps(d), "->", winner)
    (ROOT / "results" / "v2").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "v2" / "decision.json").write_text(json.dumps({**d, "released": winner, "metrics": metrics,
                                                                       "app_rule": app}, indent=2) + "\n")
    if a.write:
        cpu = json.loads(a.cpu.read_text(encoding="utf-8")) if a.cpu else None
        block = results_block(winner, runs, metrics, app, cpu, d)
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        readme = re.sub(r"<!-- RESULTS:START -->.*<!-- RESULTS:END -->",
                        lambda _: f"<!-- RESULTS:START -->\n{block}\n<!-- RESULTS:END -->", readme, flags=re.S)
        with (ROOT / "README.md").open("w", encoding="utf-8", newline="\n") as f:
            f.write(readme)
        print("README results rewritten")


if __name__ == "__main__":
    main()
