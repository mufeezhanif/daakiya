#!/usr/bin/env python3
"""Download the evaluation evidence from the Hugging Face adapter repo into results/ and
write the results tables into README.md between the RESULTS markers.

  python scripts/fill_results.py someone786/daakiya-qwen3-1.7b-lora
"""

import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = sys.argv[1] if len(sys.argv) > 1 else "someone786/daakiya-qwen3-1.7b-lora"
OUT = ROOT / "results"
NAMES = {"eval": "In-distribution (100)", "eval_ood": "Unseen cities and phrasing (80)",
         "eval_handwritten": "Hand-written messages (28)"}
FIELDS = ["customer_name", "phone", "city", "area", "address", "landmark", "items", "cod_amount", "payment", "missing"]


def fetch(name, required=True):
    url = f"https://huggingface.co/{REPO}/resolve/main/evidence/{name}"
    try:
        data = urllib.request.urlopen(url, timeout=60).read()
    except Exception as exc:
        if required:
            raise SystemExit(f"cannot download {url}: {exc}")
        return None
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_bytes(data)
    return data


def main():
    run = json.loads(fetch("run.json"))
    for s in NAMES:
        fetch(f"comparison_{s}.jsonl")
    fetch("training-log.json", required=False)
    cpu_raw = fetch("cpu_benchmark.json", required=False)
    b, t = run["base_metrics"], run["finetuned_metrics"]
    lines = ["Same system prompt, same held-out orders, greedy decoding. The base is the 4-bit Qwen3-1.7B with the "
             "adapter disabled, and the fine-tuned model is the same base with the adapter (before GGUF export).", "",
             "| Test set | Booking-ready (all courier fields exact) | Mean field accuracy | Valid JSON |",
             "| --- | --- | --- | --- |"]
    for s, label in NAMES.items():
        lines.append(f"| {label} | {b[s]['critical_exact']}% → **{t[s]['critical_exact']}%** | "
                     f"{b[s]['mean_field_accuracy']}% → **{t[s]['mean_field_accuracy']}%** | "
                     f"{b[s]['valid_json']}% → {t[s]['valid_json']}% |")
    lines += ["", "<details><summary>Per-field accuracy, base → fine-tuned</summary>", "",
              "| Field | " + " | ".join(NAMES.values()) + " |", "| --- |" + " --- |" * len(NAMES)]
    for f in FIELDS:
        lines.append(f"| `{f}` | " + " | ".join(f"{b[s]['field_accuracy'][f]}% → {t[s]['field_accuracy'][f]}%"
                                                 for s in NAMES) + " |")
    lines += ["", "</details>", ""]
    lines.append(f"Training: {run['split_sizes']['train']} examples, {round(run['training_seconds'] / 60, 1)} minutes "
                 f"on a free Colab {run['gpu']}, peak {run['peak_gpu_allocated_gb']} GB GPU memory. "
                 f"[All outputs and settings](https://huggingface.co/{REPO}/tree/main/evidence).")
    if cpu_raw:
        cpu = json.loads(cpu_raw)
        lines += ["", f"**CPU only, no GPU** (llama.cpp server, `-ngl 0`, {cpu['threads']} threads on {cpu['cpu']}), "
                  "28 hand-written orders:", "",
                  "| GGUF | File size | RAM used | Seconds per order (median) | Generation speed | Booking-ready | Mean field accuracy |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for name, res in cpu["results"].items():
            r = res.get("eval_handwritten")
            if r:
                lines.append(f"| {name} | {r['file_gb']} GB | {r['server_rss_gb']} GB | {r['median_seconds_per_order']} s | "
                             f"{r['mean_generation_tokens_per_s']} tok/s | {r['critical_exact']}% | {r['mean_field_accuracy']}% |")
    block = "\n".join(lines)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    readme = re.sub(r"<!-- RESULTS:START -->.*<!-- RESULTS:END -->",
                    lambda _: f"<!-- RESULTS:START -->\n{block}\n<!-- RESULTS:END -->", readme, flags=re.S)
    with (ROOT / "README.md").open("w", encoding="utf-8", newline="\n") as f:
        f.write(readme)
    print(block)


if __name__ == "__main__":
    main()
