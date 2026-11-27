#!/usr/bin/env python3
"""Evaluate GGUF models on this machine through a local Ollama server.

Both models get the identical raw prompt (the Qwen3 non-thinking chat template used in training),
greedy decoding and the same scorer as the Colab run. Records latency, tokens per second and outputs.

  python eval/run_local.py --model daakiya --sets eval_handwritten eval_ood
  python eval/run_local.py --model qwen3:1.7b --label base-q4 --sets eval_handwritten
"""

import argparse
import json
import platform
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import score  # noqa: E402

OLLAMA = "http://127.0.0.1:11434"
SYSTEM_PROMPT = (ROOT / "system_prompt.txt").read_text(encoding="utf-8").strip()


def render(message):
    return (f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{message}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def generate(model, message, num_predict=400):
    body = {"model": model, "prompt": render(message), "raw": True, "stream": False, "keep_alive": "30m",
            "options": {"temperature": 0, "top_k": 1, "seed": 42, "num_ctx": 2048, "num_predict": num_predict,
                        "stop": ["<|im_end|>", "<|endoftext|>"]}}
    req = urllib.request.Request(f"{OLLAMA}/api/generate", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.loads(r.read())
    out["wall_seconds"] = time.time() - t0
    return out


def cpu_name():
    try:
        return subprocess.check_output(["powershell", "-NoProfile", "-Command",
                                        "(Get-CimInstance Win32_Processor).Name"], text=True).strip()
    except Exception:
        return platform.processor()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", default=None)
    ap.add_argument("--sets", nargs="+", default=["eval_handwritten"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    label = a.label or a.model.replace(":", "-").replace("/", "_")
    out_dir = ROOT / "results" / "local"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    for split in a.sets:
        rows = [json.loads(line) for line in open(ROOT / "data" / f"{split}.jsonl", encoding="utf-8")]
        rows = rows[:a.limit] if a.limit else rows
        records, scores, gen_tps, walls = [], [], [], []
        generate(a.model, rows[0]["messages"][1]["content"], num_predict=8)  # load model and cache the system prompt
        for i, row in enumerate(rows, 1):
            msg, ref = row["messages"][1]["content"], row["messages"][2]["content"]
            res = generate(a.model, msg)
            s = score.score_one(res["response"], ref)
            tps = res.get("eval_count", 0) / max(res.get("eval_duration", 1) / 1e9, 1e-9)
            gen_tps.append(tps)
            walls.append(res["wall_seconds"])
            scores.append(s)
            records.append({"message": msg, "reference": ref, "output": res["response"], "score": s,
                            "wall_seconds": round(res["wall_seconds"], 2), "output_tokens": res.get("eval_count"),
                            "gen_tokens_per_s": round(tps, 1)})
            print(f"{label} {split} {i}/{len(rows)} critical={s['critical']} {res['wall_seconds']:.1f}s", flush=True)
        with open(out_dir / f"{label}__{split}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        agg = score.aggregate(scores)
        walls_sorted = sorted(walls)
        agg.update({"model": a.model, "median_seconds_per_order": round(walls_sorted[len(walls) // 2], 2),
                    "mean_gen_tokens_per_s": round(sum(gen_tps) / len(gen_tps), 1),
                    "cpu": cpu_name(), "runtime": "ollama (CPU only, no GPU)", "num_ctx": 2048})
        summary.setdefault(label, {})[split] = agg
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({label: {split: {k: agg[k] for k in ['valid_json', 'critical_exact', 'mean_field_accuracy',
                                                               'median_seconds_per_order', 'mean_gen_tokens_per_s']}}}))


if __name__ == "__main__":
    main()
