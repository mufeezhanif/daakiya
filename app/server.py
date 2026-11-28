#!/usr/bin/env python3
"""Daakiya demo app: a small web page for sellers backed by a CPU model server. No GPU, no cloud API.

Backends
  llamacpp (default): two llama-server processes, fine-tuned on TUNED_URL and stock base on BASE_URL.
                      Used by the Hugging Face Space (see space/start.py).
  ollama:             a local Ollama server with models 'daakiya' and 'qwen3:1.7b'.

  python app/server.py            then open http://127.0.0.1:8765
"""

import json
import os
import sys
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import score  # noqa: E402
import postprocess  # noqa: E402

SYSTEM_PROMPT = (ROOT / "system_prompt.txt").read_text(encoding="utf-8").strip()
BACKEND = os.environ.get("DAAKIYA_BACKEND", "llamacpp")
HOST, PORT = os.environ.get("HOST", "127.0.0.1"), int(os.environ.get("PORT", "8765"))
LLAMA = {"daakiya": os.environ.get("TUNED_URL", "http://127.0.0.1:8081"),
         "qwen3:1.7b": os.environ.get("BASE_URL", "http://127.0.0.1:8082")}
OLLAMA = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
MODELS = {"daakiya": os.environ.get("TUNED_LABEL", "Daakiya (fine-tuned Qwen3-1.7B, Q4_K_M)"),
          "qwen3:1.7b": "Base Qwen3-1.7B (Q4_K_M)"}
HARDWARE = os.environ.get("HARDWARE_NOTE", "CPU only, no GPU")
STOP = ["<|im_end|>", "<|endoftext|>"]


def render(message):
    """Qwen3 chat template with thinking disabled: identical to training and evaluation."""
    return (f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{message}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def http(url, body=None, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def generate(model, message):
    t0 = time.time()
    if BACKEND == "llamacpp":
        res = http(LLAMA[model] + "/completion", {"prompt": render(message), "n_predict": 400, "temperature": 0,
                                                  "top_k": 1, "stop": STOP, "cache_prompt": True})
        text, timings = res.get("content", ""), res.get("timings", {})
        tokens, tps = timings.get("predicted_n", 0), timings.get("predicted_per_second", 0.0)
    else:
        res = http(OLLAMA + "/api/generate", {"model": model, "prompt": render(message), "raw": True, "stream": False,
                                              "keep_alive": "60m", "options": {"temperature": 0, "top_k": 1,
                                              "num_ctx": 2048, "num_predict": 400, "stop": STOP}})
        text, tokens = res.get("response", ""), res.get("eval_count", 0)
        tps = tokens / max(res.get("eval_duration", 1) / 1e9, 1e-9)
    parsed, fixed = postprocess.apply(score.parse(text))   # same code rule for both models
    return {"model": model, "label": MODELS[model], "raw": text, "parsed": parsed, "fixed_by_code": fixed,
            "seconds": round(time.time() - t0, 2), "output_tokens": tokens, "tokens_per_s": round(tps, 1)}


def ready():
    out = {}
    for m in MODELS:
        try:
            if BACKEND == "llamacpp":
                out[m] = http(LLAMA[m] + "/health", timeout=3).get("status") == "ok"
            else:
                names = {x["name"] for x in http(OLLAMA + "/api/tags", timeout=3).get("models", [])}
                out[m] = m in names or f"{m}:latest" in names
        except Exception:
            out[m] = False
    return out


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):
        sys.stderr.write("%s\n" % (fmt % args))

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            return self._send(200, (ROOT / "app" / "index.html").read_bytes(), "text/html")
        if path == "/api/status":
            return self._send(200, {"backend": BACKEND, "models": ready(), "labels": MODELS, "hardware": HARDWARE})
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/api/parse":
            return self._send(404, {"error": "not found"})
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            message, model = (req.get("message") or "").strip(), req.get("model", "daakiya")
            if not message:
                return self._send(400, {"error": "empty message"})
            if model not in MODELS:
                return self._send(400, {"error": "unknown model"})
            return self._send(200, generate(model, message[:4000]))
        except Exception as exc:
            return self._send(503, {"error": f"model not ready yet or failed: {exc}"})


if __name__ == "__main__":
    print(f"Daakiya ({BACKEND}) on http://{HOST}:{PORT}", flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
