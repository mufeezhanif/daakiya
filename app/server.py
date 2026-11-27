#!/usr/bin/env python3
"""Daakiya demo app: a local web page for sellers, backed by a local Ollama server. No internet needed.

  python app/server.py            then open http://127.0.0.1:8765
Models: 'daakiya' (fine-tuned GGUF) and 'qwen3:1.7b' (stock base) must be available in Ollama.
"""

import json
import sys
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import score  # noqa: E402
from run_local import render  # noqa: E402

OLLAMA = "http://127.0.0.1:11434"
PORT = 8765
MODELS = {"daakiya": "Daakiya (fine-tuned Qwen3-1.7B, Q4_K_M)", "qwen3:1.7b": "Base Qwen3-1.7B (Q4_K_M)"}


def ollama(path, body=None, timeout=600):
    req = urllib.request.Request(OLLAMA + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def parse(model, message):
    t0 = time.time()
    res = ollama("/api/generate", {"model": model, "prompt": render(message), "raw": True, "stream": False,
                                   "keep_alive": "60m",
                                   "options": {"temperature": 0, "top_k": 1, "num_ctx": 2048, "num_predict": 400,
                                               "stop": ["<|im_end|>", "<|endoftext|>"]}})
    tokens = res.get("eval_count", 0)
    return {"model": model, "label": MODELS.get(model, model), "raw": res.get("response", ""),
            "parsed": score.parse(res.get("response", "")), "seconds": round(time.time() - t0, 2),
            "output_tokens": tokens,
            "tokens_per_s": round(tokens / max(res.get("eval_duration", 1) / 1e9, 1e-9), 1)}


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
        if self.path in ("/", "/index.html"):
            return self._send(200, (ROOT / "app" / "index.html").read_bytes(), "text/html")
        if self.path == "/api/status":
            try:
                names = {m["name"] for m in ollama("/api/tags", timeout=5).get("models", [])}
                names |= {n.split(":")[0] for n in names if n.endswith(":latest")}
                return self._send(200, {"ollama": True, "models": {m: (m in names) for m in MODELS},
                                        "labels": MODELS})
            except Exception as exc:
                return self._send(200, {"ollama": False, "error": str(exc), "models": {}, "labels": MODELS})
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
            return self._send(200, parse(model, message[:4000]))
        except Exception as exc:
            return self._send(500, {"error": str(exc)})


if __name__ == "__main__":
    print(f"Daakiya running at http://127.0.0.1:{PORT}  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
