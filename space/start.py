#!/usr/bin/env python3
"""Hugging Face Space entrypoint: serve the web app at once, then download both GGUFs and start
two CPU-only llama-server processes (fine-tuned on 8081, stock base on 8082)."""

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

APP = Path("/app/daakiya")
CFG = json.loads((APP / "space_config.json").read_text())
CACHE = Path(os.environ.get("MODEL_CACHE", "/tmp/models"))
CACHE.mkdir(parents=True, exist_ok=True)
THREADS = str(os.cpu_count() or 2)


def fetch(repo, name):
    dest = CACHE / name
    if not dest.exists():
        print("downloading", repo, name, flush=True)
        part = dest.with_name(name + ".part")
        urllib.request.urlretrieve(f"https://huggingface.co/{repo}/resolve/main/{name}", part)
        part.rename(dest)
    return dest


env = dict(os.environ, DAAKIYA_BACKEND="llamacpp", HOST="0.0.0.0", PORT="7860",
           HARDWARE_NOTE=f"Free Hugging Face CPU Space, {THREADS} vCPU, no GPU")
web = subprocess.Popen([sys.executable, str(APP / "app" / "server.py")], env=env)
servers = []
for repo, name, port in [(CFG["tuned_repo"], CFG["tuned_file"], 8081), (CFG["base_repo"], CFG["base_file"], 8082)]:
    path = fetch(repo, name)
    servers.append(subprocess.Popen(["/app/llama-server", "-m", str(path), "--host", "127.0.0.1", "--port", str(port),
                                     "-c", "2048", "-t", THREADS, "-ngl", "0", "--parallel", "1"]))
print("model servers started", flush=True)
while web.poll() is None:
    time.sleep(5)
    for s in servers:
        if s.poll() is not None:
            print("a model server exited with", s.returncode, flush=True)
sys.exit(web.returncode)
