#!/usr/bin/env python3
"""Write Ollama Modelfiles that pin the non-thinking Qwen3 template and Daakiya's system prompt.

  python scripts/make_modelfiles.py
  ollama create daakiya -f models/Modelfile            (needs models/daakiya-qwen3-1.7b-Q4_K_M.gguf)
  ollama create daakiya-base -f models/Modelfile.base  (stock qwen3:1.7b with the same prompt, for comparison)
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SYSTEM = (ROOT / "system_prompt.txt").read_text(encoding="utf-8").strip()
TEMPLATE = '''TEMPLATE """<|im_start|>system
{{ .System }}<|im_end|>
<|im_start|>user
{{ .Prompt }}<|im_end|>
<|im_start|>assistant
<think>

</think>

"""'''
PARAMS = """PARAMETER temperature 0
PARAMETER top_k 1
PARAMETER num_ctx 2048
PARAMETER num_predict 400
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|endoftext|>"
"""


def write(name, source):
    path = ROOT / "models" / name
    path.parent.mkdir(exist_ok=True)
    text = f'FROM {source}\n{TEMPLATE}\nSYSTEM """{SYSTEM}"""\n{PARAMS}'
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print("wrote", path)


write("Modelfile", "./daakiya-qwen3-1.7b-v2-Q4_K_M.gguf")
write("Modelfile.q8", "./daakiya-qwen3-1.7b-v2-Q8_0.gguf")
write("Modelfile.base", "qwen3:1.7b")


# Files Ollama reads from a Hugging Face GGUF repo, so `ollama run hf.co/<repo>:Q4_K_M` uses the same
# non-thinking template, system prompt and greedy decoding as the evaluation (huggingface.co/docs/hub/ollama).
OLLAMA_HF = ROOT / "models" / "ollama"
OLLAMA_HF.mkdir(exist_ok=True)
hf_files = {
    "system": SYSTEM + "\n",
    "template": TEMPLATE[len('TEMPLATE """'):-len('"""')],
    "params": json.dumps({"temperature": 0, "top_k": 1, "num_ctx": 2048, "num_predict": 400,
                          "stop": ["<|im_end|>", "<|endoftext|>"]}, indent=2) + "\n",
}
for name, text in hf_files.items():
    with (OLLAMA_HF / name).open("w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print("wrote", OLLAMA_HF / name)
