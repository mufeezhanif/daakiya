#!/usr/bin/env python3
"""Render the 1920x1080 title, problem, results, CPU and outro cards for the demo video.

Numbers come from video/numbers.json, so the cards always match the README.
  python video/make_cards.py            writes video/cards/*.png
"""

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
OUT = HERE / "cards"
W, H = 1920, 1080
BG, INK, MUTED, GREEN, GREEN_SOFT, LINE = "#f5f2ea", "#1d2520", "#66706a", "#0b6e4f", "#e3f3ec", "#e4dfd3"
RED, CHAT = "#b42318", "#e8f8dc"
FONTS = Path("C:/Windows/Fonts")


def font(size, weight="regular"):
    name = {"regular": "segoeui.ttf", "semibold": "seguisb.ttf", "bold": "segoeuib.ttf", "mono": "consola.ttf"}[weight]
    return ImageFont.truetype(str(FONTS / name), size)


def canvas():
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 14], fill=GREEN)
    d.rounded_rectangle([140, 90, 222, 172], radius=20, fill=GREEN)
    d.text((181, 131), "D", font=font(54, "bold"), fill="white", anchor="mm")
    d.text((246, 131), "Daakiya", font=font(40, "bold"), fill=INK, anchor="lm")
    d.text((W - 140, 131), "#QwenLocalHackathon", font=font(30, "semibold"), fill=GREEN, anchor="rm")
    return img, d


def wrap(d, text, f, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if d.textlength(trial, font=f) <= width:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    return lines + ([cur] if cur else [])


def title(n):
    img, d = canvas()
    d.text((140, 330), "WhatsApp orders in,", font=font(104, "bold"), fill=INK)
    d.text((140, 460), "courier bookings out.", font=font(104, "bold"), fill=GREEN)
    d.text((140, 640), "Qwen3-1.7B fine-tuned for Pakistani cash-on-delivery sellers.", font=font(44), fill=INK)
    d.text((140, 710), "Runs on a CPU. No GPU, no cloud AI API.", font=font(44), fill=MUTED)
    return img


def problem(n):
    img, d = canvas()
    d.text((140, 250), "Every day, small sellers get orders like this:", font=font(52, "semibold"), fill=INK)
    msg = n["problem_message"]
    f = font(42)
    lines = wrap(d, msg, f, 1500)
    top, lh = 360, 60
    d.rounded_rectangle([140, top, 1700, top + 50 + lh * len(lines)], radius=28, fill=CHAT)
    for i, line in enumerate(lines):
        d.text((180, top + 25 + i * lh), line, font=f, fill=INK)
    y = top + 50 + lh * len(lines) + 70
    d.text((140, y), "...and type every one into a courier portal by hand.", font=font(46), fill=MUTED)
    return img


def results(n):
    img, d = canvas()
    d.text((140, 240), "Held-out test orders the model never saw in training", font=font(54, "bold"), fill=INK)
    d.text((140, 318), "Booking-ready = every field a courier needs is exactly right. Same prompt, greedy decoding.",
           font=font(32), fill=MUTED)
    cols = [("Generated orders", n["booking_ready"]["eval"], n["sizes"]["eval"]),
            ("Unseen cities", n["booking_ready"]["eval_ood"], n["sizes"]["eval_ood"]),
            ("Hand-written", n["booking_ready"]["eval_handwritten"], n["sizes"]["eval_handwritten"])]
    x0, cw, gap = 140, 520, 60
    for i, (label, (base, tuned), size) in enumerate(cols):
        x = x0 + i * (cw + gap)
        d.rounded_rectangle([x, 420, x + cw, 860], radius=28, fill="white", outline=LINE, width=3)
        d.text((x + 40, 470), f"{label} ({size})", font=font(38, "semibold"), fill=INK)
        d.text((x + 40, 560), "Base Qwen3-1.7B", font=font(30), fill=MUTED)
        d.text((x + cw - 40, 560), f"{base:g}%", font=font(44, "bold"), fill=RED, anchor="ra")
        d.line([x + 40, 640, x + cw - 40, 640], fill=LINE, width=3)
        d.text((x + 40, 665), "Daakiya", font=font(30, "semibold"), fill=GREEN)
        d.text((x + cw - 40, 845), f"{tuned:g}%", font=font(112, "bold"), fill=GREEN, anchor="rd")
    d.text((140, 920), n["results_footnote"], font=font(32), fill=MUTED)
    return img


def cpu(n):
    img, d = canvas()
    c = n["cpu"]
    d.text((140, 250), "Runs on 2 slow cloud CPU cores. No GPU.", font=font(66, "bold"), fill=INK)
    stats = [(f"{c['file_gb']:g} GB", f"{c['quant']} GGUF file"), (f"{c['ram_gb']:g} GB", "RAM while running"),
             (f"~{c['sec_per_order']:g} s", "per order, 2 vCPU"), (f"{c['booking_ready']:g}%", "booking-ready on CPU")]
    for i, (big, small) in enumerate(stats):
        x = 140 + i * 420
        d.rounded_rectangle([x, 400, x + 380, 680], radius=28, fill="white", outline=LINE, width=3)
        d.text((x + 190, 510), big, font=font(84, "bold"), fill=GREEN, anchor="mm")
        d.text((x + 190, 610), small, font=font(30), fill=MUTED, anchor="mm")
    d.text((140, 760), f"llama.cpp {c['llama_cpp']}, -ngl 0 · {c['cpu_name']}, {c['threads']} threads",
           font=font(34), fill=INK)
    d.text((140, 820), "Customer data stays on the shop's machine.", font=font(34), fill=MUTED)
    return img


def outro(n):
    img, d = canvas()
    d.text((140, 260), "Open source. Try it free, nothing to install.", font=font(66, "bold"), fill=INK)
    rows = [("Code, data, evaluation", "github.com/mufeezhanif/daakiya"),
            ("Model (GGUF)", n["model_link"]),
            ("CPU demo", "Colab notebook linked in the README")]
    for i, (k, v) in enumerate(rows):
        y = 420 + i * 120
        d.text((140, y), k, font=font(36), fill=MUTED)
        d.text((640, y), v, font=font(40, "semibold"), fill=GREEN)
    d.text((140, 820), "Synthetic training data only. No real customer data.", font=font(34), fill=MUTED)
    return img


def main():
    n = json.loads((HERE / "numbers.json").read_text(encoding="utf-8"))
    OUT.mkdir(exist_ok=True)
    for name, fn in [("01_title", title), ("02_problem", problem), ("03_results", results), ("04_cpu", cpu),
                     ("05_outro", outro)]:
        fn(n).save(OUT / f"{name}.png")
        print("wrote", OUT / f"{name}.png")


if __name__ == "__main__":
    main()
