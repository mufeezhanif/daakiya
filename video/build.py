#!/usr/bin/env python3
"""Assemble the demo video from the cards and a raw screen recording with ffmpeg.

  python video/build.py frames video/raw/demo.mp4 --every 5     contact sheet with timestamps, to pick cuts
  python video/build.py build video/edit.json                    writes the MP4 named in the plan

Plan (JSON): {"raw": "video/raw/demo.mp4", "out": "video/out/daakiya_demo.mp4", "keep_audio": false,
              "segments": [{"card": "01_title", "seconds": 3.5},
                           {"from": 4.0, "to": 20.0, "speed": 1, "caption": "text shown at the bottom"}, ...]}
A raw segment with speed > 1 is sped up (use it for the CPU waiting time and say so in the caption).
"""

import json
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
FONT = Path("C:/Windows/Fonts/segoeuib.ttf")
W, H, FPS = 1920, 1080, 30
BG = "0xf5f2ea"
ENC = ["-r", str(FPS), "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
       "-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2"]


def ffmpeg(args, cwd):
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"] + args
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if res.returncode:
        sys.exit(f"ffmpeg failed: {' '.join(cmd)}\n{res.stderr[-2000:]}")


def duration(path):
    out = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                   str(path)], text=True)
    return float(out.strip())


def has_audio(path):
    out = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                                   "stream=index", "-of", "csv=p=0", str(path)], text=True)
    return bool(out.strip())


def caption_filter(work, idx, text):
    if not text:
        return ""
    (work / f"cap{idx}.txt").write_text("\n".join(textwrap.wrap(text, 64)), encoding="utf-8")
    return (f",drawtext=fontfile=font.ttf:textfile=cap{idx}.txt:fontsize=42:fontcolor=white:line_spacing=2:"
            f"box=1:boxcolor=0x0b6e4f@0.92:boxborderw=24:x=(w-text_w)/2:y=h-text_h-70")


def build(plan_path):
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    root = HERE.parent
    raw = (root / plan["raw"]).resolve() if plan.get("raw") else None
    out = (root / plan.get("out", "video/out/daakiya_demo.mp4")).resolve()
    work = HERE / "work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    shutil.copy(FONT, work / "font.ttf")
    raw_audio = raw is not None and plan.get("keep_audio") and has_audio(raw)
    parts, total = [], 0.0
    for i, seg in enumerate(plan["segments"]):
        part = work / f"part{i:02d}.mp4"
        if "card" in seg:
            secs = float(seg["seconds"])
            card = HERE / "cards" / f"{seg['card']}.png"
            ffmpeg(["-loop", "1", "-t", f"{secs}", "-i", str(card), "-f", "lavfi", "-t", f"{secs}",
                    "-i", "anullsrc=r=48000:cl=stereo",
                    "-vf", f"scale={W}:{H},format=yuv420p,fade=t=in:st=0:d=0.3{caption_filter(work, i, seg.get('caption'))}",
                    "-shortest"] + ENC + [part.name], work)
        else:
            a, b, speed = float(seg["from"]), float(seg["to"]), float(seg.get("speed", 1))
            secs = (b - a) / speed
            vf = (f"setpts=(PTS-STARTPTS)/{speed},scale={W}:{H}:force_original_aspect_ratio=decrease,"
                  f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color={BG},format=yuv420p{caption_filter(work, i, seg.get('caption'))}")
            if raw_audio and speed == 1:
                ffmpeg(["-ss", f"{a}", "-to", f"{b}", "-i", str(raw), "-vf", vf, "-af", "asetpts=PTS-STARTPTS"]
                       + ENC + [part.name], work)
            else:
                ffmpeg(["-ss", f"{a}", "-to", f"{b}", "-i", str(raw), "-f", "lavfi", "-t", f"{secs}",
                        "-i", "anullsrc=r=48000:cl=stereo", "-map", "0:v", "-map", "1:a", "-vf", vf, "-t", f"{secs}"]
                       + ENC + [part.name], work)
        parts.append(part.name)
        total += secs
    (work / "list.txt").write_text("".join(f"file '{p}'\n" for p in parts), encoding="utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg(["-f", "concat", "-safe", "0", "-i", "list.txt", "-c", "copy", "-movflags", "+faststart", str(out)], work)
    print(f"wrote {out} ({duration(out):.1f} s, planned {total:.1f} s)")


def frames(video, every):
    from PIL import Image, ImageDraw, ImageFont
    video = Path(video).resolve()
    work = HERE / "work" / "frames"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    ffmpeg(["-i", str(video), "-vf", f"fps=1/{every},scale=480:-2", "f%04d.png"], work)
    shots = sorted(work.glob("f*.png"))
    cols = 4
    w, h = Image.open(shots[0]).size
    sheet = Image.new("RGB", (cols * w, ((len(shots) + cols - 1) // cols) * (h + 28)), "white")
    d, f = ImageDraw.Draw(sheet), ImageFont.truetype(str(FONT), 20)
    for i, s in enumerate(shots):
        x, y = (i % cols) * w, (i // cols) * (h + 28)
        sheet.paste(Image.open(s), (x, y + 28))
        d.text((x + 6, y + 2), f"t = {i * every:.0f} s", font=f, fill="black")
    path = HERE / "work" / "frames_sheet.png"
    sheet.save(path)
    print(f"{video.name}: {duration(video):.1f} s, {len(shots)} frames -> {path}")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "build":
        build(sys.argv[2])
    elif len(sys.argv) >= 3 and sys.argv[1] == "frames":
        frames(sys.argv[2], float(sys.argv[sys.argv.index("--every") + 1]) if "--every" in sys.argv else 5)
    else:
        sys.exit(__doc__)
