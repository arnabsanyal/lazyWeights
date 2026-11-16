#!/usr/bin/env python3
"""Stitches rendered demo videos (lwrender.py) into one video, with a title card before each experiment, and draws a
YouTube thumbnail (1280x720) that lists every experiment in it. Card and thumbnail text comes from the recordings: a
race's JSON (next to its MP4) or a chat's .cast (its banner). Needs Pillow and ffmpeg.

  python3 lwcompose.py -o orin_races.mp4 --title "LazyWeights vs llama.cpp on the Jetson Orin Nano Super" \
      race_orin_smollm_1.mp4 race_orin_phi3_1_spec.mp4 race_orin_mistral_1_spec.mp4
  python3 lwcompose.py -o chats.mp4 --title "..." chat_orin_mistral.mp4 chat_nano_mistral.mp4@4

`file.mp4@N` marks a video rendered at N x speed (the card says so).
"""
import argparse
import json
import os
import re
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont

SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
SANS_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
BG, FG, DIM = (24, 24, 27), (228, 228, 231), (150, 150, 158)
AMBER, BLUE, GREEN = (255, 175, 0), (0, 135, 255), (95, 175, 95)
ANSI = re.compile(r"\033\[[0-9;?]*[A-Za-z]")
SHORT = {"SmolLM-1.7B-Instruct": "SmolLM-1.7B", "Phi-3-mini-4k-instruct": "Phi-3-mini",
         "Mistral-7B-Instruct-v0.2": "Mistral-7B"}


def font(size, bold=False):
    return ImageFont.truetype(SANS_B if bold else SANS, size)


def fit(d, text, size, bold, width):
    """The largest font up to `size` that fits `text` in `width` pixels."""
    while size > 12 and d.textlength(text, font=font(size, bold)) > width:
        size -= 1
    return font(size, bold)


# ---------------------------------------------------------------- experiment descriptions
def race_info(path, speed):
    r = json.load(open(path))
    L = [x["left"]["stats"] for x in r["runs"]]
    R = [x["right"]["stats"] for x in r["runs"]]
    ms_l = 1000 * sum(s["gen_s"] for s in L) / sum(s["new_tokens"] for s in L)
    ms_r = 1000 * sum(s["gen_s"] for s in R) / sum(s["new_tokens"] - 1 for s in R)
    return {"kind": "race", "device": r["device"], "model": r["model"], "point": r["point"], "mode": r["mode"],
            "left": r["left"], "right": r["right"], "n": len(r["runs"]), "ms_l": ms_l, "ms_r": ms_r, "speed": speed}


def cast_info(path, speed):
    text = ""
    with open(path) as f:
        f.readline()
        for l in f:
            text += json.loads(l)[2]
    text = ANSI.sub("", text).replace("\r", "")
    m1 = re.search(r"LazyWeights\s+(.+?), ≤([\d.]+)% perplexity budget, ([\d.]+) bits/weight \(llama.cpp baseline: "
                   r"(.+?), ([\d.]+)\)", text)
    l2 = text[m1.end():].strip().split("\n")[0]
    dev, variant, mode = [x.strip() for x in l2.split(" | ")[:3]]
    ms = [float(x) for x in re.findall(r"\| ([\d.]+) ms/token", text)]
    turns = len(re.findall(r"\n\S+ › ", "\n" + text)) // 2
    return {"kind": "chat", "device": dev, "model": m1.group(1), "point": m1.group(2), "mode": mode,
            "bw": float(m1.group(3)), "base": m1.group(4), "base_bw": float(m1.group(5)), "variant": variant,
            "ms": sum(ms) / len(ms), "turns": turns, "speed": speed}


def info(arg):
    path, _, sp = arg.partition("@")
    speed = float(sp) if sp else 1.0
    stem = os.path.splitext(path)[0]
    if os.path.exists(stem + ".json"):
        return path, race_info(stem + ".json", speed)
    return path, cast_info(stem + ".cast", speed)


def rate(ms):
    return "%.2f s/token" % (ms / 1000) if ms >= 1000 else "%.0f ms/token" % ms


# ---------------------------------------------------------------- cards
def card(title, k, n, e, W=1920, H=1080):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    x, y = 140, 150
    d.text((x, y), "%s   ·   %d of %d" % (title, k, n), font=font(34), fill=DIM)
    y += 110
    head = ("Live chat:  " if e["kind"] == "chat" else "") + e["model"]
    d.text((x, y), head, font=font(84, True), fill=FG)
    y += 125
    d.text((x, y), e["device"], font=font(46), fill=FG)
    y += 70
    d.text((x, y), "≤%s%% perplexity budget   ·   %s" % (e["point"], e["mode"]), font=font(40), fill=DIM)
    y += 120
    if e["kind"] == "race":
        rows = [(AMBER, e["left"]["title"], "%.3f bits/weight   ·   %s" % (e["left"]["bw"], e["left"]["sub"])),
                (BLUE, e["right"]["title"], "%.3f bits/weight   ·   %s" % (e["right"]["bw"], e["right"]["sub"]))]
    else:
        rows = [(BLUE, "LazyWeights", "%.3f bits/weight   ·   %s" % (e["bw"], e["variant"])),
                (DIM, "llama.cpp baseline", "%s, %.3f bits/weight (not shown)" % (e["base"], e["base_bw"]))]
    for col, name, sub in rows:
        d.rectangle([x, y + 6, x + 12, y + 96], fill=col)
        d.text((x + 40, y), name, font=font(48, True), fill=col)
        d.text((x + 40, y + 62), sub, font=fit(d, sub, 34, False, W - 2 * x - 40), fill=FG)
        y += 140
    y += 20
    if e["kind"] == "race":
        foot = "Each side ran alone on the board; replayed side by side %s." % (
            "in real time" if e["speed"] == 1 else "at %gx speed" % e["speed"])
    else:
        foot = "Messages typed by a script; replies and timings live from the board%s." % (
            "" if e["speed"] == 1 else ", played at %gx speed" % e["speed"])
    d.text((x, y), foot, font=fit(d, foot, 34, False, W - 2 * x), fill=DIM)
    return im


# ---------------------------------------------------------------- thumbnail
def thumbnail(title, sub, exps, out, W=1280, H=720):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    x = 70
    d.text((x, 55), title, font=fit(d, title, 76, True, W - 2 * x), fill=FG)
    d.text((x, 155), sub, font=fit(d, sub, 36, False, W - 2 * x), fill=DIM)
    rows = []
    for e in exps:
        name = SHORT.get(e["model"], e["model"])
        if e["kind"] == "race":
            what = name + ("  + speculation" if "speculation" in e["mode"] else "")
            big = "%.1f× faster" % (e["ms_l"] / e["ms_r"])
            small = "llama.cpp %s  →  LazyWeights %s" % (rate(e["ms_l"]), rate(e["ms_r"]))
            col = BLUE
        else:
            what = e["device"].split(" (")[0].replace("Jetson ", "Jetson ") + ", " + e["device"].split("(")[1].split(",")[0]
            big = rate(e["ms"])
            small = ("Huffman-coded, streamed from USB, decoded on the GPU" if "streamed" in e["variant"] else
                     "fixed-width twin" + (", speculation" if "speculation" in e["mode"] else ""))
            col = GREEN
        rows.append((what, big, small, col))
    bf = font(64, True)
    room = W - 70 - max(d.textlength(b, font=bf) for _, b, _, _ in rows) - 40 - (x + 34)
    tf = min((fit(d, w, 50, True, room) for w, _, _, _ in rows), key=lambda f: f.size)
    sf = min((fit(d, sm, 30, False, room) for _, _, sm, _ in rows), key=lambda f: f.size)
    rh = 140
    y = 245 + max(0, (H - 245 - 40 - rh * len(rows)) // 2)
    for what, big, small, col in rows:
        d.rectangle([x, y + 8, x + 10, y + rh - 22], fill=col)
        d.text((x + 34, y), what, font=tf, fill=FG)
        d.text((x + 34, y + 62), small, font=sf, fill=DIM)
        d.text((W - 70 - d.textlength(big, font=bf), y + 8), big, font=bf, fill=col)
        y += rh
    im.save(out)


# ---------------------------------------------------------------- video
def encode(cmd):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error"] + cmd, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("videos", nargs="+")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--title", required=True, help="shown on every card")
    ap.add_argument("--thumb-title", default=None)
    ap.add_argument("--thumb-sub", default="Same board, same prompt, same quality budget")
    ap.add_argument("--card-s", type=float, default=4.5)
    ap.add_argument("--thumb-only", action="store_true", help="redraw the thumbnail, skip the video")
    a = ap.parse_args()
    items = [info(v) for v in a.videos]
    exps = [e for _, e in items]
    if a.thumb_only:
        thumbnail(a.thumb_title or a.title, a.thumb_sub, exps, os.path.splitext(a.out)[0] + "_thumb.png")
        return
    T = tempfile.mkdtemp()
    parts = []
    for k, (path, e) in enumerate(items):
        png = os.path.join(T, "card%d.png" % k)
        card(a.title, k + 1, len(items), e).save(png)
        mp4 = os.path.join(T, "card%d.mp4" % k)
        f = 0.4
        encode(["-loop", "1", "-framerate", "30", "-i", png, "-t", str(a.card_s), "-vf",
                "fade=in:st=0:d=%g,fade=out:st=%g:d=%g,format=yuv420p" % (f, a.card_s - f, f),
                "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-r", "30", mp4])
        parts += [mp4, os.path.abspath(path)]
    lst = os.path.join(T, "list.txt")
    with open(lst, "w") as f:
        f.write("".join("file '%s'\n" % p for p in parts))
    encode(["-f", "concat", "-safe", "0", "-i", lst, "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-r", "30",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out])
    thumb = os.path.splitext(a.out)[0] + "_thumb.png"
    thumbnail(a.thumb_title or a.title, a.thumb_sub, exps, thumb)
    dur = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                                         "csv=p=0", a.out]))
    print("%s  %.1f s;  %s" % (a.out, dur, thumb))
    for e in exps:
        print("  ", e["model"], e["device"], e.get("ms_l"), e.get("ms_r"), e.get("ms"))


if __name__ == "__main__":
    main()
