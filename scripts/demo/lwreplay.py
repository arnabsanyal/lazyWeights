#!/usr/bin/env python3
"""Replays a race recorded by lwrace.py: llama.cpp on the left, LazyWeights on the right, each piece of text appearing
at the moment it was printed on the Jetson. Runs anywhere (Python 3.6+, standard library), so a recording made over SSH
can be replayed on the workstation at any terminal size.

  python3 lwreplay.py race_orin_smollm_1.json [--speed 1.0] [--only N]
"""
import argparse
import json
import re
import shutil
import sys
import time
import unicodedata

C = {"dim": "\033[2m", "b": "\033[1m", "blue": "\033[38;5;33m", "green": "\033[38;5;71m", "amber": "\033[38;5;214m",
     "grey": "\033[38;5;245m", "off": "\033[0m"}


def width(s):
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


def wrap(text, w):
    """Lines of at most w columns; words are kept whole where they fit."""
    out = []
    for para in text.split("\n"):
        line = ""
        for word in para.split(" "):
            cand = word if not line else line + " " + word
            if width(cand) <= w:
                line = cand
                continue
            if line:
                out.append(line)
            while width(word) > w:
                out.append(word[:w])
                word = word[w:]
            line = word
        out.append(line)
    return out


def pad(s, w):
    return s + " " * max(0, w - width(_strip(s)))


def side_state(run, t):
    text, n = "", 0
    for ts, s, k in run["chunks"]:
        if ts > t:
            break
        text += s
        n += k
    return text, n, t >= run["total_s"]


def footer(run, t, done, ours):
    st = run["stats"]
    if not done:
        return "%s%5.1f s%s" % (C["grey"], t, C["off"])
    n = st.get("new_tokens") or 0
    g = st.get("gen_s") or 0
    if ours:   # lwchat convention: the first token comes with the prompt pass
        per = 1000 * g / max(1, n - 1)
    else:      # llama-lookup: decoded N tokens in gen_s
        per = 1000 * g / max(1, n)
    rate = "%.2f s/token" % (per / 1000) if per >= 1000 else "%.1f ms/token" % per
    return "%s✓ %.1f s%s  %s%d tokens, %s%s" % (C["b"], run["total_s"], C["off"], C["grey"], n, rate, C["off"])


def frame(race, r, t, cols, rows):
    w = (cols - 3) // 2
    L, R = race["runs"][r]["left"], race["runs"][r]["right"]
    lt, _, ld = side_state(L, t)
    rt, _, rd = side_state(R, t)
    head = [
        "%s%s%s  %s, ≤%s%% budget, %s" % (C["b"], race["device"], C["off"], race["model"], race["point"],
                                             race["mode"]),
    ]
    user = wrap(race["runs"][r]["user"], cols - 6)
    if len(user) > 4:
        user = user[:4]
        user[-1] = user[-1][:cols - 7] + "…"
    head += ["%syou ›%s %s" % (C["green"] + C["b"], C["off"], user[0])] + ["      " + u for u in user[1:]] + [""]
    heads = []
    for side, col in (("left", C["amber"]), ("right", C["blue"])):
        h = race[side]
        heads.append(["%s%s%s%s  %.3f b/w" % (C["b"], col, h["title"], C["off"], h["bw"])] +
                     ["%s%s%s" % (C["grey"], x, C["off"]) for x in wrap(h["sub"], w)[:2]])
    body_rows = rows - len(head) - 4 - max(len(heads[0]), len(heads[1]))
    lw, rw = wrap(lt, w), wrap(rt, w)
    lw, rw = lw[-body_rows:], rw[-body_rows:]
    out = head[:]
    nh = max(len(heads[0]), len(heads[1]))
    for i in range(nh):
        a = heads[0][i] if i < len(heads[0]) else ""
        b = heads[1][i] if i < len(heads[1]) else ""
        out.append(pad(a, w) + " │ " + b)
    out += [" " * w + " │"]
    for i in range(body_rows):
        a = lw[i] if i < len(lw) else ""
        b = rw[i] if i < len(rw) else ""
        out.append(pad(a, w) + " │ " + b)
    fl, fr = footer(L, t, ld, False), footer(R, t, rd, True)
    out.append(" " * w + " │")
    out.append(pad(fl, w) + " │ " + fr)
    return out, ld and rd


def _strip(s):
    return re.sub(r"\033\[[0-9;]*m", "", s)


def replay(race, speed=1.0, only=None):
    cols, rows = shutil.get_terminal_size((160, 40))
    runs = range(len(race["runs"])) if only is None else [only]
    sys.stdout.write("\033[?25l")
    try:
        for r in runs:
            t0 = time.time()
            while True:
                t = (time.time() - t0) * speed
                out, done = frame(race, r, t, cols, rows)
                sys.stdout.write("\033[H\033[2J" + "\n".join(out[:rows - 1]))
                sys.stdout.flush()
                if done:
                    break
                time.sleep(0.03)
            note = "%sEach side ran alone on the board; replayed together %s.%s" % (
                C["dim"], "in real time" if speed == 1 else "at %gx speed" % speed, C["off"])
            sys.stdout.write("\n" + note)
            sys.stdout.flush()
            if r != list(runs)[-1]:
                time.sleep(4)
        sys.stdout.write("\n")
    finally:
        sys.stdout.write("\033[?25h")
        sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("race")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = real time)")
    ap.add_argument("--only", type=int, help="replay only prompt N (0-based)")
    a = ap.parse_args()
    with open(a.race) as f:
        replay(json.load(f), a.speed, a.only)


if __name__ == "__main__":
    main()
