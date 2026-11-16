#!/usr/bin/env python3
"""Renders a race recorded by lwrace.py to an MP4: the same frames lwreplay.py draws in a terminal (header banner, the
two columns, the "each side ran alone" caption), at the timing recorded on the Jetson. Needs Pillow and ffmpeg.

  python3 lwrender.py race_orin_phi3_1_spec.json [-o out.mp4] [--speed 1] [--cols 150 --rows 40] [--fps 30]

With --cast it renders a terminal session recorded by lwcast.py instead (a scripted lwchat run), with an optional
--caption line under it; at --speed other than 1 the caption says so.
"""
import argparse
import os
import re
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lwreplay  # noqa: E402

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
BG, FG = (24, 24, 27), (228, 228, 231)
X256 = {33: (0, 135, 255), 71: (95, 175, 95), 214: (255, 175, 0), 245: (138, 138, 138)}
SGR = re.compile(r"\033\[([0-9;]*)m")


def spans(line):
    """[(text, colour, bold)] for one line with the SGR codes lwreplay uses."""
    out, col, bold, dim, k = [], None, False, False, 0
    for m in SGR.finditer(line):
        if m.start() > k:
            out.append((line[k:m.start()], col, bold, dim))
        p = [int(x) for x in m.group(1).split(";") if x] or [0]
        if p == [0]:
            col, bold, dim = None, False, False
        elif p == [1]:
            bold = True
        elif p == [2]:
            dim = True
        elif p[:2] == [38, 5]:
            col = X256.get(p[2])
        k = m.end()
    out.append((line[k:], col, bold, dim))
    res = []
    for s, c, b, d in out:
        c = c or FG
        if d:
            c = tuple(int(0.55 * v + 0.45 * w) for v, w in zip(c, BG))
        res.append((s, c, b))
    return res


class Term:
    """Just enough of a terminal for lwchat's output: text, CR/LF, backspace, SGR colours, cursor up, erase line."""
    CSI = re.compile(r"\033\[([0-9;?]*)([A-Za-z])")

    def __init__(self, cols, rows):
        self.cols, self.rows = cols, rows
        self.lines = [[]]
        self.x, self.y = 0, 0
        self.sty = ""

    def _put(self, ch):
        if self.x >= self.cols:   # soft wrap, at the last space when the line ends mid-word
            line = self.lines[self.y]
            sp = max((i for i, c in enumerate(line) if c[0] == " "), default=-1)
            carry = line[sp + 1:] if ch != " " and sp > self.cols // 2 else []
            if carry:
                del line[sp + 1:]
            self.x = 0
            self._lf()
            self.lines[self.y][:0] = carry
            self.x = len(carry)
            if ch == " " and not carry:
                return
        line = self.lines[self.y]
        while len(line) < self.x:
            line.append((" ", ""))
        cell = (ch, self.sty)
        if self.x < len(line):
            line[self.x] = cell
        else:
            line.append(cell)
        self.x += 1

    def _lf(self):
        self.y += 1
        if self.y == len(self.lines):
            self.lines.append([])

    def feed(self, s):
        k = 0
        while k < len(s):
            m = self.CSI.match(s, k)
            if m:
                arg, op = m.group(1), m.group(2)
                n = int(arg) if arg.isdigit() else 1
                if op == "m":
                    self.sty = "" if arg in ("", "0") else self.sty + "\033[" + arg + "m"
                elif op == "A":
                    self.y = max(0, self.y - n)
                elif op == "K":
                    line = self.lines[self.y]
                    if arg == "2":
                        self.lines[self.y] = []
                    else:
                        del line[self.x:]
                k = m.end()
                continue
            c = s[k]
            if c == "\n":
                self._lf()
            elif c == "\r":
                self.x = 0
            elif c == "\b":
                self.x = max(0, self.x - 1)
            elif c >= " ":
                self._put(c)
            k += 1

    def screen(self):
        """The last `rows` lines as strings with SGR codes, as lwreplay's frames are."""
        out = []
        for line in self.lines[max(0, len(self.lines) - self.rows):]:
            t, cur = "", None
            for ch, st in line:
                if st != cur:
                    t += "\033[0m" + st
                    cur = st
                t += ch
            out.append(t + "\033[0m")
        return out


class Painter:
    def __init__(self, cols, rows, W, H):
        size = 40
        while True:
            f = ImageFont.truetype(FONT, size)
            cw = f.getlength("M")
            asc, desc = f.getmetrics()
            lh = int((asc + desc) * 1.08)
            if cw * cols <= W - 64 and lh * rows <= H - 48:
                break
            size -= 1
        self.f, self.fb = f, ImageFont.truetype(FONT_B, size)
        self.cw, self.lh, self.W, self.H = cw, lh, W, H
        self.x0 = int((W - cw * cols) / 2)
        self.y0 = int((H - lh * rows) / 2)

    def paint(self, lines):
        im = Image.new("RGB", (self.W, self.H), BG)
        d = ImageDraw.Draw(im)
        for i, line in enumerate(lines):
            x = self.x0
            y = self.y0 + i * self.lh
            for s, c, b in spans(line):
                if s:
                    d.text((x, y), s, font=self.fb if b else self.f, fill=c)
                    x += self.cw * lwreplay.width(s)
        return im.tobytes()


def render_cast(a, ff, W, H):
    import json
    with open(a.race) as f:
        head = json.loads(f.readline())
        events = [json.loads(l) for l in f if l.strip()]
    cols, rows = head["width"], head["height"]
    term = Term(cols, rows)
    cap = a.caption
    if a.speed != 1:
        cap = (cap + "  " if cap else "") + "(played at %gx speed)" % a.speed
    P = Painter(cols, rows + (2 if cap else 0), W, H)
    tail = ["", lwreplay.C["dim"] + cap + lwreplay.C["off"]] if cap else []
    end = events[-1][0] / a.speed + a.hold if events else a.hold
    i, n, last, img = 0, 0, None, None
    while n / a.fps <= end:
        t = n / a.fps * a.speed
        while i < len(events) and events[i][0] <= t:
            term.feed(events[i][2])
            i += 1
        scr = term.screen()
        lines = scr + [""] * (rows - len(scr)) + tail
        if lines != last:
            img, last = P.paint(lines), lines
        ff.stdin.write(img)
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("race")
    ap.add_argument("-o", "--out")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--cols", type=int, default=150)
    ap.add_argument("--rows", type=int, default=40)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--hold", type=float, default=4.0, help="seconds to hold each finished prompt")
    ap.add_argument("--only", type=int)
    ap.add_argument("--cast", action="store_true", help="the input is an asciicast from lwcast.py")
    ap.add_argument("--caption", default="", help="--cast: a line shown under the terminal")
    a = ap.parse_args()
    import json
    W, H = (int(v) for v in a.size.split("x"))
    out = a.out or os.path.splitext(a.race)[0] + ".mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                           "%dx%d" % (W, H), "-r", str(a.fps), "-i", "-", "-c:v", "libx264", "-preset", "slow",
                           "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    if a.cast:
        n = render_cast(a, ff, W, H)
        ff.stdin.close()
        ff.wait()
        print("%s  %.1f s, %d frames" % (out, n / a.fps, n))
        return
    race = json.load(open(a.race))
    P = Painter(a.cols, a.rows, W, H)
    note = "%sEach side ran alone on the board; replayed together %s.%s" % (
        lwreplay.C["dim"], "in real time" if a.speed == 1 else "at %gx speed" % a.speed, lwreplay.C["off"])
    runs = range(len(race["runs"])) if a.only is None else [a.only]
    last, img, n = None, None, 0
    for r in runs:
        i = 0
        while True:
            t = i / a.fps * a.speed
            lines, done = lwreplay.frame(race, r, t, a.cols, a.rows)
            lines = lines[:a.rows - 1] + [note]
            if lines != last:
                img, last = P.paint(lines), lines
            ff.stdin.write(img)
            n += 1
            i += 1
            if done:
                break
        for _ in range(int(a.hold * a.fps)):
            ff.stdin.write(img)
            n += 1
    ff.stdin.close()
    ff.wait()
    print("%s  %.1f s, %d frames" % (out, n / a.fps, n))


if __name__ == "__main__":
    main()
