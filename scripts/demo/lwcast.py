#!/usr/bin/env python3
"""Records a terminal session (e.g. a scripted lwchat run) to an asciicast v2 file: every piece of output with the time
it was printed, the way a screen recorder would see it. Runs on the Jetsons (Python 3.6+, standard library); render the
cast to MP4 on the workstation with lwrender.py --cast.

  python3 lwcast.py -o mistral_chat.cast [--cols 120 --rows 34] -- python3 lwchat.py mistral --script chat_mistral.txt
"""
import argparse
import codecs
import fcntl
import json
import os
import pty
import struct
import sys
import termios
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--cols", type=int, default=120)
    ap.add_argument("--rows", type=int, default=34)
    ap.add_argument("--title", default="")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    pid, fd = pty.fork()
    if pid == 0:
        os.environ["COLUMNS"], os.environ["LINES"] = str(a.cols), str(a.rows)
        os.execvp(cmd[0], cmd)
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", a.rows, a.cols, 0, 0))
    t0 = time.time()
    dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
    with open(a.out, "w") as f:
        f.write(json.dumps({"version": 2, "width": a.cols, "height": a.rows, "timestamp": int(t0),
                            "title": a.title}) + "\n")
        while True:
            try:
                b = os.read(fd, 4096)
            except OSError:
                break
            if not b:
                break
            s = dec.decode(b)
            if not s:
                continue
            sys.stdout.write(s)
            sys.stdout.flush()
            f.write(json.dumps([round(time.time() - t0, 4), "o", s], ensure_ascii=False) + "\n")
    os.waitpid(pid, 0)


if __name__ == "__main__":
    main()
