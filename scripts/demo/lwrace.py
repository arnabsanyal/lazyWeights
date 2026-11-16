#!/usr/bin/env python3
"""Side by side: llama.cpp (the paper's budget baseline, in its own format) and LazyWeights answer the same prompts on
a Jetson. The two cannot share the board without slowing each other down, so each runs alone, with every piece of text
timestamped as it is printed; then both are replayed next to each other in real time (lwreplay.py, which can replay the
saved JSON again later, e.g. at a larger terminal size for recording). Python 3.6+, standard library only.

  python3 lwrace.py smollm                                  # default prompts, greedy, <=1% point
  python3 lwrace.py phi3 --spec --prompts my_prompts.txt    # prompt-lookup speculation on both sides
  python3 lwrace.py mistral --max-new 32 --out mistral.json # Nano: llama.cpp runs Mistral from USB at ~20 s/token

llama.cpp side: llama-lookup, greedy (--spec-draft-n-max 0) or with its n-gram drafter (7), as in the paper's Table
III / IV runs; on the Orin with all layers on the GPU, on the Nano on the CPU (4 threads). LazyWeights side: lwchat's
runtime, the fixed-width twin (decode-unit stand-in) unless --coded; streamed coded Mistral on the Nano.
"""
import argparse
import codecs
import json
import os
import re
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lwchat  # noqa: E402
import lwreplay  # noqa: E402

PROMPTS = [
    "Explain in three sentences why memory bandwidth limits LLM inference on small devices.",
    "Rewrite this sentence so it sounds friendlier, keeping its meaning: \"Your request has been denied because "
    "the form was submitted after the deadline.\"",
]
END = {"chatml": "<|im_start|>assistant\n", "phi3": "<|assistant|>", "mistral": "[/INST]"}


def baseline_text(tmpl, user):
    """The same first turn as text for llama-lookup (which adds BOS where the model wants one). Phi-3: no newlines
    around the role tokens, as its Hugging Face template (lwchat.turn_ids) tokenizes."""
    if tmpl == "phi3":
        return "<|user|>%s<|end|><|assistant|>" % user
    return lwchat.turn_text(tmpl, user, True)


def run_llama(dev, P, user, max_new, spec):
    D = lwchat.DEVICES[dev]
    text = baseline_text(P["tmpl"], user)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(text)
    cmd = [D["lookup"], "-m", P["base_gguf"], "-f", f.name, "-n", str(max_new), "-c", str(P["ctx"]), "--temp", "0",
           "--top-k", "1", "--spec-draft-n-max", "7" if spec else "0"] + D["llama_args"]
    env = dict(os.environ, **D["llama_env"])
    err = tempfile.TemporaryFile()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, env=env)
    fd, buf, t0, chunks, started = p.stdout.fileno(), "", None, [], False
    dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
    while True:
        b = os.read(fd, 4096)
        if not b:
            break
        now = time.time()
        if t0 is None:
            t0 = now                       # the prompt echo: llama-lookup has loaded and starts the prompt pass
        s = dec.decode(b)
        if not started:
            buf += s
            k = buf.find(END[P["tmpl"]])
            if k < 0:
                continue
            s, started = buf[k + len(END[P["tmpl"]]):], True
            s = s.lstrip()
        if chunks == [] and s:
            s = s.lstrip()
        if s:
            chunks.append([round(now - t0, 4), s, 1])
    p.wait()
    os.unlink(f.name)
    err.seek(0)
    log = err.read().decode(errors="replace")
    st = {}
    m = re.search(r"decoded\s+(\d+) tokens in\s+([\d.]+) seconds", log)
    if m:
        st["new_tokens"], st["gen_s"] = int(m.group(1)), float(m.group(2))
    m = re.search(r"prompt eval time =\s+([\d.]+) ms /\s+(\d+) tokens", log)
    if m:
        st["prefill_s"], st["prompt_tokens"] = float(m.group(1)) / 1000, int(m.group(2))
    for k in ("n_drafted", "n_accept"):
        m = re.search(k + r"\s+=\s+(\d+)", log)
        if m:
            st[k] = int(m.group(1))
    # llama-lookup prints the end-of-turn token as text; lwchat's detokenizer hides control tokens
    for c in chunks:
        c[1] = re.sub(r"<\|end\|>|<\|endoftext\|>|<\|im_end\|>|</s>", "", c[1])
    # trailing newlines llama-lookup prints when it stops
    while chunks and not chunks[-1][1].strip():
        chunks.pop()
    if chunks:
        chunks[-1][1] = chunks[-1][1].rstrip()
    return {"chunks": chunks, "stats": st, "total_s": chunks[-1][0] if chunks else 0.0}


def run_ours(dev, P, rt, det, user, max_new):
    rt.reset()
    ids = lwchat.turn_ids(dev, P, user, True)
    det.reset()
    t0 = time.time()
    chunks, lead, st = [], True, None
    for x in rt.turn(ids, max_new):
        if x is None or isinstance(x, dict):
            st = x
            break
        s = det.feed(x)
        if lead:
            s = s.lstrip()
            lead = not s
        chunks.append([round(time.time() - t0, 4), s, len(x)])
    while chunks and not chunks[-1][1].strip():
        chunks.pop()
    if chunks:
        chunks[-1][1] = chunks[-1][1].rstrip()
    return {"chunks": chunks, "stats": st or {}, "total_s": chunks[-1][0] if chunks else 0.0}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model", choices=sorted(lwchat.MODELS))
    ap.add_argument("--point", default="1", choices=["1", "3.5"])
    ap.add_argument("--spec", action="store_true", help="speculation on both sides (each with its own drafter)")
    ap.add_argument("--coded", action="store_true", help="LazyWeights side runs the coded bundle (software decode)")
    ap.add_argument("--prompts", help="file, one prompt per line (default: two built-in prompts)")
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--out", help="save the timed runs (JSON) for lwreplay.py")
    ap.add_argument("--no-replay", action="store_true")
    ap.add_argument("--device", choices=sorted(lwchat.DEVICES), default=None)
    a = ap.parse_args()
    dev = a.device or lwchat.device()
    D = lwchat.DEVICES[dev]
    P = lwchat.point(a.model, a.point, dev, a.coded)
    prompts = [l.strip() for l in open(a.prompts)] if a.prompts else PROMPTS
    prompts = [p for p in prompts if p]
    mode = "prompt-lookup speculation" if a.spec else "greedy"
    race = {"device": D["label"], "model": P["name"], "point": a.point, "mode": mode,
            "left": {"title": "llama.cpp  %s" % P["base_name"], "bw": P["base_bw"], "sub": D["llama"]},
            "right": {"title": "LazyWeights", "bw": P["bw"], "sub": P["variant"]}, "runs": []}
    print("recording on the %s: %s, %s%% budget, %s; each side runs alone" % (D["label"], P["name"], a.point, mode))
    # llama.cpp first, then our runtime: the two models are never in memory together (4 GB Nano; Mistral on the Orin)
    L = []
    run_llama(dev, P, "Hi", 4, a.spec)   # untimed warm-up (file cache)
    for i, u in enumerate(prompts):
        print("  llama.cpp   [%d/%d] ..." % (i + 1, len(prompts)), end="", flush=True)
        L.append(run_llama(dev, P, u, a.max_new, a.spec))
        print(" %.1f s" % L[-1]["total_s"])
    rt = lwchat.Runtime(dev, P, a.spec)
    det = lwchat.Detok(a.model)
    try:
        run_ours(dev, P, rt, det, "Hi", 4)   # untimed warm-up (first-use kernel setup, CUDA graph capture)
        for i, u in enumerate(prompts):
            print("  LazyWeights [%d/%d] ..." % (i + 1, len(prompts)), end="", flush=True)
            R = run_ours(dev, P, rt, det, u, a.max_new)
            print(" %.1f s" % R["total_s"])
            race["runs"].append({"user": u, "left": L[i], "right": R})
    finally:
        rt.close()
    out = a.out or "race_%s_%s_%s%s.json" % (dev, a.model, a.point, "_spec" if a.spec else "")
    with open(out, "w") as f:
        json.dump(race, f, indent=1, ensure_ascii=False)
    print("saved %s  (replay: python3 lwreplay.py %s)" % (out, out))
    if not a.no_replay:
        input("press Enter to replay side by side ")
        lwreplay.replay(race)


if __name__ == "__main__":
    main()
