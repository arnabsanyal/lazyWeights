#!/usr/bin/env python3
"""LazyWeights chat demo on a Jetson (Orin Nano Super or Nano), over SSH. Python 3.6+, standard library only.

Talks to `llmrt_chat <bundle> chat` (kernels/llmrt.cu `chat`: KV cache kept across turns, reply streamed per forward
pass), tokenizes with llama.cpp's llama-tokenize on the model's GGUF and detokenizes with vocab_<model>.json
(scripts/demo/make_vocab.py).

  python3 lwchat.py smollm                 # SmolLM <=1%, fixed-width twin, greedy
  python3 lwchat.py phi3 --point 3.5 --spec  # Phi-3 <=3.5%, prompt-lookup speculation
  python3 lwchat.py mistral --script prompts.txt --log run.jsonl   # typed from a file, timings logged

What runs: by default the fixed-width twin of each point (the same codes stored at the GGUF's width, no decode), which
is how the paper times the decode unit ("+ unit, at the measured twin time"). --coded runs the Huffman-coded bundle with
software decode on the GPU instead (slower: the unit is what makes coded weights fast). On the Nano, Mistral-7B does not
fit in memory and always runs coded, streamed from the USB drive at a 2560 MB resident budget, as in Table IV.
Commands while chatting: /clear, /exit.
"""
import argparse
import codecs
import json
import os
import select
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
H = os.path.expanduser

# operating points (paper Table III): our bundle / GGUF and the llama.cpp budget baseline with its b/w
MODELS = {
    "smollm": {"name": "SmolLM-1.7B-Instruct", "tmpl": "chatml", "points": {
        "1": ("smollm_kq_Q5_K_M_g1_lam0", 5.162, "cmp_Q5_K_M_no", "Q5_K_M", 5.721),
        "3.5": ("smollm_kq_IQ4_XS_g1_lam0", 3.934, "cmp_IQ4_XS_im", "IQ4_XS + imatrix", 4.388)}},
    "phi3": {"name": "Phi-3-mini-4k-instruct", "tmpl": "phi3", "points": {
        "1": ("phi3_kq_IQ4_XS_g0_lam0_c1.25", 4.046, "cmp_IQ4_XS_im", "IQ4_XS + imatrix", 4.311),
        "3.5": ("phi3_kq_IQ4_XS_g1_lam0_c1.25", 3.649, "cmp_Q3_K_M_im", "Q3_K_M + imatrix", 4.108)}},
    "mistral": {"name": "Mistral-7B-Instruct-v0.2", "tmpl": "mistral", "points": {
        "1": ("mistral_kq_IQ4_XS_g1_lam0", 3.886, "cmp_Q5_K_M_no", "Q5_K_M", 5.668),
        "3.5": ("mistral_kq_IQ4_XS_g1_lam0_c1.5", 3.422, "cmp_IQ3_M_im", "IQ3_M + imatrix", 3.628)}},
}

# Paths as on our two boards (binaries, model dirs, llama.cpp builds): edit them for yours.
DEVICES = {
    "orin": {"label": "Jetson Orin Nano Super (8 GB, MAXN_SUPER)", "data": H("~/lw_data"),
             "llmrt": H("~/lw/demo/llmrt_chat"), "env": {"LLMRT_GRAPHS": "1"},
             "tok": H("~/lw/demo/build-tok/bin/llama-tokenize"),
             "lookup": H("~/lw/llama.cpp/build/bin/llama-lookup"), "llama_args": ["-ngl", "99"],
             "llama_env": {"LD_LIBRARY_PATH": H("~/mm/root/envs/lcpp/lib")}, "ctx": 2048, "llama": "llama.cpp (CUDA)",
             "prompt_chunk": (8, 0)},   # prompt in 8-token passes
    "nano": {"label": "Jetson Nano (4 GB, MAXN)", "data": "/mnt/usb/demo",
             "llmrt": H("~/ecw/demo/llmrt_chat"), "env": {},
             "tok": H("~/ecw/demo/llama-tokenize"),
             "lookup": H("~/ecw/spec/llama-lookup-cpu"), "llama_args": ["-t", "4"], "llama_env": {}, "ctx": 1024,
             "llama": "llama.cpp (CPU, 4 threads)",
             "prompt_chunk": (8, 40)},   # 8-token passes only up to 40 tokens: a one-pass prompt costs 2.6-7 s flat
}

C = {"dim": "\033[2m", "b": "\033[1m", "blue": "\033[38;5;33m", "green": "\033[38;5;71m", "amber": "\033[38;5;214m",
     "off": "\033[0m"}


def device():
    try:
        with open("/proc/device-tree/model") as f:
            m = f.read()
    except OSError:
        m = ""
    return "orin" if "Orin" in m else "nano"


def point(model, pt, dev, coded=False):
    """Paths and labels for one operating point on one device."""
    M = MODELS[model]
    b, bw, base, base_name, base_bw = M["points"][pt]
    D = DEVICES[dev]
    stream = dev == "nano" and model == "mistral"
    if stream:
        variant, vlabel = "_ilc", "Huffman-coded, software decode on the GPU, streamed from USB (2560 MB resident)"
    elif coded:
        variant, vlabel = "", "Huffman-coded bundle, software decode on the GPU"
    else:
        variant, vlabel = "_pk", "fixed-width twin: the paper's stand-in for the decode unit"
    return {"model": model, "name": M["name"], "tmpl": M["tmpl"], "pt": pt, "bw": bw,
            "bundle": os.path.join(D["data"], "rt", b + variant),
            "gguf": os.path.join(D["data"], "gguf", model, "kq_%s.gguf" % b.split("_kq_")[1]),
            "base_gguf": os.path.join(D["data"], "gguf", model, base + ".gguf"),
            "base_name": base_name, "base_bw": base_bw, "variant": vlabel, "stream": stream,
            "ctx": 512 if stream else D["ctx"]}


# ---- chat templates (checked token for token against each model's Hugging Face chat template) ----
PHI3_USER, PHI3_END, PHI3_ASSISTANT = 32010, 32007, 32001
END_OF_TURN = {"phi3": PHI3_END, "chatml": 2, "mistral": 2}   # <|end|>, <|im_end|>, </s>


def turn_text(tmpl, user, first):
    """Text appended to the conversation for one user turn, up to where the model starts its reply. The model's
    end-of-turn token (the runtime keeps it as the first token of the next turn) closes its previous reply."""
    if tmpl == "chatml":
        return ("" if first else "\n") + "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n" % user
    if tmpl == "mistral":
        return "[INST] %s [/INST]" % user
    raise ValueError(tmpl)


def turn_ids(dev, P, user, first):
    """Token ids for one user turn. Phi-3's Hugging Face tokenizer strips the newline after its role tokens and adds
    no BOS (as in the paper's prompts), so its special ids are placed around the tokenized message."""
    if P["tmpl"] == "phi3":
        return [PHI3_USER] + tokenize(dev, P["gguf"], user, bos=False) + [PHI3_END, PHI3_ASSISTANT]
    return tokenize(dev, P["gguf"], turn_text(P["tmpl"], user, first), bos=first)


def tokenize(dev, gguf, text, bos):
    D = DEVICES[dev]
    cmd = [D["tok"], "-m", gguf, "--stdin", "--ids", "--log-disable"] + ([] if bos else ["--no-bos"])
    r = subprocess.run(cmd, input=text.encode(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True)
    return json.loads(r.stdout.decode().strip().splitlines()[-1])


class Detok:
    """Token ids -> text, incrementally (UTF-8 sequences split across tokens are held back)."""

    def __init__(self, model):
        with open(os.path.join(HERE, "vocab_%s.json" % model)) as f:
            v = json.load(f)
        self.kind, self.tok, self.typ = v["model"], v["tokens"], v["types"]
        if self.kind == "gpt2":   # byte-level BPE: printable stand-ins for the 256 byte values
            bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + \
                list(range(ord("\xae"), ord("\xff") + 1))
            cs, n = bs[:], 0
            for b in range(256):
                if b not in bs:
                    bs.append(b)
                    cs.append(256 + n)
                    n += 1
            self.byte = {chr(c): b for b, c in zip(bs, cs)}
        self.reset()

    def reset(self):
        self.dec = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def piece(self, i):
        t, ty = self.tok[i], self.typ[i]
        if ty == 3:                                   # control (<|im_end|>, </s>, <|end|>, ...): not shown
            return b""
        if self.kind == "gpt2":
            return bytes(self.byte.get(c, 32) for c in t)
        if ty == 6 and t.startswith("<0x"):           # SentencePiece byte fallback
            return bytes([int(t[3:5], 16)])
        return t.replace("▁", " ").encode()

    def feed(self, ids):
        return self.dec.decode(b"".join(self.piece(i) for i in ids))


class Runtime:
    """llmrt_chat <bundle> chat, kept running; one conversation."""

    def __init__(self, dev, P, spec):
        D = DEVICES[dev]
        args = [D["llmrt"], P["bundle"], "chat", "--ctx", str(P["ctx"]), "--draft", "7" if spec else "0",
                "--ngram", "3", "--drafter", "lookup"]
        # prompt in 8-token passes (decode / verify kernels): on the Orin 1.5-2.2x faster than one pass; a streamed model
        # re-reads its streamed weights every pass, so it takes the prompt in one
        args += ["--prompt-chunk", "0" if P["stream"] else str(D["prompt_chunk"][0]),
                 "--prompt-chunk-max", str(D["prompt_chunk"][1])]
        if P["stream"]:
            args += ["--budget-mb", "2560"]
        env = dict(os.environ, **D["env"])
        self.err = open("/tmp/lwchat_%s.err" % P["model"], "w")
        self.p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, env=env)
        self.fd = self.p.stdout.fileno()
        self.buf = ""
        line = self.readline()
        if not line.startswith("READY"):
            raise RuntimeError("runtime did not start: %r (see /tmp/lwchat_%s.err)" % (line, P["model"]))
        self.ready = dict(kv.split("=") for kv in line.split()[1:])

    def _read(self):
        r, _, _ = select.select([self.fd], [], [], 600)
        b = os.read(self.fd, 65536) if r else b""
        if not b:
            raise RuntimeError("runtime exited (see its .err file in /tmp)")
        self.buf += b.decode()

    def readline(self):
        while "\n" not in self.buf:
            self._read()
        line, self.buf = self.buf.split("\n", 1)
        return line

    def send(self, line):
        self.p.stdin.write((line + "\n").encode())
        self.p.stdin.flush()

    def reset(self):
        self.send("RESET")
        while self.readline() != "OK":
            pass

    def turn(self, ids, max_new):
        """Yields lists of new token ids as they arrive, then a dict of STATS (or None if the context is full)."""
        self.send(" ".join(map(str, [max_new] + ids)))
        while True:
            if "\n" in self.buf:
                head, rest = self.buf.split("\n", 1)
                if head == "FULL":
                    self.buf = rest
                    yield None
                    return
                if head.strip():
                    yield [int(x) for x in head.split()]
                while "\n" not in rest:
                    self.buf = rest
                    self._read()
                    rest = self.buf
                st, self.buf = rest.split("\n", 1)
                yield {k: float(v) for k, v in (kv.split("=") for kv in st.split()[1:])}
                return
            done, keep = self.buf.rsplit(" ", 1) if " " in self.buf else ("", self.buf)
            if done.strip():
                self.buf = keep
                yield [int(x) for x in done.split()]
            self._read()

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


def stats_line(st, spec):
    gen_tok = max(1, st["new_tokens"] - 1)          # the first token comes with the prompt pass
    s = "[ Prompt: %.1f t/s | Generation: %.1f t/s | %.1f ms/token" % (
        st["prompt_tokens"] / max(st["prefill_s"], 1e-9), gen_tok / max(st["gen_s"], 1e-9),
        1000 * st["gen_s"] / gen_tok)
    if spec and st["passes"]:
        s += " | %.2f tokens/pass" % (gen_tok / st["passes"])
    return s + " ]"


def banner(dev, P, spec, rt):
    D = DEVICES[dev]
    print("%s%sLazyWeights%s  %s, %s%% perplexity budget, %.3f bits/weight (llama.cpp baseline: %s, %.3f)" % (
        C["b"], C["blue"], C["off"], P["name"], "≤" + P["pt"], P["bw"], P["base_name"], P["base_bw"]))
    print("%s%s | %s | %s | loaded in %.1f s%s" % (
        C["dim"], D["label"], P["variant"], "prompt-lookup speculation" if spec else "greedy",
        float(rt.ready.get("load_s", 0)), C["off"]))
    print("%s/clear starts over, /exit quits%s\n" % (C["dim"], C["off"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model", choices=sorted(MODELS))
    ap.add_argument("--point", default="1", choices=["1", "3.5"], help="perplexity budget, %% (default 1)")
    ap.add_argument("--spec", action="store_true", help="prompt-lookup speculation (same output as greedy)")
    ap.add_argument("--coded", action="store_true", help="run the Huffman-coded bundle (software decode)")
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--script", help="file of user messages, one per line, typed out in turn")
    ap.add_argument("--type-delay", type=float, default=0.025, help="seconds per character in --script mode")
    ap.add_argument("--log", help="append per-turn timings (JSON lines)")
    ap.add_argument("--device", choices=sorted(DEVICES), default=None)
    a = ap.parse_args()
    dev = a.device or device()
    P = point(a.model, a.point, dev, a.coded)
    det = Detok(a.model)
    print("%sloading %s ...%s" % (C["dim"], os.path.basename(P["bundle"]), C["off"]), flush=True)
    rt = Runtime(dev, P, a.spec)
    sys.stdout.write("\033[1A\033[2K")
    banner(dev, P, a.spec, rt)
    log = open(a.log, "a") if a.log else None
    script = open(a.script).read().splitlines() if a.script else None
    first, last_id = True, None
    try:
        while True:
            sys.stdout.write("%s%syou ›%s " % (C["b"], C["green"], C["off"]))
            sys.stdout.flush()
            if script is not None:
                if not script:
                    print()
                    break
                user = script.pop(0)
                time.sleep(0.6)
                for ch in user:
                    sys.stdout.write(ch)
                    sys.stdout.flush()
                    time.sleep(a.type_delay)
                time.sleep(0.4)
                print()
            else:
                try:
                    user = input()
                except EOFError:
                    print()
                    break
            user = user.strip()
            if not user:
                continue
            if user == "/exit":
                break
            if user == "/clear":
                rt.reset()
                first = True
                print("%s(conversation cleared)%s\n" % (C["dim"], C["off"]))
                continue
            for attempt in (0, 1):
                ids = turn_ids(dev, P, user, first)
                if not first and last_id != END_OF_TURN[P["tmpl"]]:   # previous reply was cut off at --max-new
                    ids = [END_OF_TURN[P["tmpl"]]] + ids
                sys.stdout.write("%s%s%s ›%s " % (C["b"], C["blue"], P["name"].split("-")[0], C["off"]))
                sys.stdout.flush()
                det.reset()
                t0 = time.time()
                chunks, lead, st = [], True, None
                for x in rt.turn(ids, a.max_new):
                    if x is None or isinstance(x, dict):
                        st = x
                        break
                    last_id = x[-1]
                    s = det.feed(x)
                    if lead:
                        s = s.lstrip()
                        lead = not s
                    if s:
                        sys.stdout.write(s)
                        sys.stdout.flush()
                        chunks.append([round(time.time() - t0, 4), s])
                if st is not None:
                    break
                print("%s(context full: starting a new conversation)%s" % (C["dim"], C["off"]))
                rt.reset()
                first = True
            first = False
            print("\n%s%s%s\n" % (C["dim"], stats_line(st, a.spec), C["off"]))
            if log:
                log.write(json.dumps({"runtime": "lazyweights", "model": a.model, "point": a.point, "spec": a.spec,
                                      "device": dev, "variant": P["variant"], "user": user, "chunks": chunks,
                                      "stats": st}) + "\n")
                log.flush()
    except KeyboardInterrupt:
        print()
    finally:
        rt.close()


if __name__ == "__main__":
    main()
