"""Token tables for the Jetson chat demo: one JSON per model (tokenizer kind, token strings, token types), read from the
model's GGUF with llama.cpp's gguf-py. The Jetsons have no Python tokenizer: lwchat.py tokenizes with llama.cpp's
llama-tokenize and turns ids back into text with these tables.

  .venv/bin/python scripts/demo/make_vocab.py OUT_DIR
"""
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from lazyweights.paths import LLAMA  # noqa: E402
sys.path.insert(1, os.path.join(LLAMA, "gguf-py"))
import gguf  # noqa: E402

from lazyweights.paths import MODELS as NAS  # noqa: E402
GGUF = {
    "phi3": "phi3-mini-4k-instruct/gguf/kq/IQ4_XS_g1_lam0_c1.25.gguf",
    "mistral": "mistral-7b-instruct-v0.2/gguf/kq/IQ4_XS_g1_lam0.gguf",
    "smollm": "smollm-1-7b-instruct/gguf/kq/IQ4_XS_g1_lam0.gguf",
}


def main(out):
    os.makedirs(out, exist_ok=True)
    for m, f in GGUF.items():
        r = gguf.GGUFReader(os.path.join(NAS, f))
        g = lambda k: r.fields[k].contents()  # noqa: E731
        d = {"model": g("tokenizer.ggml.model"), "tokens": g("tokenizer.ggml.tokens"),
             "types": [int(t) for t in g("tokenizer.ggml.token_type")]}
        with open(os.path.join(out, "vocab_%s.json" % m), "w") as fh:
            json.dump(d, fh, ensure_ascii=False)
        print(m, d["model"], len(d["tokens"]))


if __name__ == "__main__":
    main(sys.argv[1])
