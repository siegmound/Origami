"""Greedy local generation from a self-contained, trusted OQ6 archive."""
from pathlib import Path
import argparse

from runtime6 import open_model, read_index


def generate(path, prompt, steps):
    model = open_model(path)
    eos = read_index(path)["config"]["eos_token_id"]
    text = model.tokenizer.encode(prompt, add_special_tokens=False).ids
    if not text or steps <= 0 or len(text)+steps > 1024:
        raise ValueError("Use a nonempty prompt, with prompt and generation up to 1024 tokens")
    kv = model.new_kv(len(text)+steps)
    for i, t in enumerate(text):
        out = model.step(t, i, kv)
    tokens = []
    for i in range(steps):
        token = int(out.argmax())
        if token == eos:
            break
        tokens.append(token)
        if i+1 < steps:
            out = model.step(token, len(text)+i, kv)
    return model.tokenizer.decode(tokens)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("prompt")
    p.add_argument("--tokens", type=int, default=24)
    args = p.parse_args()
    print(generate(args.archive, args.prompt, args.tokens))
