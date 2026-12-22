#!/usr/bin/env python3
"""Compare raw speed with llama-bench on the same file, one program at a time.

    python3 scripts/bench_dense.py target/release/brutal-llm model.gguf [...]

Reads 512 tokens and writes 128 without speculation. Median of 5, after one warm-up run.
"""
import json, re, statistics, subprocess, sys


def ours(exe, model, prompt, new):
    cmd = [exe, "bench", "-m", model, "-p", prompt, "-n", str(new), "--runs", "6", "--spec", "none"]
    err = subprocess.run(cmd, capture_output=True, text=True, check=True).stderr
    tokens = int(re.search(r"Prompt Eval : +(\d+) tok", err).group(1))
    runs = re.findall(r"TTFT: +[\d.]+ ms \(([\d.]+) T/s\) \| decode: +([\d.]+)", err)[1:]
    return tokens, statistics.median(float(a) for a, _ in runs), statistics.median(float(b) for _, b in runs)


for model in sys.argv[2:]:
    # " a" repeated is one token each in the tokenizers used here; the count is printed to be sure.
    tokens, read, _ = ours(sys.argv[1], model, " a" * 511, 2)
    _, _, write = ours(sys.argv[1], model, "Once", 128)
    out = subprocess.run(["llama-bench", "-m", model, "-p", "512", "-n", "128", "-r", "5", "-o", "json"], capture_output=True, text=True, check=True).stdout
    theirs = [statistics.median(r["samples_ts"]) for r in json.loads(out)]
    print(f"{model.split('/')[-1]:32} read {tokens}: {read:7.1f} vs {theirs[0]:7.1f} ({read / theirs[0] - 1:+.0%})   "
          f"write 128: {write:6.1f} vs {theirs[1]:6.1f} T/s ({write / theirs[1] - 1:+.0%})", flush=True)
