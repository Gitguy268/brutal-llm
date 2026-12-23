#!/usr/bin/env python3
"""Compare brutal-llm with llama.cpp on the same token ids: top-5 and greedy text.

    python3 scripts/compare_llama.py target/release/brutal-llm model.gguf [--backend cpu]

Needs `llama-server` on PATH. Standard library only.
"""
import json, re, socket, subprocess, sys, time, urllib.request

with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    PORT = s.getsockname()[1]
CODE = "def fibonacci(n):\n    if n < 2:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n\n"
PROMPTS = [
    "The capital of France is",
    "Write a haiku about the sea.\n",
    CODE + "# Iterative version\ndef fibonacci_iter(n):\n",
    "Water boils at 100 degrees Celsius at sea level. At higher altitudes the pressure is lower, so " * 12,
]


def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=300))


def main():
    exe, model, extra = sys.argv[1], sys.argv[2], sys.argv[3:]
    # CPU against CPU: both round activations to 8 bits there, which the GPU does not.
    device = ["--device", "none"] if "cpu" in extra else ["-ngl", "99"]
    server = subprocess.Popen(["llama-server", "-m", model, "--port", str(PORT), "-c", "2048", *device],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(240):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1)
                break
            except OSError:
                time.sleep(0.5)
        refs = []
        for prompt in PROMPTS:
            ids = post("/tokenize", {"content": prompt, "add_special": True})["tokens"]
            ref = post("/completion", {"prompt": ids, "n_predict": 96, "temperature": 0, "n_probs": 5, "return_tokens": True,
                                       "cache_prompt": False})
            refs.append((ids, ref))
    finally:
        server.terminate()
        server.wait()
    # The server is gone by now: a large model fits in memory only once.
    same5 = same_text = 0
    for ids, ref in refs:
        want = [t["id"] for t in ref["completion_probabilities"][0]["top_logprobs"]]
        csv = ",".join(map(str, ids))
        out = subprocess.run([exe, "logits", "-m", model, "--tokens", csv, *extra], capture_output=True, text=True, check=True).stdout
        got = [int(x) for x in re.findall(r"id=(\d+)", out)][:5]
        text = subprocess.run([exe, "run", "-m", model, "--tokens", csv, "-n", "96", *extra], capture_output=True, text=True, check=True).stdout
        n = next((i for i, (a, b) in enumerate(zip(text, ref["content"])) if a != b), min(len(text), len(ref["content"])))
        same = text.strip() == ref["content"].strip()
        # How sure llama.cpp was at the token where the texts part (0 = a tie).
        seen, gap = 0, 0.0
        for t in ref["completion_probabilities"]:
            seen += len(bytes(t["bytes"]).decode("utf-8", "ignore"))
            if seen > n:
                top = [x["logprob"] for x in t["top_logprobs"]]
                gap = top[0] - top[1]
                break
        same5 += set(got) == set(want)
        same_text += same
        print(f"{len(ids):4} tokens | top-5 {'same' if set(got) == set(want) else f'{got} vs {want}'}"
              f" | text {'same' if same else f'differs after {n} of {len(ref['content'])} characters, where the best two tokens were {gap:.2f} apart'}")
    print(f"top-5 {same5}/{len(PROMPTS)}, greedy text {same_text}/{len(PROMPTS)}")


if __name__ == "__main__":
    main()
