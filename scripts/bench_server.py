#!/usr/bin/env python3
"""Time an OpenAI-compatible server on different prompts, one after the other.

    python3 scripts/bench_server.py TOKENS -- brutal-llm serve -m model.gguf --port PORT
    python3 scripts/bench_server.py TOKENS --parallel 4 -- llama-server -m model.gguf --port PORT -np 4

With --parallel N, N of them run at the same time and the total speed is printed. The word PORT in the command is replaced by a free port. Standard library only.
"""
import http.client, json, socket, statistics, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

PROMPTS = [
    "Explain how a refrigerator moves heat out of a cold box.",
    "Write a Python function that merges two sorted lists.",
    "Schrijf een kort verhaal over een vuurtorenwachter.",
    "What were the main causes of the First World War?",
    "Give me a recipe for vegetable soup with six ingredients.",
    "Prove that the square root of two is irrational.",
]


def main():
    cut = sys.argv.index("--")
    tokens, cmd = int(sys.argv[1]), sys.argv[cut + 1:]
    parallel = int(sys.argv[3]) if cut > 2 else 0
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    p = subprocess.Popen([str(port) if a == "PORT" else a for a in cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        while True:
            assert p.poll() is None, "the server stopped"
            try:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                c.request("GET", "/health")
                if c.getresponse().status == 200:
                    break
            except OSError:
                pass
            time.sleep(0.3)

        def ask(prompt):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
            body = {"messages": [{"role": "user", "content": prompt}], "stream": True, "temperature": 0, "max_tokens": tokens,
                    "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
            t0, first, made = time.time(), None, 0
            c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            for line in c.getresponse():
                if line.startswith(b"data: {"):
                    d = json.loads(line[6:])
                    if d.get("usage"):
                        made = d["usage"]["completion_tokens"]
                    if d["choices"] and d["choices"][0]["delta"].get("content"):
                        first, last = first or time.time(), time.time()
            return first - t0, (made - 1) / (last - first), made

        if parallel:
            ask(PROMPTS[0])  # warm up
            work = [f"{p} Answer in at least {300 + i} words." for i, p in enumerate((PROMPTS * parallel)[:parallel])]
            t0 = time.time()
            with ThreadPoolExecutor(parallel) as pool:
                out = list(pool.map(ask, work))
            made = sum(o[2] for o in out)
            print(f"{parallel} at once: {made} tokens, {made / (time.time() - t0):.1f} T/s in total, "
                  f"first token {statistics.median(o[0] for o in out):.2f} s")
            return
        firsts, rates = [], []
        for prompt in PROMPTS:
            wait, rate, made = ask(prompt)
            firsts.append(wait)
            rates.append(rate)
            print(f"first token {wait:6.2f} s | {rate:6.1f} T/s | {made} tokens", flush=True)
        print(f"median: first token {statistics.median(firsts):.2f} s, {statistics.median(rates):.1f} T/s")
    finally:
        p.terminate()
        p.wait()


if __name__ == "__main__":
    main()
