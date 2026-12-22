#!/usr/bin/env python3
"""Time an OpenAI-compatible server on different prompts, one after the other.

    python3 scripts/bench_server.py TOKENS -- brutal-llm serve -m model.gguf --port PORT
    python3 scripts/bench_server.py TOKENS -- llama-server -m model.gguf --port PORT

The word PORT in the command is replaced by a free port. Standard library only.
"""
import http.client, json, socket, statistics, subprocess, sys, time

PROMPTS = [
    "Explain how a refrigerator moves heat out of a cold box.",
    "Write a Python function that merges two sorted lists.",
    "Schrijf een kort verhaal over een vuurtorenwachter.",
    "What were the main causes of the First World War?",
    "Give me a recipe for vegetable soup with six ingredients.",
    "Prove that the square root of two is irrational.",
]


def main():
    tokens, cmd = int(sys.argv[1]), sys.argv[3:]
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
        firsts, rates = [], []
        for prompt in PROMPTS:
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
            firsts.append(first - t0)
            rates.append((made - 1) / (last - first))
            print(f"first token {firsts[-1]:6.2f} s | {rates[-1]:6.1f} T/s | {made} tokens", flush=True)
        print(f"median: first token {statistics.median(firsts):.2f} s, {statistics.median(rates):.1f} T/s")
    finally:
        p.terminate()
        p.wait()


if __name__ == "__main__":
    main()
