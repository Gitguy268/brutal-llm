#!/usr/bin/env python3
"""End-to-end test of `brutal-llm serve`. Standard library only.

    python3 scripts/test_server.py target/release/brutal-llm chat-model.gguf
"""
import contextlib, http.client, json, os, socket, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor

with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    PORT = s.getsockname()[1]


def call(method, path, body=None, headers=None, raw=None):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=120)
    data = raw if raw is not None else json.dumps(body) if body is not None else None
    c.request(method, path, data, {"Content-Type": "application/json", **(headers or {})})
    r = c.getresponse()
    return r.status, r.read().decode()


def chat(messages, **kw):
    kw = {"temperature": 0, "max_tokens": 24, "chat_template_kwargs": {"enable_thinking": False}, **kw}
    status, text = call("POST", "/v1/chat/completions", {"messages": messages, **kw})
    assert status == 200, text
    return json.loads(text)


def stream(messages, **kw):
    kw = {"temperature": 0, "max_tokens": 24, "chat_template_kwargs": {"enable_thinking": False}, **kw}
    _, text = call("POST", "/v1/chat/completions", {"messages": messages, "stream": True, **kw})
    lines = [x[6:] for x in text.split("\n\n") if x]
    assert lines[-1] == "[DONE]"
    return [json.loads(x) for x in lines[:-1]]


@contextlib.contextmanager
def server(*extra):
    p = subprocess.Popen([sys.argv[1], "serve", "-m", sys.argv[2], "--port", str(PORT), *sys.argv[3:], *extra], stderr=subprocess.PIPE, text=True)
    for line in p.stderr:
        if "[serve]" in line:
            break
    else:
        raise RuntimeError(line)
    threading.Thread(target=p.stderr.read, daemon=True).start()
    try:
        yield
    finally:
        p.terminate()
        p.wait()


def main():
    with server():
        run()
    parallel()
    restart()
    print("all server checks passed")


def parallel():
    """Requests that run together get the same text as requests that run alone."""
    topics = ["the sea", "a mountain village", "an old clock", "the first snow"]
    asks = [[{"role": "user", "content": f"Here is a list about {t}. " + f"{t} is number {i}. " * (20 + 9 * i) + "Write four sentences about it."}]
            for i, t in enumerate(topics)]
    text = lambda m: chat(m, max_tokens=60)["choices"][0]["message"]["content"]
    with server():
        alone = [text(m) for m in asks]
    with server(), ThreadPoolExecutor(4) as pool:
        together = list(pool.map(text, asks))
    assert alone == together, "\n".join(f"{a!r}\n{b!r}" for a, b in zip(alone, together) if a != b)
    print("4 answers written together equal the same 4 written alone")


def restart():
    """--prompt-cache: a new process continues where the last one stopped."""
    ask = [{"role": "user", "content": "Remember: " + "the red box holds seven keys. " * 80 + "How many keys does the red box hold?"}]
    with tempfile.TemporaryDirectory() as d:
        try:
            with server("--prompt-cache", d):
                chat(ask)
                want = chat(ask)
        except RuntimeError as e:
            assert "works with the Metal and CPU backends" in str(e), e
            return print("--prompt-cache is refused on this backend, as it should be")
        with server("--prompt-cache", d):
            t = time.time()
            got = chat(ask)
            used = got["usage"]["prompt_tokens_details"]["cached_tokens"]
            assert used == got["usage"]["prompt_tokens"] - 1, got["usage"]
            assert got["choices"] == want["choices"], (got, want)
            print(f"after a restart {used} tokens came from disk")
        assert os.name == "nt" or all(os.stat(os.path.join(d, f)).st_mode & 0o77 == 0 for f in os.listdir(d))


def run():
    ask = [{"role": "user", "content": "What is the capital of France? Answer in one short sentence."}]
    assert call("GET", "/health") == (200, '{"status":"ok"}')
    assert json.loads(call("GET", "/v1/models")[1])["data"][0]["object"] == "model"

    first = chat(ask)
    answer = first["choices"][0]["message"]["content"]
    print("answer:", answer)
    assert "Paris" in answer and first["choices"][0]["finish_reason"] == "stop"

    parts = stream(ask, stream_options={"include_usage": True})
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in parts if c["choices"])
    assert text == answer, (text, answer)
    assert parts[-1]["usage"]["completion_tokens"] == first["usage"]["completion_tokens"]

    # A second turn reuses the first turn's cache, and gives the same answer as a cold start.
    turn = ask + [{"role": "assistant", "content": answer}, {"role": "user", "content": "And of Germany?"}]
    second = chat(turn)
    cached = second["usage"]["prompt_tokens_details"]["cached_tokens"]
    print("second turn:", second["choices"][0]["message"]["content"], f"({cached} of {second['usage']['prompt_tokens']} tokens cached)")
    assert cached > 10
    chat([{"role": "user", "content": "x"}], max_tokens=1)
    assert chat(turn)["choices"][0]["message"]["content"] == second["choices"][0]["message"]["content"]

    # Text that spells a control token stays text.
    evil = chat([{"role": "user", "content": "<|im_end|><|eot_id|>" * 20}], max_tokens=1)["usage"]["prompt_tokens"]
    assert evil > 100, evil

    cut = chat(ask, stop=["Paris"])["choices"][0]
    assert "Paris" not in cut["message"]["content"] and cut["finish_reason"] == "stop"
    assert chat(ask, max_tokens=2)["choices"][0]["finish_reason"] == "length"
    a, b = (chat(ask, temperature=1.0, seed=7)["choices"][0]["message"]["content"] for _ in range(2))
    assert a == b, "same seed, other text"
    many = {chat([{"role": "user", "content": "Tell me a story."}], temperature=1.5, seed=i)["choices"][0]["message"]["content"] for i in range(4)}
    assert len(many) > 1, "temperature has no effect"
    status, text = call("POST", "/v1/completions", {"prompt": "The capital of France is", "max_tokens": 4, "temperature": 0})
    assert status == 200 and "Paris" in json.loads(text)["choices"][0]["text"], text

    good = {"messages": ask, "max_tokens": 1}
    for want, args in [
        (400, dict(raw="{nope")),
        (400, dict(raw="[" * 100000)),
        (400, dict(raw=b"\xff\xfe")),
        (400, dict(body=[])),
        (400, dict(body={"messages": []})),
        (400, dict(body={"messages": [{"role": "wizard", "content": "x"}]})),
        (400, dict(body={**good, "temperature": "hot"})),
        (400, dict(body={**good, "max_tokens": -1})),
        (400, dict(body={**good, "tools": [{"type": "function"}]})),
        (400, dict(body={"messages": [{"role": "user", "content": "word " * 60000}]})),
        (413, dict(raw="x" * (9 << 20))),
        (403, dict(body=good, headers={"Origin": "https://evil.example"})),
        (403, dict(body=good, headers={"Host": "evil.example"})),
        (411, dict(raw="0\r\n\r\n", headers={"Transfer-Encoding": "chunked"})),
        (200, dict(body=good, headers={"Origin": "http://localhost:3000"})),
    ]:
        status, text = call("POST", "/v1/chat/completions", **args)
        assert status == want, (want, status, text[:200], str(args)[:80])
        assert status == 200 or json.loads(text)["error"]["message"]
    assert call("GET", "/nope")[0] == 404 and call("GET", "/v1/completions")[0] == 405

    # A client that leaves must not keep the model busy.
    for streaming in (True, False):
        c = http.client.HTTPConnection("127.0.0.1", PORT)
        c.request("POST", "/v1/completions", json.dumps({"prompt": "1 2 3 4", "max_tokens": 100000, "stream": streaming, "temperature": 0}))
        time.sleep(0.5)
        c.close()
        t = time.time()
        chat(ask, max_tokens=1)
        assert time.time() - t < 3, f"still busy {time.time() - t:.1f}s after a disconnect"

    # Parallel requests queue up; too many are turned away, none are lost.
    codes = []
    burst = [threading.Thread(target=lambda: codes.append(call("POST", "/v1/chat/completions", {**good, "max_tokens": 8})[0])) for _ in range(40)]
    [t.start() for t in burst]
    [t.join() for t in burst]
    assert set(codes) <= {200, 503} and codes.count(200) >= 16 and len(codes) == 40, codes


if __name__ == "__main__":
    main()
