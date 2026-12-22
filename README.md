<div align="center">

# brutal-llm

Runs GGUF language models on Apple, NVIDIA or no GPU at all, including mixture-of-experts models larger than memory.

[Install](#install) · [Use](#use) · [Server](#server) · [What runs](#what-runs) · [Speed](#speed) · [Tested](#tested) · [Limits](#limits)

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![CI](https://github.com/Gitguy268/brutal-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/Gitguy268/brutal-llm/actions/workflows/ci.yml)
![Rust 1.89+](https://img.shields.io/badge/rust-1.89%2B-informational)
![Dependencies: 0](https://img.shields.io/badge/crates-0-informational)

</div>

I started from [FerrousLLM](https://github.com/rohitrppatil9188/ferrous-llm), a Rust engine that keeps
the busy experts of a mixture-of-experts model in memory and reads the others from the SSD. It needs an
NVIDIA card. brutal-llm keeps that engine and adds:

- an Apple GPU backend, written in Metal
- a CPU mode that needs no GPU driver, with NEON code for ARM
- a server that speaks the OpenAI API
- drafting that tunes itself: it guesses tokens ahead only while that saves time, a method ported
  from [NeuralSplice](https://github.com/joshuaswarren/neuralsplice)

It is one binary, written in plain Rust without crates.

## Install

macOS on Apple silicon:

```sh
curl -L https://github.com/Gitguy268/brutal-llm/releases/latest/download/brutal-llm-macos-arm64.tar.gz | tar xz
./brutal-llm --help
```

The [latest release](https://github.com/Gitguy268/brutal-llm/releases/latest) also has
`brutal-llm-linux-x86_64.tar.gz` and `brutal-llm-windows-x86_64.zip`. Both include the CUDA kernels, so
an NVIDIA driver is enough. From source, with Rust 1.89 or newer:

```sh
git clone https://github.com/Gitguy268/brutal-llm
cd brutal-llm
cargo build --release
```

On Linux and Windows the build looks for `nvcc`. Without it you get a CPU build and a warning.

## Use

Any GGUF file of a supported model works, for example
[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF) (640 MB):

```sh
curl -LO https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf
brutal-llm chat -m Qwen3-0.6B-Q8_0.gguf
brutal-llm run -m Qwen3-0.6B-Q8_0.gguf --chat -p "Why is the sky blue?"
```

| Option | What it does |
|---|---|
| `--backend auto\|metal\|cuda\|cpu` | Where to run. `auto` takes the GPU if there is one |
| `--ctx N` | Context length, 2048 by default |
| `--ram-mb N` | Memory for experts. By default what is free, minus 2 GB on a Mac |
| `--spec auto\|ngram\|draft\|none` | Drafting. `auto` is the default for greedy output on Metal and CPU |
| `--draft-model FILE` | A small model that drafts for a large one |
| `--no-think` | Skip the reasoning part of models that have one |

`brutal-llm --help` lists the rest.

## Server

```sh
brutal-llm serve -m Qwen3-0.6B-Q8_0.gguf --port 8080
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
reply = client.chat.completions.create(
    model="local", messages=[{"role": "user", "content": "Name three rivers."}]
)
print(reply.choices[0].message.content)
```

It has `/v1/chat/completions` and `/v1/completions`, both with streaming, plus `/v1/models` and
`/health`. A follow-up question only processes the new part of the conversation.

The server listens on 127.0.0.1 only and refuses requests from other websites. It answers one request
at a time, and up to 16 wait in line. Tools, JSON mode and images are not supported, and a request
for tools or JSON mode gets an error.

## What runs

| Backend | Models | Weight formats |
|---|---|---|
| Metal, CPU | Llama, Qwen2, Qwen3, Qwen3 MoE | Metal: Q2_K to Q6_K, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, F16, F32. CPU: also the IQ formats |
| CUDA | The same, plus Gemma 2 and 3, Phi-3 and 4, LFM2, GPT-OSS, Qwen3.5, Qwen4, DeepSeek-V2 and V3 | All of the above |

A file that Metal cannot handle runs on the CPU, with a message. DeepSeek, Qwen3.5 and Qwen4 work in
`chat` and `run`, but not in `serve`.

## Speed

Measured on 22 December 2026 on a MacBook Air (Mac16,12) with an M4 and 16 GB, against llama.cpp build 13368, one
program at a time.

A model that does not fit: Qwen3-30B-A3B Q3_K_M, 14.7 GB, from an external USB SSD. Six unrelated
prompts, 64 tokens each, median:

| | First token | Tokens per second |
|---|---|---|
| brutal-llm | 1.9 s | 13.0 |
| llama.cpp, `--cpu-moe` | 2.7 s | 8.8 |
| llama.cpp, automatic | 3.2 s | 6.3 |

The first answer after loading takes about 11 seconds to begin, because the cache is still empty.

Models that fit, median of 5, without drafting:

| | Reading 512 tokens | llama.cpp | Writing 128 tokens | llama.cpp |
|---|---|---|---|---|
| SmolLM2 135M Q4_K_M | 9227 T/s | 9641 | 387 T/s | 342 |
| Qwen3 0.6B Q8_0 | 2505 T/s | 2722 | 133 T/s | 116 |
| Llama 3.2 1B Q4_K_M | 1261 T/s | 1391 | 109 T/s | 111 |
| Llama 3.2 3B Q4_K_M | 428 T/s | 454 | 44 T/s | 47 |

llama.cpp reads prompts 4 to 9% faster on all four. A 30B MoE that does fit (Q2_K, 11.3 GB) wrote
39 T/s here against 47 T/s in llama.cpp, so use llama.cpp for that case.

<details>
<summary>Drafting</summary>

Drafting never changes greedy output on Metal: a token checked in a batch goes through exactly the same
arithmetic as a token computed alone. `--spec auto` against `--spec none`, 200 tokens:

| | Code | Story | Repeating an edited text |
|---|---|---|---|
| Qwen3 0.6B Q8_0 | +11% | +2% | +28% |
| Llama 3.2 3B Q4_K_M | +7% | 0% | +15% |

A separate draft model did not help on this Mac. Llama 3.2 1B drafting for the 3B made it 7 to 8%
slower, even though most guesses were right.

</details>

<details>
<summary>How the expert cache works on a Mac</summary>

The GPU and CPU share one memory, so there are two levels: a cache in memory and the SSD. When all
experts fit, the GPU reads the file in place. Otherwise the GPU pauses at a layer that misses experts,
the CPU reads those past the system's file cache, and the GPU goes on.

The least recently used expert is replaced first. On a recording of six unrelated prompts that missed
5% of the lookups while writing. Counting how often each expert was used, as the CUDA backend does,
missed 14%.

</details>

To repeat the measurements, see `scripts/bench_dense.py` and `scripts/bench_server.py`. FerrousLLM has
its own [benchmark reports](https://github.com/rohitrppatil9188/ferrous-llm) for NVIDIA laptops, which I
have not repeated.

## Tested

| What | Result |
|---|---|
| Metal and NEON kernels against plain reference code | Pass, all formats |
| Five models on Metal against llama.cpp, 4 prompts each | Same greedy text 20 of 20, same top five 19 of 20; the other is a tie for fifth place |
| Three models on the CPU against llama.cpp on the CPU | Same greedy text 5 of 12. The others part where llama.cpp's best two tokens were nearly equal (0.04 to 0.33 in log probability) |
| Qwen3-30B-A3B Q2_K with a full, a 6.9 GB and a 1.5 GB cache | Identical text |
| Server: streaming, follow-ups, bad input, disconnects, 40 requests at once | Pass on Metal, CUDA and CPU |
| CUDA on a Tesla T4 | All 37 tests pass, including FerrousLLM's 22. Qwen3 0.6B writes the same text as FerrousLLM |

| Not tested | |
|---|---|
| CUDA with models other than Qwen3 0.6B, or with experts on the SSD | FerrousLLM's code, not run again |
| Windows | Built and unit tested by CI, never used with a model |
| Other Macs | Only an M4 with 16 GB and macOS 27 |

## Limits

- An answer from a MoE that does not fit depends on the drive. A slower one gives a slower answer.
- The CPU backend is a fallback: Llama 3.2 1B writes 34 T/s on the M4's CPU, against 109 on its GPU.
- There is no Vulkan, so AMD and Intel GPUs run the CPU backend.
- Text only.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Report security problems [in private](SECURITY.md).

## License

[Apache-2.0](LICENSE). [NOTICE](NOTICE) lists the work this builds on: FerrousLLM by Rohit Patil and
contributors, NeuralSplice by Joshua Warren, and ggml's Metal kernels.
