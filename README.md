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
- a server that speaks the OpenAI API, and on a Mac answers up to eight requests at once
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
| `--ane` | Read long prompts on the Neural Engine of a Mac, see [below](#neural-engine) |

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

On Metal the server keeps several conversations in memory and writes for all of them in the same step.
It picks the number itself, from 1 to 8, by the memory that is free; `--slots N` sets it. An answer is
the same whether or not others are being written. With a draft model, experts on the SSD, the CPU or
CUDA it answers one request at a time. Up to 16 more wait in line.

| Option | What it does |
|---|---|
| `--slots N` | Conversations to hold and answer at once |
| `--prompt-cache DIR` | Keep conversations of 256 tokens or more on disk, so a restart does not read them again. Metal and CPU |

`--prompt-cache` is off by default because it stores what people wrote, unencrypted. On macOS and Linux only your user can
read the files. They take up to 4 GB, after which the oldest go first.

The server listens on 127.0.0.1 only and refuses requests from other websites. Tools, JSON mode and images are not supported, and a request
for tools or JSON mode gets an error.

## Neural Engine

With `--ane` the Neural Engine of an Apple silicon Mac reads long prompts, and the GPU writes the answer.
It works in `run`, `chat` and `serve` with Llama, Qwen2 and Qwen3 models on macOS 15 or newer.

```sh
brutal-llm serve -m Qwen3-0.6B-Q8_0.gguf --ane
```

The first time it converts the model, which took 20 to 40 seconds for the models below. After that,
loading takes about a second. The GPU reads the prompts until it is ready.

| 2040 tokens | GPU | With `--ane` | First 512 of them | With `--ane` |
|---|---|---|---|---|
| Qwen2.5 0.5B Q8_0 | 0.66 s | 0.53 s | 149 ms | 77 ms |
| Qwen3 0.6B Q8_0 | 1.04 s | 0.78 s | 201 ms | 108 ms |
| Llama 3.2 1B Q4_K_M | 1.63 s | 1.02 s | 384 ms | 181 ms |

- The Neural Engine calculates in 16 bits, so an answer can differ from the one without `--ane`. On 16
  prompts of up to 1500 tokens the first word was always the same. The first 64 tokens were the same for
  13 (Qwen3) and 10 (Llama); the others said the same in slightly different words, or went another way
  halfway through.
- It needs a second copy of the weights in 16 bits. For Llama 3.2 1B that is about 5 GB on disk, and about
  4 GB of memory while it reads, which macOS takes back when it is idle. A model that does not fit in free
  memory stays on the GPU; on a Mac with 16 GB that includes a 3B.
- The GPU still reads pieces of fewer than about 300 tokens, and everything after position 2048.
- Mixture-of-experts models, draft models and models under about 250 million parameters use the GPU.

To remove the converted models: `rm -r ~/Library/Caches/brutal-llm`.

## What runs

| Backend | Models | Weight formats |
|---|---|---|
| Metal, CPU | Llama, Qwen2, Qwen3, Qwen3 MoE | Metal: Q2_K to Q6_K, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, F16, F32. CPU: also the IQ formats |
| CUDA | The same, plus Gemma 2 and 3, Phi-3 and 4, LFM2, GPT-OSS, Qwen3.5, Qwen4, DeepSeek-V2 and V3 | All of the above |

A file that Metal cannot handle runs on the CPU, with a message. DeepSeek, Qwen3.5 and Qwen4 work in
`chat` and `run`, but not in `serve`.

## Speed

Measured on 22 and 23 December 2026 on a MacBook Air (Mac16,12) with an M4 and 16 GB, against llama.cpp
build 13368, one program at a time.

A model that does not fit: Qwen3-30B-A3B Q3_K_M, 14.7 GB, from an external USB SSD. Six unrelated
prompts, 64 tokens each, median (v0.1.0):

| | First token | Tokens per second |
|---|---|---|
| brutal-llm | 1.9 s | 13.0 |
| llama.cpp, `--cpu-moe` | 2.7 s | 8.8 |
| llama.cpp, automatic | 3.2 s | 6.3 |

The first answer after loading takes about 11 seconds to begin, because the cache is still empty.

Models that fit, median of 5, without drafting:

| | Reading 512 tokens | llama.cpp | Writing 128 tokens | llama.cpp |
|---|---|---|---|---|
| SmolLM2 135M Q4_K_M | 9401 T/s | 9629 | 381 T/s | 341 |
| Qwen3 0.6B Q8_0 | 2559 T/s | 2694 | 131 T/s | 116 |
| Llama 3.2 1B Q4_K_M | 1344 T/s | 1386 | 107 T/s | 112 |
| Llama 3.2 3B Q4_K_M | 446 T/s | 449 | 44 T/s | 47 |

Qwen3-30B-A3B Q2_K, a mixture of experts of 11.3 GB that does fit, writes 50 T/s against 46 in llama.cpp.
Version 0.1.0 wrote 40.

Several requests at once, Llama 3.2 3B, 64 tokens each, all answers together:

| Requests | v0.2.0 | v0.1.0 | llama.cpp |
|---|---|---|---|
| 1 | 40 T/s | 40 | 45 |
| 2 | 68 T/s | 42 | 62 |
| 4 | 64 T/s | 43 | 91 |
| 8 | 73 T/s | 42 | 141 |

From four requests on llama.cpp is faster. It uses rounded arithmetic for larger batches, and
brutal-llm keeps the exact one, so that an answer does not depend on who else is asking.

Time to the first token on the same model, for conversations of about 1300 tokens:

| | v0.2.0 | v0.1.0 | llama.cpp |
|---|---|---|---|
| New conversation | 3.0 s | 3.1 s | 2.9 s |
| Back to an earlier one | 0.15 s | 3.2 s | 0.07 s |
| Same prompt after a restart, with `--prompt-cache` | 0.07 s | - | - |

<details>
<summary>Drafting</summary>

Drafting never changes greedy output on Metal: a token checked in a batch goes through exactly the same
arithmetic as a token computed alone. `--spec auto` against `--spec none`, 200 tokens (v0.1.0):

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
| The four small models above on Metal against llama.cpp, 4 prompts each | Same greedy text 16 of 16, same top five 15 of 16; the other is a tie for fifth place |
| Qwen3-30B-A3B Q2_K on Metal against llama.cpp, 4 prompts | Same top five 4 of 4, same greedy text 2 of 4. The others part where llama.cpp's best two tokens were nearly equal (0.10 and 0.11 in log probability) |
| Batches of different conversations on Metal | Bit-identical to each conversation alone |
| Keys and values from the Neural Engine against Metal, 2040 tokens, four models | At most 3.2% apart, same next token after every block |
| Three models on the CPU against llama.cpp on the CPU | Same greedy text 5 of 12. The others part where llama.cpp's best two tokens were nearly equal (0.04 to 0.33 in log probability) |
| Qwen3-30B-A3B Q2_K with a full, a 6.9 GB and a 1.5 GB cache | Identical text |
| Server: streaming, follow-ups, bad input, disconnects, 40 requests at once, parallel answers equal to single ones, restart with `--prompt-cache` | Pass on Metal and CPU, and on CUDA without `--prompt-cache`, which it refuses |
| CUDA on a Tesla T4 | All 39 tests pass, including FerrousLLM's 22. Qwen3 0.6B writes the same text at the same speed as v0.1.0 |

| Not tested | |
|---|---|
| CUDA with models other than Qwen3 0.6B, or with experts on the SSD | FerrousLLM's code, not run again |
| Windows | Built and unit tested by CI, never used with a model |
| Other Macs | Only an M4 with 16 GB and macOS 27 |

## Limits

- An answer from a MoE that does not fit depends on the drive. A slower one gives a slower answer.
- The CPU backend is a fallback: Llama 3.2 1B writes 34 T/s on the M4's CPU, against 109 on its GPU.
- With four or more requests at once llama.cpp writes faster.
- There is no Vulkan, so AMD and Intel GPUs run the CPU backend.
- Text only.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Report security problems [in private](SECURITY.md).

## License

[Apache-2.0](LICENSE), except `src/ane.rs`, which is MIT. [NOTICE](NOTICE) lists the work this builds on: FerrousLLM by Rohit Patil and
contributors, NeuralSplice by Joshua Warren, and ggml's Metal kernels.
