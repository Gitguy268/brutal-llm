# Contributing

Bug reports, fixes and measurements from other machines are welcome.

## Build and test

You need Rust 1.89 or newer. For the CUDA backend you also need `nvcc`, found through `CUDA_PATH`,
`/usr/local/cuda`, `/opt/cuda` or `PATH`.

```sh
cargo build --release
cargo test --release
```

Tests that need an NVIDIA GPU are skipped in a build without CUDA. With a model and `llama-server`
from llama.cpp installed, these check a whole model:

```sh
python3 scripts/compare_llama.py target/release/brutal-llm model.gguf
python3 scripts/test_server.py target/release/brutal-llm chat-model.gguf
```

## Rules

- No crates. The standard library and direct system calls only.
- A new kernel or weight format needs a test against the plain reference code.
- `--spec auto` must not change greedy output on Metal. The kernel `mv` gives the same bits at every batch size.
- Speed claims need the command, the machine and both numbers, before and after.
- Never use so much memory that the system starts to swap.

The code for CUDA comes from [FerrousLLM](https://github.com/rohitrppatil9188/ferrous-llm). A fix there
that has nothing to do with brutal-llm is best sent to that project too.
