# Security

Please report a vulnerability through
[GitHub's private reporting](https://github.com/Gitguy268/brutal-llm/security/advisories/new), not in a
public issue. Include the version, the system and a way to reproduce it. Only the latest release gets fixes.

Of most interest are:

- GGUF files that cause memory errors. The files are untrusted input, and the loader uses `unsafe` code.
- Ways around the server's limits: it listens on 127.0.0.1 only, and refuses requests with a foreign
  `Origin` or `Host`, bodies over 8 MB and deeply nested JSON.

The server has no password. Any program on the same computer can use it, so do not forward its port to
a network. brutal-llm makes no network requests of its own and never writes to model files.
