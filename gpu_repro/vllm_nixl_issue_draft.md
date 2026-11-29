**Title:** [Bug]: NIXL compatibility hash omits the model revision, so P/D silently transfers KV between different checkpoints of the same model ID

### Your current environment

- vLLM 0.32.0, NIXL 1.5.0
- 2x RTX 4090 (prefill on GPU 0, decode on GPU 1), `NixlConnector`, `kv_producer` / `kv_consumer`
- Same behaviour expected on `main`: the factor list below is unchanged as of commit `1fd30e4` (2026-11-23)

### 🐛 Describe the bug

`compute_nixl_compatibility_hash` (`vllm/distributed/kv_transfer/kv_connector/v1/nixl/metadata.py`) hashes `model_config.model`, dtype, KV heads, head size, layer count, attention backend, cache dtype and vLLM version, plus the **draft** model's `revision` and `code_revision` in `_get_speculative_compatibility_factors`. It does not hash the **main** model's `revision`.

So a prefill instance and a decode instance started from the same model ID with different `--revision` values pass the handshake, and decode generates from KV computed by different weights. Nothing errors; the output is silently wrong. This is the normal state during a rolling upgrade of a P/D deployment when the model ID is kept and only the revision changes.

**Reproduction** (script: https://github.com/amit70/kvskew/tree/main/gpu_repro `nixl_pd_repro.sh`; logs: `gpu_repro/runs/2026-11-29_2x4090_nixl/`)

Test model `amitrajula/kvskew-demo`, one model ID with two revisions that share tokenizer, layer count, KV heads and head dimension:

- A `9f5fb381869af92331669c76bc0fab55d6ce2d63`: Qwen2-0.5B weights
- B `6f54247043512e1226da692eec6bde78ab1f3f8a`: Qwen2.5-0.5B-Instruct weights

Prompt: ~1,200 tokens of facts ending in a question answered in the text (expected answer "Priya Sharma"); greedy, 48 tokens. Requests go prefill (`max_tokens=1`, `do_remote_decode`) then decode, as in `toy_proxy_server.py`.

| Run | Setup | Decode output | Decode log |
|---|---|---|---|
| 1 | B alone, no P/D | "Priya Sharma …" | – |
| 2 | P = B, D = B | "Priya Sharma …" | `NIXL compatibility check passed (hash: 16f081d2…)` |
| 3 | **P = A, D = B** | "个人如要小圆面的最小浮动。我们小脚。…" | `NIXL compatibility check passed (hash: 16f081d2…)` |
| 4 | P = A `--dtype float16`, D = B `--dtype bfloat16` | HTTP 500 | `NIXL compatibility hash mismatch. Local: 16f081d2…, Remote: 5ebff0b2…` |

Runs 2 and 3 produce the identical hash. In run 3 the logs confirm prefill loaded revision `9f5fb38…` and decode loaded `6f54247…`, and prefill handed decode 76 KV blocks covering all 1,212 prompt tokens (`remote_num_tokens: 1212`), so decode generated entirely from revision A's KV. Run 4 shows the check works for the factors it includes.

**Suggested fix:** add the main model's revision to the factors, mirroring what is already done for the draft model:

```python
"model": model_config.model,
"revision": model_config.revision,
"code_revision": model_config.code_revision,
```

Open question for maintainers: for unpinned engines, should the factor be the requested revision or the resolved commit? Hashing the resolved commit also catches two unpinned instances that loaded different commits of a moving branch; hashing only an explicitly requested revision keeps existing unpinned deployments' hashes unchanged.

Note that weights replaced in place at a local path (no `--revision`) would still pass after this change; a weights fingerprint would be needed for that case. Happy to discuss or send a PR.

### Before submitting a new issue...

- [x] Make sure you already searched for relevant issues, and asked the chatbot living at the bottom right corner of the documentation page, which can answer lots of frequently asked questions.
