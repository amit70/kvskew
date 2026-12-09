**Title:** [Bug] HiCache storage keys omit the model revision, so a server loads KV pages computed by a different checkpoint of the same model

### Checklist

- [x] I searched related issues but found no solution.
- [x] The bug persists in the latest version.
- [x] I will open a PR with a fix and unit test.

### Describe the bug

HiCache storage keys are a page hash (chained token IDs) plus a suffix built from the served model name, the page format, the logical KV dtype and the parallel ranks (`storage_model_name` in `managers/cache_controller.py`, `HiCacheFile._init_config_suffix` in `mem_cache/hicache_storage.py`). The model revision (`--revision`) is not part of the key.

Two revisions of one model ID usually share every shape and the dtype, so a server started from a new revision finds the pages an earlier revision wrote to shared storage and loads them. Generation then runs on KV computed by different weights. Nothing errors; the output is silently wrong. This is the normal situation during a rolling upgrade on shared storage (file/NFS, Mooncake, 3FS and the other backends) when the model ID is kept and only the revision changes.

The key already separates logical dtypes because "same-sized BF16/FP16 and raw FP8 pages must never alias on disk" (`test_hicache_storage_format_tag.py`); two checkpoints of the same model are the same kind of aliasing.

### Reproduction

Script and logs: https://github.com/amit70/kvskew/tree/main/gpu_repro (`sglang_hicache_repro.sh`, logs in `runs/2026-12-08_rtx4090_sglang_hicache/`).

SGLang 1.0.0 (lmsysorg/sglang), torch 2.14.1+cu130, 1x RTX 4090. Test model `amitrajula/kvskew-demo`, one model ID with two revisions that share tokenizer, layer count, KV heads and head dimension:

- A `9f5fb381869af92331669c76bc0fab55d6ce2d63`: Qwen2-0.5B weights
- B `6f54247043512e1226da692eec6bde78ab1f3f8a`: Qwen2.5-0.5B-Instruct weights

Server flags: `--enable-hierarchical-cache --hicache-storage-backend file --hicache-write-policy write_through --hicache-storage-prefetch-policy wait_complete --enable-cache-report`. Prompt: 1,212 tokens of facts ending in a question answered in the text (expected answer "Priya Sharma"); greedy, 48 tokens. Each run starts a writer server, sends the prompt, waits for pages in storage, stops it, then starts a fresh reader server (empty GPU and host caches) on the same storage directory and sends the same prompt.

| Run | Writer → reader | Reader output | `cached_tokens_details` | Key suffixes in storage |
|---|---|---|---|---|
| 1 | none → B | "Priya Sharma is the manager …" | none | n/a |
| 2 | B → B | "Priya Sharma is the manager …" | `storage: 1211` | `amitrajula-kvskew-demo-dtype_bfloat16` |
| 3 | **A → B** | "个人如无非极现象的\(\c\' \beginend B …" | **`storage: 1211`** | **`amitrajula-kvskew-demo-dtype_bfloat16` (shared)** |
| 4 | A `--dtype float16` → B `--dtype bfloat16` | "Priya Sharma is the manager …" | none | `…-dtype_float16` and `…-dtype_bfloat16` |

In run 3 the reader (revision `6f54247…` in its `server_args`) loaded 1,211 of 1,212 prompt tokens from pages written by revision `9f5fb38…` and generated garbage. Run 4 shows the key does isolate dtypes; the revision is the missing field.

### Suggested fix

Add the configured revision to `storage_model_name` (`…-rev_<revision>-…`), passed from `get_model().revision` in `HiCacheController._generate_storage_config`. With no `--revision` the key is unchanged, so existing deployments keep their storage. PR with the change and unit tests to follow.

Note: replacing weights in place at a local path, without `--revision`, would still alias after this change; a weights fingerprint would be needed for that case.

### Environment

SGLang 1.0.0, torch 2.14.1+cu130, NVIDIA RTX 4090 24 GB. The key construction is unchanged on `main` as of commit `ced8def0` (2026-12-08).
