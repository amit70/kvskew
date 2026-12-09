# End-to-end reproduction on a real vLLM + LMCache deployment

The rest of this repository measures the effect with transformers on CPU.
This folder shows the same failure through the real serving path: two vLLM
servers sharing one LMCache multiprocess (MP) server, started from the same
model ID with different `--revision` values.

## Setup

- Test model: [`amitrajula/kvskew-demo`](https://huggingface.co/amitrajula/kvskew-demo),
  one model ID with two revisions:
  - A `9f5fb381869af92331669c76bc0fab55d6ce2d63`: Qwen2-0.5B weights
  - B `6f54247043512e1226da692eec6bde78ab1f3f8a`: Qwen2.5-0.5B-Instruct weights

  Same tokenizer, layer count, KV heads and head dimension, so nothing fails
  loudly when one reads the other's KV.
- Prompt: 1,212 tokens (60 facts, then a question answered in the text: the
  manager is Priya Sharma). LMCache stores it as 4 chunks of 256 tokens.
- Greedy decoding, 48 new tokens.
- Run on 2026-11-02: one RTX 4090 (48 GB), vLLM 0.32.0, LMCache 0.5.6 from pip.

## Result

| Run | Revision B's answer | LMCache server log |
|---|---|---|
| B alone, empty cache | "Priya Sharma …" | stores 1,024 tokens |
| A first, then B (**LMCache 0.5.6 as released**) | "(over to save both and also opposite number. I do not can be such a large doming an even-lemM: According to Einkondus …" | A stores 1,024 tokens; B: `4/4 retained keys`, `Retrieved 1024 tokens` |
| A first, then B (**with the proposed fix**) | "Priya Sharma …" (identical to the control) | A and B each store 1,024 tokens; no retrieval |

Both servers log the name LMCache keys their KV on. As released, both print
`cache_model_name=amitrajula/kvskew-demo`, although vLLM was started with
different revisions. With the fix:

```
amitrajula/kvskew-demo##lmcache-revision-v1-9f5fb381869af92331669c76bc0fab55d6ce2d63
amitrajula/kvskew-demo##lmcache-revision-v1-6f54247043512e1226da692eec6bde78ab1f3f8a
```

Nothing errors in the released case. Revision B silently answers from
revision A's KV.

## Verification of LMCache PR #6267

[LMCache#6267](https://github.com/LMCache/LMCache/pull/6267) fixes
[LMCache#6253](https://github.com/LMCache/LMCache/issues/6253). Its revision
logic (head `df10c9bf`, copied verbatim) was applied to the installed LMCache
0.5.6 connector and run on 2026-11-04 (RTX 4090, vLLM 0.32.0) with
`verify_pr6267.sh`:

| Check | Result |
|---|---|
| Unpinned engine: cache name unchanged vs. stock LMCache | PASS: `amitrajula/kvskew-demo` in both |
| Pinned revisions get distinct cache names | PASS: `…##lmcache-revision-v1-9f5fb38…` vs `…-6f54247…` |
| No cross-revision retrieval (A then B) | PASS: two stores of 1,024 tokens, no retrieval |
| Revision B answers like the control | PASS: "Priya Sharma …" |

vLLM 0.32 passes `ResolvedRevision(initial=None, resolved='6f54247…')` for an
unpinned engine, so gating on `initial` (as #6267 does) is what keeps unpinned
engines on their existing namespace. Logs: `runs/2026-11-04_rtx4090_pr6267/`.

## vLLM prefill/decode over NIXL

`nixl_pd_repro.sh` shows the same failure without LMCache. In vLLM's
disaggregated prefill/decode, the decode instance pulls the prompt's KV from
the prefill instance over NIXL. Before the pull, decode compares a
compatibility hash with prefill
(`compute_nixl_compatibility_hash`, `vllm/distributed/kv_transfer/kv_connector/v1/nixl/metadata.py`).
The hash covers the vLLM version, model ID, dtype, KV heads, head size, layer
count and attention backend, and the revision of a speculative-decoding draft
model, but not the main model's revision.

Run on 2026-11-29: two RTX 4090s (prefill on GPU 0, decode on GPU 1),
vLLM 0.32.0, NIXL 1.5.0, same prompt as above, greedy, 48 tokens.

| Run | Setup | Decode's answer | Decode log |
|---|---|---|---|
| 1 | Revision B alone, no P/D | "Priya Sharma …" | n/a |
| 2 | P = B, D = B | "Priya Sharma …" | `NIXL compatibility check passed (hash: 16f081d2…)` |
| 3 | **P = A, D = B** | "个人如要小圆面的最小浮动。我们小脚。…" | `NIXL compatibility check passed (hash: 16f081d2…)` |
| 4 | P = A in float16, D = B in bfloat16 | HTTP 500 | `NIXL compatibility hash mismatch. Local: 16f081d2…, Remote: 5ebff0b2…` |

Runs 2 and 3 produce the same compatibility hash, so decode cannot tell
revision A's prefill instance from revision B's and silently decodes from
the other revision's KV. In run 3, prefill (revision `9f5fb38…`) handed decode
(revision `6f54247…`) 76 blocks covering all 1,212 prompt tokens. Logs:
`runs/2026-11-29_2x4090_nixl/`. Run 4 shows the check does reject a dtype
difference: it works for the factors it includes, and the main model's
revision is not one of them.

```bash
bash nixl_pd_repro.sh 2>&1 | tee nixl.log   # writes nixl_out/ and nixl_out.tgz
```

Reported upstream as [vllm#70675](https://github.com/vllm-project/vllm/issues/70675);
fix proposed in [vllm#70676](https://github.com/vllm-project/vllm/pull/70676)
(adds the main model's `revision` and `code_revision` to the hash, with a unit test).

Runs on one GPU (both instances share it, as in vLLM's own NIXL accuracy
test) or two. Hosted vLLM images may restart their own server under
supervisord; the script refuses to start if a GPU is already in use
(`supervisorctl stop all` frees it).

## SGLang HiCache storage

`sglang_hicache_repro.sh` shows the same failure in SGLang. HiCache storage
keys are a page hash plus the served model name, page format, KV dtype and
ranks, with no model revision. Run on 2026-12-08: one RTX 4090, SGLang 1.0.0,
file storage backend.

| Run | Writer → reader | Reader's answer | Prompt tokens loaded from storage |
|---|---|---|---|
| 1 | none → B | "Priya Sharma …" | 0 |
| 2 | B → B | "Priya Sharma …" | 1,211 of 1,212 |
| 3 | **A → B** | "个人如无非极现象的…" | **1,211 of 1,212** |
| 4 | A fp16 → B bf16 | "Priya Sharma …" | 0 (separate `dtype_float16` key) |

Both revisions wrote under the same key suffix
`amitrajula-kvskew-demo-dtype_bfloat16`. Logs:
`runs/2026-12-08_rtx4090_sglang_hicache/`. Proposed fix:
`sglang_hicache_revision.patch`.

## Files

- `gpu_repro.sh`: the three runs (control, A then B). Writes `repro_out/`.
- `gpu_fix_check.sh`: patches the installed connector with the proposed fix
  (three lines appending the revision to the cache model name), repeats A then
  B, restores the original file. Writes `fix_out/`.
- `verify_pr6267.sh`: applies PR #6267's revision logic to the installed connector and runs the unpinned and pinned checks above.
- `runs/2026-11-02_rtx4090/bug/` and `.../fixed/`: answers, server logs, and
  `hits_B_after_A.txt` with the LMCache store and retrieve lines.

## Rerun

On a Linux machine with one GPU of 24 GB or more and vLLM installed (for
example the `vllm/vllm-openai` image):

```bash
pip install lmcache
cp gpu_repro.sh gpu_fix_check.sh /          # gpu_fix_check.sh reads /gpu_repro.sh
cd /workspace                               # any writable folder
bash /gpu_repro.sh 2>&1 | tee run.log       # about 5-10 minutes
bash /gpu_fix_check.sh 2>&1 | tee fix.log   # about 5 minutes
```

On hosted images that already run a vLLM server, stop it first so the GPU is
free. The LMCache dashboard is moved to port 8089 because some images use 8080.
