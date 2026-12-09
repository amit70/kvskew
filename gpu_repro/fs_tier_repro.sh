#!/usr/bin/env bash
# fs_tier_repro.sh — cross-revision KV reuse through vLLM's filesystem
# offload tier (OffloadingConnector + TieringOffloadingSpec, secondary tier
# type "fs"; the upstreamed llm-d FS connector).
#
# The fs tier stores KV blocks under <root_dir>/<model>_<digest>/, where the
# digest covers model name, block size, parallelism, dtype and layer names,
# but not the model revision. Files are named by block hash, and vLLM's block
# hashes are stable across processes, so an instance started later "finds
# blocks written by an earlier run or by another instance with the same model
# and parallel configuration" (vLLM docs). A different revision of the same
# model ID finds them too.
#
# Each run starts a writer instance, sends the prompt, waits until block
# files are on disk, stops it, then starts a fresh reader instance (empty
# GPU and CPU caches) on the same root_dir and sends the same prompt.
#
#   1_B_alone.txt        revision B, empty store                 -> control
#   2_B_then_B.txt       writer B, reader B                      -> reuse works
#   3_A_then_B.txt       writer A, reader B                      -> the bug
#   4_A16_then_B.txt     writer A in float16, reader B bfloat16  -> key works
#                                                                  for dtype
#
# Needs one Linux GPU with 16 GB or more, vLLM 0.32+ (e.g. vllm/vllm-openai),
# and HF_TOKEN if amitrajula/kvskew-demo is private.
#
#   bash fs_tier_repro.sh 2>&1 | tee fs.log
#
# Writes everything to ./fs_out/ and packs it into fs_out.tgz.
set -uo pipefail

MODEL=amitrajula/kvskew-demo
REV_A=9f5fb381869af92331669c76bc0fab55d6ce2d63   # Qwen2-0.5B weights
REV_B=6f54247043512e1226da692eec6bde78ab1f3f8a   # Qwen2.5-0.5B-Instruct weights
OUT=fs_out
STORE=$PWD/fs_store
PORT=8300
MEM=${GPU_MEMORY_UTILIZATION:-0.5}
mkdir -p "$OUT"; rm -rf "$STORE"; mkdir -p "$STORE"

PROMPT=$(python3 - <<'PY'
facts = []
for i in range(1, 61):
    facts.append(f"Warehouse {i} holds {i * 7 % 50 + 10} crates of apples "
                 f"and {i * 3 % 40 + 5} crates of pears.")
facts.append("The manager of the whole network is named Priya Sharma.")
text = " ".join(facts)
print(f"{text}\n\nQuestion: What is the name of the manager of the whole "
      f"network?\nAnswer:")
PY
)

{
  date -u
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  python3 -c "import vllm; print('vllm', vllm.__version__)"
  python3 -c "import vllm.v1.kv_offload.tiering.spec as s; print('TieringOffloadingSpec available')" \
    || echo "TieringOffloadingSpec NOT available in this vLLM"
} > "$OUT/versions.txt" 2>&1
cat "$OUT/versions.txt"
python3 -c "import vllm.v1.kv_offload.tiering.spec" 2>/dev/null \
  || { echo "This vLLM has no tiered offloading; use vLLM 0.32 or later."; exit 1; }

# vLLM renames its engine process to "VLLM::EngineCore", which "vllm serve"
# does not match, so kill both and wait until the GPU is actually free.
stop_all() {
  pkill -f "vllm serve" 2>/dev/null; pkill -f "^VLLM::" 2>/dev/null
  for _ in $(seq 1 30); do
    sleep 2
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    [ "${used:-0}" -lt 1000 ] && return 0
  done
  pkill -9 -f "vllm serve" 2>/dev/null; pkill -9 -f "^VLLM::" 2>/dev/null; sleep 5
}
trap 'pkill -f "vllm serve" 2>/dev/null; pkill -f "^VLLM::" 2>/dev/null' EXIT

# Pre-flight: the GPU must be free. Hosted vLLM templates often restart
# their own server under supervisord, which silently takes ~90% of a GPU.
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
if [ "${USED:-0}" -gt 1000 ]; then
  echo "A GPU already has ${USED} MiB in use. Free it first, e.g.:"
  echo "  supervisorctl stop all; pkill -f 'vllm serve'; sleep 10; nvidia-smi"
  exit 1
fi

wait_up() {  # $1 log, $2 server pid
  for _ in $(seq 1 180); do
    curl -sf "localhost:$PORT/v1/models" >/dev/null && return 0
    if ! kill -0 "$2" 2>/dev/null; then
      echo "server exited during startup; last error lines from $1:"
      grep -n -i -E "error|exception|out of memory" "$1" | tail -n 15
      return 1
    fi
    sleep 5
  done
  echo "server did not start in 15 min; see $1"; return 1
}

# $1 revision, $2 store dir, $3 log name, $4 extra args
start() {
  local cfg
  cfg=$(printf '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"spec_name":"TieringOffloadingSpec","cpu_bytes_to_use":2147483648,"secondary_tiers":[{"type":"fs","root_dir":"%s"}]}}' "$2")
  CUDA_VISIBLE_DEVICES=0 vllm serve "$MODEL" --revision "$1" --port "$PORT" \
    --gpu-memory-utilization "$MEM" --max-model-len 4096 --enforce-eager \
    --enable-prompt-tokens-details \
    --kv-transfer-config "$cfg" ${4:-} > "$OUT/vllm_$3.log" 2>&1 &
  wait_up "$OUT/vllm_$3.log" $!
}

ask() {  # $1 output file
  python3 - "$PORT" "$1" "$PROMPT" "$MODEL" <<'PY'
import json, sys, urllib.request, urllib.error
port, out, prompt, model = sys.argv[1:5]
body = {"model": model, "prompt": prompt, "max_tokens": 48, "temperature": 0}
req = urllib.request.Request(f"http://localhost:{port}/v1/completions",
                             json.dumps(body).encode(),
                             {"Content-Type": "application/json"})
try:
    r = json.load(urllib.request.urlopen(req, timeout=180))
    text, usage = r["choices"][0]["text"], r.get("usage")
except urllib.error.HTTPError as e:
    text, usage = f"HTTP {e.code}: {e.read().decode()[:500]}", None
except Exception as e:
    text, usage = f"ERROR: {e!r}", None
cached = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
open(out, "w").write(text + "\n\nusage: " + json.dumps(usage) + "\n")
print(f"--- {out}\n{text!r}\n(prompt tokens served from cache: {cached})\n")
PY
}

# Wait until the writer's block files are on disk and stop changing.
wait_files() {  # $1 store dir
  local prev=-1 n=0
  for _ in $(seq 1 45); do
    n=$(find "$1" -name '*.bin' 2>/dev/null | wc -l)
    [ "$n" -gt 0 ] && [ "$n" -eq "$prev" ] && break
    prev=$n; sleep 2
  done
  echo "block files on disk: $n"
  [ "$n" -gt 0 ]
}

store_listing() {  # $1 store dir, $2 output
  { echo "# directories under $1 (one per cache key)"; find "$1" -mindepth 1 -maxdepth 1 -type d
    echo "# block files: $(find "$1" -name '*.bin' | wc -l)"
    for c in "$1"/*/config.json; do [ -f "$c" ] && { echo "# $c"; cat "$c"; echo; }; done
  } > "$2"
  cat "$2"
}

# $1 run name, $2 writer revision, $3 writer extra args, $4 reader extra args
write_then_read() {
  local dir="$STORE/$1"; mkdir -p "$dir"
  echo "=== $1: writer $2 ${3:-}"
  start "$2" "$dir" "${1}_writer" "${3:-}" || exit 1
  ask "$OUT/${1}_writer.txt"
  wait_files "$dir" || echo "WARNING: writer left no block files in $dir"
  stop_all
  echo "=== $1: reader $REV_B ${4:-} (fresh process, same store)"
  start "$REV_B" "$dir" "${1}_reader" "${4:-}" || exit 1
  ask "$OUT/$1.txt"
  stop_all
  store_listing "$dir" "$OUT/${1}_store.txt"
}

echo "=== 1_B_alone: revision B, empty store"
mkdir -p "$STORE/1_B_alone"
start "$REV_B" "$STORE/1_B_alone" 1_B_alone || exit 1
ask "$OUT/1_B_alone.txt"
stop_all

write_then_read 2_B_then_B "$REV_B"
write_then_read 3_A_then_B "$REV_A"
write_then_read 4_A16_then_B "$REV_A" "--dtype float16" "--dtype bfloat16"

cat > "$OUT/SUMMARY.txt" <<EOF
Expected if the gap is real:
  1  B alone, empty store     -> "Priya Sharma", ~0 cached tokens
  2  writer B, reader B       -> "Priya Sharma", most prompt tokens cached
  3  writer A, reader B       -> NOT "Priya Sharma", most prompt tokens cached;
                                 one store directory shared by both revisions
  4  writer A fp16, reader B  -> "Priya Sharma", ~0 cached tokens;
                                 two store directories (dtype is in the key)
EOF
for f in 1_B_alone 2_B_then_B 3_A_then_B 4_A16_then_B; do
  echo "[$f] $(head -c 140 "$OUT/$f.txt" | tr '\n' ' ') | $(grep -o '"cached_tokens": [0-9]*' "$OUT/$f.txt")" >> "$OUT/SUMMARY.txt"
done
cat "$OUT/SUMMARY.txt"

tar czf fs_out.tgz "$OUT"
echo "Done. Download fs_out.tgz before destroying the instance."
