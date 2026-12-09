#!/usr/bin/env bash
# sglang_hicache_repro.sh — cross-revision KV reuse through SGLang HiCache's
# storage layer (L3), using the built-in "file" backend.
#
# HiCache writes KV pages to storage under keys made of a page hash (token
# IDs, chained) plus a suffix built from the served model name, the page
# format, the KV dtype and the parallel ranks (HiCacheFile._init_config_suffix
# and storage_model_name in managers/cache_controller.py). The model revision
# is not part of the key, so a server started later from another revision of
# the same model ID finds and loads the earlier revision's pages.
#
# Each run starts a writer server, sends the prompt, waits until pages are in
# storage, stops it, then starts a fresh reader server (empty GPU and host
# caches) on the same storage directory and sends the same prompt. The
# response's meta_info.cached_tokens_details says how many prompt tokens came
# from storage.
#
#   1_B_alone.txt        revision B, empty storage                 -> control
#   2_B_then_B.txt       writer B, reader B                        -> reuse works
#   3_A_then_B.txt       writer A, reader B                        -> the bug
#   4_A16_then_B.txt     writer A in float16, reader B bfloat16    -> key works
#                                                                     for dtype
#
# Needs one Linux GPU with 16 GB or more, a recent SGLang (e.g. the
# lmsysorg/sglang image), and HF_TOKEN if amitrajula/kvskew-demo is private.
#
#   bash sglang_hicache_repro.sh 2>&1 | tee sglang.log
#
# Writes everything to ./sglang_out/ and packs it into sglang_out.tgz.
set -uo pipefail

MODEL=amitrajula/kvskew-demo
REV_A=9f5fb381869af92331669c76bc0fab55d6ce2d63   # Qwen2-0.5B weights
REV_B=6f54247043512e1226da692eec6bde78ab1f3f8a   # Qwen2.5-0.5B-Instruct weights
OUT=sglang_out
STORE=$PWD/sglang_store
PORT=30100
MEM=${MEM_FRACTION_STATIC:-0.5}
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
  python3 -c "import sglang; print('sglang', sglang.__version__)"
  python3 -c "import torch; print('torch', torch.__version__)"
} > "$OUT/versions.txt" 2>&1
cat "$OUT/versions.txt"
python3 -c "import sglang" 2>/dev/null || { echo "SGLang is not installed."; exit 1; }

stop_all() {
  pkill -f "sglang.launch_server" 2>/dev/null; pkill -f "^sglang::" 2>/dev/null
  for _ in $(seq 1 30); do
    sleep 2
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    [ "${used:-0}" -lt 1000 ] && return 0
  done
  pkill -9 -f "sglang.launch_server" 2>/dev/null; pkill -9 -f "^sglang::" 2>/dev/null; sleep 5
}
trap 'pkill -f "sglang.launch_server" 2>/dev/null; pkill -f "^sglang::" 2>/dev/null' EXIT

USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
if [ "${USED:-0}" -gt 1000 ]; then
  echo "A GPU already has ${USED} MiB in use. Free it first, e.g.:"
  echo "  supervisorctl stop all; pkill -f sglang; pkill -f 'vllm serve'; sleep 10; nvidia-smi"
  exit 1
fi

wait_up() {  # $1 log, $2 server pid
  for _ in $(seq 1 180); do
    curl -sf "localhost:$PORT/v1/models" >/dev/null && return 0
    if ! kill -0 "$2" 2>/dev/null; then
      echo "server exited during startup; last error lines from $1:"
      grep -n -i -E "error|exception|out of memory|unrecognized" "$1" | tail -n 15
      return 1
    fi
    sleep 5
  done
  echo "server did not start in 15 min; see $1"; return 1
}

# $1 revision, $2 storage dir, $3 log name, $4 extra args
start() {
  CUDA_VISIBLE_DEVICES=0 SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR="$2" \
    python3 -m sglang.launch_server --model-path "$MODEL" --revision "$1" \
      --port "$PORT" --mem-fraction-static "$MEM" --context-length 4096 --enable-cache-report \
      --enable-hierarchical-cache --hicache-storage-backend file \
      --hicache-write-policy write_through \
      --hicache-storage-prefetch-policy wait_complete \
      ${4:-} > "$OUT/sglang_$3.log" 2>&1 &
  wait_up "$OUT/sglang_$3.log" $!
}

ask() {  # $1 output file
  python3 - "$PORT" "$1" "$PROMPT" <<'PY'
import json, sys, urllib.request, urllib.error
port, out, prompt = sys.argv[1:4]
body = {"text": prompt,
        "sampling_params": {"max_new_tokens": 48, "temperature": 0}}
req = urllib.request.Request(f"http://localhost:{port}/generate",
                             json.dumps(body).encode(),
                             {"Content-Type": "application/json"})
try:
    r = json.load(urllib.request.urlopen(req, timeout=300))
    text, meta = r.get("text", ""), r.get("meta_info", {})
except urllib.error.HTTPError as e:
    text, meta = f"HTTP {e.code}: {e.read().decode()[:500]}", {}
except Exception as e:
    text, meta = f"ERROR: {e!r}", {}
keep = {k: meta.get(k) for k in
        ("prompt_tokens", "cached_tokens", "cached_tokens_details")}
open(out, "w").write(text + "\n\nmeta_info: " + json.dumps(keep) + "\n")
print(f"--- {out}\n{text!r}\n{json.dumps(keep)}\n")
PY
}

# Wait until the writer's pages are in storage and stop changing.
wait_files() {  # $1 storage dir
  local prev=-1 n=0
  for _ in $(seq 1 45); do
    n=$(find "$1" -type f 2>/dev/null | wc -l)
    [ "$n" -gt 0 ] && [ "$n" -eq "$prev" ] && break
    prev=$n; sleep 2
  done
  echo "files in storage: $n"
  [ "$n" -gt 0 ]
}

store_listing() {  # $1 storage dir, $2 output
  { echo "# files in $1: $(find "$1" -type f | wc -l)"
    echo "# distinct key suffixes (the part after the page hash):"
    find "$1" -type f -printf '%f\n' | sed -E 's/^[0-9a-f]+//' | sort | uniq -c
  } > "$2"
  cat "$2"
}

# $1 run name, $2 writer revision, $3 writer extra args, $4 reader extra args
write_then_read() {
  local dir="$STORE/$1"; mkdir -p "$dir"
  echo "=== $1: writer $2 ${3:-}"
  start "$2" "$dir" "${1}_writer" "${3:-}" || exit 1
  ask "$OUT/${1}_writer.txt"
  wait_files "$dir" || echo "WARNING: writer left no pages in $dir"
  stop_all
  echo "=== $1: reader $REV_B ${4:-} (fresh process, same storage)"
  start "$REV_B" "$dir" "${1}_reader" "${4:-}" || exit 1
  ask "$OUT/$1.txt"
  stop_all
  store_listing "$dir" "$OUT/${1}_store.txt"
}

echo "=== 1_B_alone: revision B, empty storage"
mkdir -p "$STORE/1_B_alone"
start "$REV_B" "$STORE/1_B_alone" 1_B_alone || exit 1
ask "$OUT/1_B_alone.txt"
stop_all

write_then_read 2_B_then_B "$REV_B"
write_then_read 3_A_then_B "$REV_A"
write_then_read 4_A16_then_B "$REV_A" "--dtype float16" "--dtype bfloat16"

cat > "$OUT/SUMMARY.txt" <<EOF
Expected if the gap is real:
  1  B alone, empty storage   -> "Priya Sharma", no storage tokens
  2  writer B, reader B       -> "Priya Sharma", most prompt tokens from storage
  3  writer A, reader B       -> NOT "Priya Sharma", most prompt tokens from storage;
                                 one key suffix shared by both revisions
  4  writer A fp16, reader B  -> "Priya Sharma", no storage tokens;
                                 two key suffixes (dtype is in the key)
EOF
for f in 1_B_alone 2_B_then_B 3_A_then_B 4_A16_then_B; do
  echo "[$f] $(head -c 120 "$OUT/$f.txt" | tr '\n' ' ') | $(grep -o 'meta_info: .*' "$OUT/$f.txt")" >> "$OUT/SUMMARY.txt"
done
cat "$OUT/SUMMARY.txt"

tar czf sglang_out.tgz "$OUT"
echo "Done. Download sglang_out.tgz before destroying the instance."
