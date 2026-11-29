#!/usr/bin/env bash
# nixl_pd_repro.sh — cross-revision KV transfer in vLLM prefill/decode (NIXL).
#
# A prefill (P) instance and a decode (D) instance are started from the same
# model ID. P computes the prompt's KV and D pulls it over NIXL. Before the
# pull, D checks a "compatibility hash" against P. That hash covers the vLLM
# version, model ID, dtype, KV heads, head size, layers and attention backend
# (and the revision of a speculative-decoding draft model), but not the main
# model's revision. So two revisions of one model ID pass the check.
#
# Runs (fresh servers each time):
#   1_B_alone.txt          revision B, no P/D                    -> control
#   2_pd_B_to_B.txt        P = B, D = B                          -> P/D works
#   3_pd_A_to_B.txt        P = A, D = B                          -> the bug
#   4_pd_dtype_mismatch.txt P = A (float16), D = B (bfloat16)    -> check works
#                                                                  for dtype
#
# Needs one Linux GPU with 24 GB or more (both instances share it, as in
# vLLM's own NIXL accuracy test) or two GPUs, vLLM with NIXL installed
# (e.g. the vllm/vllm-openai image; otherwise `pip install nixl`), and
# HF_TOKEN if amitrajula/kvskew-demo is private.
#
#   bash nixl_pd_repro.sh 2>&1 | tee nixl.log
#
# Writes everything to ./nixl_out/ and packs it into nixl_out.tgz.
set -uo pipefail

MODEL=amitrajula/kvskew-demo
REV_A=9f5fb381869af92331669c76bc0fab55d6ce2d63   # Qwen2-0.5B weights
REV_B=6f54247043512e1226da692eec6bde78ab1f3f8a   # Qwen2.5-0.5B-Instruct weights
OUT=nixl_out
P_PORT=8100; D_PORT=8200
NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
P_GPU=0; D_GPU=$(( NGPU > 1 ? 1 : 0 ))
MEM=${GPU_MEMORY_UTILIZATION:-0.3}
mkdir -p "$OUT"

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
  python3 -c "import nixl; print('nixl importable')" || echo "nixl NOT importable: pip install nixl"
  pip list 2>/dev/null | grep -i -E "^(vllm|nixl)" || true
  echo "GPUs: $NGPU  (P on GPU $P_GPU, D on GPU $D_GPU)"
} > "$OUT/versions.txt" 2>&1
cat "$OUT/versions.txt"
python3 -c "import nixl" 2>/dev/null || { echo "Install NIXL first (pip install nixl)."; exit 1; }

# vLLM renames its engine process to "VLLM::EngineCore", which "vllm serve"
# does not match, so kill both and wait until the GPUs are actually free.
stop_all() {
  pkill -f "vllm serve" 2>/dev/null; pkill -f "^VLLM::" 2>/dev/null
  for _ in $(seq 1 30); do
    sleep 2
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    [ "${used:-0}" -lt 1000 ] && return 0
  done
  pkill -9 -f "vllm serve" 2>/dev/null; pkill -9 -f "^VLLM::" 2>/dev/null; sleep 5
}

# Pre-flight: both GPUs must be free. Hosted vLLM templates often restart
# their own server under supervisord, which silently takes ~90% of a GPU.
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
if [ "${USED:-0}" -gt 1000 ]; then
  echo "A GPU already has ${USED} MiB in use. Free it first, e.g.:"
  echo "  supervisorctl stop all; pkill -f 'vllm serve'; sleep 10; nvidia-smi"
  nvidia-smi --query-gpu=index,memory.used --format=csv
  ps aux | grep -E "vllm|supervisor" | grep -v grep | cut -c1-160
  exit 1
fi
trap 'pkill -f "vllm serve" 2>/dev/null; pkill -f "^VLLM::" 2>/dev/null' EXIT

wait_up() {  # $1 port, $2 log, $3 server pid
  for _ in $(seq 1 180); do
    curl -sf "localhost:$1/v1/models" >/dev/null && return 0
    if ! kill -0 "$3" 2>/dev/null; then
      echo "server on port $1 exited during startup; last error lines from $2:"
      grep -n -i -E "error|exception|out of memory" "$2" | tail -n 15
      return 1
    fi
    sleep 5
  done
  echo "server on port $1 did not start in 15 min; see $2"; return 1
}

# $1 role (kv_producer|kv_consumer|none), $2 revision, $3 port, $4 gpu,
# $5 side-channel port, $6 log name, $7 extra args
start() {
  local kv=""
  if [ "$1" != none ]; then
    kv="--kv-transfer-config {\"kv_connector\":\"NixlConnector\",\"kv_role\":\"$1\"}"
  fi
  CUDA_VISIBLE_DEVICES=$4 UCX_NET_DEVICES=all VLLM_NIXL_SIDE_CHANNEL_PORT=$5 \
  VLLM_PORT=$(( $3 + 10000 )) \
    vllm serve "$MODEL" --revision "$2" --port "$3" \
      --gpu-memory-utilization "$MEM" --max-model-len 4096 --enforce-eager \
      $kv ${7:-} > "$OUT/vllm_$6.log" 2>&1 &
  wait_up "$3" "$OUT/vllm_$6.log" $!
}

# Plain request to one server (control).
ask_direct() {  # $1 port, $2 output file
  python3 - "$1" "$2" "$PROMPT" "$MODEL" <<'PY'
import json, sys, urllib.request
port, out, prompt, model = sys.argv[1:5]
body = {"model": model, "prompt": prompt, "max_tokens": 48, "temperature": 0}
req = urllib.request.Request(f"http://localhost:{port}/v1/completions",
                             json.dumps(body).encode(),
                             {"Content-Type": "application/json"})
r = json.load(urllib.request.urlopen(req))
text = r["choices"][0]["text"]
open(out, "w").write(text + "\n\nusage: " + json.dumps(r.get("usage")) + "\n")
print(f"--- {out}\n{text!r}\n")
PY
}

# Prefill on P (max_tokens=1, do_remote_decode), then decode on D with the
# kv_transfer_params P returns. Same flow as vLLM's toy_proxy_server.py.
ask_pd() {  # $1 output file
  python3 - "$P_PORT" "$D_PORT" "$1" "$PROMPT" "$MODEL" <<'PY'
import json, sys, uuid, urllib.request, urllib.error
p_port, d_port, out, prompt, model = sys.argv[1:6]
rid = str(uuid.uuid4())
def post(port, body):
    req = urllib.request.Request(
        f"http://localhost:{port}/v1/completions", json.dumps(body).encode(),
        {"Content-Type": "application/json", "X-Request-Id": rid})
    return json.load(urllib.request.urlopen(req, timeout=180))
base = {"model": model, "prompt": prompt, "temperature": 0, "stream": False}
try:
    p = post(p_port, dict(base, max_tokens=1, kv_transfer_params={
        "do_remote_decode": True, "do_remote_prefill": False,
        "remote_engine_id": None, "remote_block_ids": None,
        "remote_host": None, "remote_port": None}))
    params = p.get("kv_transfer_params") or {}
    d = post(d_port, dict(base, max_tokens=48, kv_transfer_params=params))
    text = d["choices"][0]["text"]
    usage = d.get("usage")
except urllib.error.HTTPError as e:
    text, usage, params = f"HTTP {e.code}: {e.read().decode()[:500]}", None, {}
except Exception as e:
    text, usage, params = f"ERROR: {e!r}", None, {}
open(out, "w").write(text + "\n\nusage: " + json.dumps(usage)
                     + "\nkv_transfer_params from P: " + json.dumps(params) + "\n")
print(f"--- {out}\n{text!r}\n")
PY
}

handshake_lines() {  # $1 D log, $2 output
  grep -E "NIXL compatibility (check passed|hash mismatch)" "$1" \
    | tail -n 20 > "$2"
  [ -s "$2" ] || echo "(no handshake lines found; check $1)" > "$2"
  cat "$2"
}

echo "=== 1. control: revision B alone, no P/D"
start none "$REV_B" "$D_PORT" "$D_GPU" 5659 B_alone || exit 1
ask_direct "$D_PORT" "$OUT/1_B_alone.txt"
stop_all

echo "=== 2. P/D, same revision (B -> B)"
start kv_producer "$REV_B" "$P_PORT" "$P_GPU" 5559 P_B_run2 || exit 1
start kv_consumer "$REV_B" "$D_PORT" "$D_GPU" 5659 D_B_run2 || exit 1
ask_pd "$OUT/2_pd_B_to_B.txt"
handshake_lines "$OUT/vllm_D_B_run2.log" "$OUT/2_handshake.txt"
stop_all

echo "=== 3. P/D, cross revision (A -> B)  <- the bug"
start kv_producer "$REV_A" "$P_PORT" "$P_GPU" 5559 P_A_run3 || exit 1
start kv_consumer "$REV_B" "$D_PORT" "$D_GPU" 5659 D_B_run3 || exit 1
ask_pd "$OUT/3_pd_A_to_B.txt"
handshake_lines "$OUT/vllm_D_B_run3.log" "$OUT/3_handshake.txt"
stop_all

echo "=== 4. positive control: P = A in float16, D = B in bfloat16"
start kv_producer "$REV_A" "$P_PORT" "$P_GPU" 5559 P_A_fp16_run4 "--dtype float16" || exit 1
start kv_consumer "$REV_B" "$D_PORT" "$D_GPU" 5659 D_B_bf16_run4 "--dtype bfloat16" || exit 1
ask_pd "$OUT/4_pd_dtype_mismatch.txt"
handshake_lines "$OUT/vllm_D_B_bf16_run4.log" "$OUT/4_handshake.txt"
stop_all

echo "=== compatibility hashes D accepted (run 3 should show P's hash accepted)"
grep -H -o -E "NIXL compatibility check passed \(hash: [0-9a-f]+\)" "$OUT"/vllm_D_*.log \
  | tee "$OUT/compat_hashes.txt"

cat > "$OUT/SUMMARY.txt" <<EOF
Expected if the gap is real:
  1  B alone            -> answers "Priya Sharma"
  2  P/D B -> B         -> "Priya Sharma"; D log: compatibility check passed
  3  P/D A -> B         -> D log: compatibility check PASSED, answer is NOT "Priya Sharma"
  4  P/D fp16 -> bf16   -> D log: compatibility hash MISMATCH (the check works for dtype)
EOF
for f in 1_B_alone 2_pd_B_to_B 3_pd_A_to_B 4_pd_dtype_mismatch; do
  echo "[$f] $(head -c 160 "$OUT/$f.txt" | tr '\n' ' ')" >> "$OUT/SUMMARY.txt"
done
cat "$OUT/SUMMARY.txt"

tar czf nixl_out.tgz "$OUT"
echo "Done. Download nixl_out.tgz before destroying the instance."
