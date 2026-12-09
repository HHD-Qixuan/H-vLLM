#!/usr/bin/env bash
# Portable Docker lifecycle launcher for Qwen4-35B-A3B-NVFP4 + DFlash2
# on 2x RTX 2080 Ti 22GB (SM75, TP2) with optional PLE PageCache warming.
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON_BIN=${PYTHON_BIN:-python3}
DOCKER_BIN=${DOCKER_BIN:-docker}

cmd=${1:-help}
cfg=${2:-}

load_cfg() {
  if [[ -n "$cfg" ]]; then
    [[ -f "$cfg" ]] || { echo "Config file not found: $cfg" >&2; exit 1; }
    # shellcheck source=/dev/null
    source "$cfg"
  fi
  CONTAINER_NAME=${CONTAINER_NAME:-vllm-qwen4-2x2080ti}
  GPU_DEVICES=${GPU_DEVICES:-"0,1"}
  HOST=${HOST:-127.0.0.1}
  PORT=${PORT:-8080}
}

stop_srv() {
  load_cfg
  if "$DOCKER_BIN" ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
    "$DOCKER_BIN" stop --time 15 "$CONTAINER_NAME" >/dev/null 2>&1 || true
    "$DOCKER_BIN" rm --force "$CONTAINER_NAME" >/dev/null 2>&1 || true
  fi
}

status_srv() {
  load_cfg
  "$DOCKER_BIN" ps -a --filter "name=^/${CONTAINER_NAME}$" --format "table {{.Names}}\t{{.Status}}\t{{.Image}}"
  nvidia-smi --id="$GPU_DEVICES" --query-gpu=index,memory.used,memory.total,power.draw,power.limit,temperature.gpu --format=csv
  free -h
}

health_srv() {
  load_cfg
  if ! "$DOCKER_BIN" ps --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
    echo "UNHEALTHY: container $CONTAINER_NAME is not running" >&2
    return 1
  fi
  local resp
  if ! resp=$(curl --noproxy '*' -sf "http://127.0.0.1:${PORT}/v1/models"); then
    echo "UNHEALTHY: http://127.0.0.1:${PORT}/v1/models unreachable" >&2
    return 1
  fi
  echo "HEALTHY: $resp"
  if [[ -n "${MODEL_DIR:-}" && -d "${MODEL_DIR:-}" ]]; then
    "$PYTHON_BIN" "$ROOT/tools/warm_ple_pagecache.py" \
      --model-dir "$MODEL_DIR" \
      ${DRAFT_DIR:+--draft-dir "$DRAFT_DIR"} \
      --check-only || true
  fi
}

warm_ple_srv() {
  load_cfg
  : "${MODEL_DIR:?MODEL_DIR must be set via config or environment}"
  "$PYTHON_BIN" "$ROOT/tools/warm_ple_pagecache.py" \
    --model-dir "$MODEL_DIR" \
    ${DRAFT_DIR:+--draft-dir "$DRAFT_DIR"}
}

start_srv() {
  [[ -n "$cfg" && -f "$cfg" ]] || {
    echo "Usage: $0 start <config.env>" >&2
    echo "Template: $ROOT/tools/qwen4_2x2080ti_opt.env.example" >&2
    exit 1
  }
  load_cfg

  : "${DOCKER_IMAGE:?DOCKER_IMAGE is required in config}"
  : "${MODEL_DIR:?MODEL_DIR is required in config}"
  : "${DRAFT_DIR:?DRAFT_DIR is required in config}"
  [[ -d "$MODEL_DIR" ]] || { echo "MODEL_DIR does not exist: $MODEL_DIR" >&2; exit 1; }
  [[ -d "$DRAFT_DIR" ]] || { echo "DRAFT_DIR does not exist: $DRAFT_DIR" >&2; exit 1; }

  CACHE_DIR=${CACHE_DIR:-"$ROOT/cache/qwen4"}
  CACHE_DIR=$(mkdir -p "$CACHE_DIR" && cd -- "$CACHE_DIR" && pwd)
  MODEL_DIR=$(cd -- "$MODEL_DIR" && pwd)
  DRAFT_DIR=$(cd -- "$DRAFT_DIR" && pwd)

  SERVED_NAME=${SERVED_NAME:-"qwen4-35b-a3b-nvfp4"}
  TP_SIZE=${TP_SIZE:-2}
  GPU_UTIL=${GPU_UTIL:-0.95}
  MAX_MODEL_LEN=${MAX_MODEL_LEN:-262144}
  MAX_NUM_SEQS=${MAX_NUM_SEQS:-4}
  MAX_BATCHED_TOKENS=${MAX_BATCHED_TOKENS:-8192}
  LONG_PREFILL_TOKEN_THRESHOLD=${LONG_PREFILL_TOKEN_THRESHOLD:-8192}
  PLE_PLACEMENT=${PLE_PLACEMENT:-ssd}
  SPEC_TOKENS=${SPEC_TOKENS:-7}
  DRAFT_ATTN_BACKEND=${DRAFT_ATTN_BACKEND:-TRITON_ATTN}
  DRAFT_KV_DTYPE=${DRAFT_KV_DTYPE:-float16}
  DRAFT_SAMPLE_METHOD=${DRAFT_SAMPLE_METHOD:-greedy}
  KV_CACHE_LAYOUT=${KV_CACHE_LAYOUT:-BLHNC}
  CUDAGRAPH_CONFIG=${CUDAGRAPH_CONFIG:-'{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'}
  ADDITIONAL_CONFIG=${ADDITIONAL_CONFIG:-'{"gdn_prefill_backend":"flashqla_legacy"}'}
  ENABLE_PREFIX_CACHING=${ENABLE_PREFIX_CACHING:-1}
  LANGUAGE_MODEL_ONLY=${LANGUAGE_MODEL_ONLY:-0}
  START_TIMEOUT=${START_TIMEOUT:-600}
  LOG_DIR=${LOG_DIR:-"$ROOT/logs"}

  mkdir -p "$LOG_DIR"
  LOG_FILE="$LOG_DIR/${CONTAINER_NAME}.log"
  : > "$LOG_FILE"

  stop_srv

  # Resolve PCI-bus-ordered GPU UUIDs so heterogeneous hosts isolate the selected GPUs cleanly.
  IFS=, read -r -a indices <<< "$GPU_DEVICES"
  uuids=()
  for idx in "${indices[@]}"; do
    u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader --id "$idx")
    uuids+=("$u")
  done
  gpu_uuids=$(IFS=,; printf '%s' "${uuids[*]}")

  SPEC_JSON=$("$PYTHON_BIN" - "$SPEC_TOKENS" "$DRAFT_DIR" "$DRAFT_ATTN_BACKEND" "$DRAFT_KV_DTYPE" "$DRAFT_SAMPLE_METHOD" "${DISABLE_PADDED_DRAFTER:-0}" "${USE_LOCAL_ARGMAX:-0}" "${DRAFT_TP_SIZE:-}" <<'PY'
import json, sys
toks, model, backend, kv, sample, dis_pad, local_argmax, draft_tp = sys.argv[1:]
cfg = {
    "method": "dflash",
    "num_speculative_tokens": int(toks),
    "model": model,
    "attention_backend": backend,
    "kv_cache_dtype": kv,
    "draft_sample_method": sample,
}
if dis_pad == "1":
    cfg["disable_padded_drafter_batch"] = True
if local_argmax == "1":
    cfg["use_local_argmax_reduction"] = True
if draft_tp:
    cfg["draft_tensor_parallel_size"] = int(draft_tp)
print(json.dumps(cfg, separators=(",", ":")))
PY
)

  DOCKER_OPTS=(
    --name "$CONTAINER_NAME"
    --network host
    --ipc=host
    --init
    --gpus "\"device=$gpu_uuids\""
    --env "CUDA_VISIBLE_DEVICES=$gpu_uuids"
    --env "CUDA_DEVICE_ORDER=PCI_BUS_ID"
    --env "PYTHONUNBUFFERED=1"
    --env "HOME=/tmp"
    --env "XDG_CACHE_HOME=$CACHE_DIR"
    --env "VLLM_CACHE_ROOT=$CACHE_DIR/vllm"
    --env "FLASHINFER_WORKSPACE_BASE=$CACHE_DIR"
    --env "TORCHINDUCTOR_CACHE_DIR=$CACHE_DIR/torchinductor"
    --env "TRITON_CACHE_DIR=$CACHE_DIR/triton"
    --env "VLLM_KV_CACHE_LAYOUT=$KV_CACHE_LAYOUT"
    --env "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=${SPARSE_INDEXER_MAX_LOGITS_MB:-128}"
    -v "$MODEL_DIR:$MODEL_DIR:ro"
    -v "$DRAFT_DIR:$DRAFT_DIR:ro"
    -v "$CACHE_DIR:$CACHE_DIR"
  )

  if [[ -n "${EXTRA_ENVS:-}" ]]; then
    for kv in $EXTRA_ENVS; do
      DOCKER_OPTS+=(--env "$kv")
    done
  fi

  VLLM_ARGS=(
    --host "$HOST"
    --port "$PORT"
    --model "$MODEL_DIR"
    --served-model-name "$SERVED_NAME"
    --dtype half
    --tensor-parallel-size "$TP_SIZE"
    --generation-config auto
    --gpu-memory-utilization "$GPU_UTIL"
    --max-model-len "$MAX_MODEL_LEN"
    --enable-chunked-prefill
    --max-num-seqs "$MAX_NUM_SEQS"
    --max-num-batched-tokens "$MAX_BATCHED_TOKENS"
    --trust-remote-code
    --quantization modelopt_mixed
    --kv-cache-dtype fp8
    --moe-backend marlin
    --kernel-config.enable_jit_warmup=false
    --no-enable-extensible-kv-cache
    --reasoning-parser qwen4
    --tool-call-parser qwen4
    --enable-auto-tool-choice
    --enable-prompt-tokens-details
    --per-request-spec-decode-metrics detailed
    --additional-config "$ADDITIONAL_CONFIG"
    --speculative-config "$SPEC_JSON"
    --compilation-config "$CUDAGRAPH_CONFIG"
  )

  if [[ "$PLE_PLACEMENT" == "ram" ]]; then
    VLLM_ARGS+=(--engram-config '{"cpu_offload":true,"disk_offload":false}')
  else
    VLLM_ARGS+=(--engram-config '{"disk_offload":true}')
  fi

  if [[ -n "$LONG_PREFILL_TOKEN_THRESHOLD" && "$LONG_PREFILL_TOKEN_THRESHOLD" != "0" ]]; then
    VLLM_ARGS+=(--long-prefill-token-threshold "$LONG_PREFILL_TOKEN_THRESHOLD")
  fi

  if [[ "$ENABLE_PREFIX_CACHING" == "1" ]]; then
    VLLM_ARGS+=(--enable-prefix-caching)
  else
    VLLM_ARGS+=(--no-enable-prefix-caching)
  fi

  if [[ "$LANGUAGE_MODEL_ONLY" == "1" ]]; then
    VLLM_ARGS+=(--language-model-only)
  else
    VLLM_ARGS+=(--mm-processor-kwargs '{"size":{"shortest_edge":65536,"longest_edge":1048576}}')
  fi

  if [[ "${ENABLE_HC_SP:-0}" == "1" ]]; then
    VLLM_ARGS+=(--enable-hc-sp)
  fi

  if [[ -n "${EXTRA_VLLM_ARGS:-}" ]]; then
    # shellcheck disable=SC2206
    extra_arr=($EXTRA_VLLM_ARGS)
    VLLM_ARGS+=("${extra_arr[@]}")
  fi

  echo "[serve_qwen4] Starting $CONTAINER_NAME on GPUs=$GPU_DEVICES ($gpu_uuids), PLE=$PLE_PLACEMENT, image=$DOCKER_IMAGE" | tee -a "$LOG_FILE"
  echo "[serve_qwen4] VLLM_ARGS: ${VLLM_ARGS[*]}" >> "$LOG_FILE"

  "$DOCKER_BIN" run -d "${DOCKER_OPTS[@]}" "$DOCKER_IMAGE" "${VLLM_ARGS[@]}" >> "$LOG_FILE" 2>&1
  nohup "$DOCKER_BIN" logs -f "$CONTAINER_NAME" >> "$LOG_FILE" 2>&1 &
  LOG_PID=$!

  local t0=$SECONDS min_avail_mb=999999 max_swap_mb=0
  while (( SECONDS - t0 < START_TIMEOUT )); do
    if ! "$DOCKER_BIN" ps --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
      kill "$LOG_PID" 2>/dev/null || true
      echo "[serve_qwen4] ERROR: container exited prematurely" >&2
      tail -n 60 "$LOG_FILE" >&2
      exit 1
    fi
    avail_kb=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
    swap_tot=$(awk '/^SwapTotal:/{print $2}' /proc/meminfo)
    swap_free=$(awk '/^SwapFree:/{print $2}' /proc/meminfo)
    avail_mb=$((avail_kb / 1024))
    swap_mb=$(((swap_tot - swap_free) / 1024))
    (( avail_mb < min_avail_mb )) && min_avail_mb=$avail_mb
    (( swap_mb > max_swap_mb )) && max_swap_mb=$swap_mb

    if curl --noproxy '*' -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
      elapsed=$((SECONDS - t0))
      echo "[serve_qwen4] READY in ${elapsed}s | min_MemAvailable=${min_avail_mb} MiB | max_SwapUsed=${max_swap_mb} MiB" | tee -a "$LOG_FILE"
      kill "$LOG_PID" 2>/dev/null || true
      grep -E "Available KV cache memory|GPU KV cache size|maximum concurrency|Initialized PLE|Model loading took|Graph capturing" "$LOG_FILE" | tail -n 15 || true
      if [[ "$PLE_PLACEMENT" == "ssd" && "${WARM_PLE_PAGECACHE:-1}" == "1" ]]; then
        "$PYTHON_BIN" "$ROOT/tools/warm_ple_pagecache.py" \
          --model-dir "$MODEL_DIR" \
          --draft-dir "$DRAFT_DIR" | tee -a "$LOG_FILE" || true
      fi
      return 0
    fi
    sleep 3
  done

  kill "$LOG_PID" 2>/dev/null || true
  echo "[serve_qwen4] TIMEOUT after ${START_TIMEOUT}s" >&2
  tail -n 60 "$LOG_FILE" >&2
  exit 1
}

case "$cmd" in
  start) start_srv ;;
  stop) stop_srv ;;
  status) status_srv ;;
  health) health_srv ;;
  warm-ple) warm_ple_srv ;;
  *)
    echo "Usage: $0 {start <config.env>|stop [config.env]|status [config.env]|health [config.env]|warm-ple [config.env]}" >&2
    exit 1
    ;;
esac
