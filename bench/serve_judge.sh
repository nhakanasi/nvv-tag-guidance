#!/bin/bash
# Serve the local F1 judge (Qwen3-Omni-30B-A3B-Instruct, text output only) with vLLM, on this machine only.
#   bash bench/serve_judge.sh start | wait | status | stop
# Environment: JUDGE_ENV (venv with vLLM), JUDGE_CKPT (checkpoint folder), JUDGE_PORT, JUDGE_GPU_FRACTION.
# Nothing leaves the machine: it listens on 127.0.0.1, runs offline and has usage reports switched off.
R=$(cd "$(dirname "$0")/.." && pwd); W=${JUDGE_WORK:-$R/judge_server}; mkdir -p "$W/tmp" "$W/cache"
JUDGE_ENV=${JUDGE_ENV:?set JUDGE_ENV to a virtual environment with vLLM}
JUDGE_CKPT=${JUDGE_CKPT:?set JUDGE_CKPT to a local copy of Qwen/Qwen3-Omni-30B-A3B-Instruct}
PORT=${JUDGE_PORT:-18431}; PID="$W/server.pid"; LOG="$W/server.log"
up(){ curl -s --noproxy '*' -m 5 "http://127.0.0.1:$PORT/v1/models" | grep -q qwen3-omni; }
mine(){ [ -f "$PID" ] && grep -qa -- "$JUDGE_CKPT" "/proc/$(cat "$PID")/cmdline" 2>/dev/null; }
case "$1" in
start)
  mine && { echo "already running, pid $(cat "$PID")"; exit 0; }
  export TMPDIR="$W/tmp" VLLM_RPC_BASE_PATH="$W/tmp" XDG_CACHE_HOME="$W/cache" VLLM_CACHE_ROOT="$W/cache/vllm" HF_HOME="$W/cache/hf"
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
  # A system-wide flash_attn or flashinfer_cubin may not match this environment (import crash, version mismatch).
  # Hide them here only, and use vLLM's own attention, sampling and expert layers, which need neither. flashinfer would
  # otherwise fetch GPU files from the internet, so its download address points to an empty local path.
  mkdir -p "$W/hide"; echo 'import sys; sys.modules.update({"flash_attn": None, "flashinfer_cubin": None})' > "$W/hide/sitecustomize.py"
  export VLLM_USE_FLASHINFER_SAMPLER=0 FLASHINFER_WORKSPACE_BASE="$W/cache" FLASHINFER_CUBINS_REPOSITORY="$W/no-downloads"
  export PYTHONPATH="$W/hide${PYTHONPATH:+:$PYTHONPATH}"
  cd "$W" || exit 1
  setsid nohup "$JUDGE_ENV/bin/python" "$JUDGE_ENV/bin/vllm" serve "$JUDGE_CKPT" --served-model-name qwen3-omni-30b-a3b-instruct \
    --host 127.0.0.1 --port "$PORT" --dtype bfloat16 --attention-backend FLASH_ATTN --kernel-config '{"moe_backend":"triton"}' --max-model-len 8192 --max-num-seqs 256 \
    --gpu-memory-utilization "${JUDGE_GPU_FRACTION:-0.80}" --limit-mm-per-prompt '{"audio":1,"image":0,"video":0}' \
    --api-server-count "${JUDGE_API_SERVERS:-8}" --seed 0 > "$LOG" 2>&1 < /dev/null &
  echo $! > "$PID"; echo "started, pid $(cat "$PID"), log $LOG";;
wait) for _ in $(seq "${2:-45}"); do up && { echo ready; exit 0; }; mine || { echo "server stopped:"; tail -30 "$LOG"; exit 1; }; sleep 1; done
  echo "still loading"; tail -3 "$LOG"; exit 2;;
status) mine && echo "running, pid $(cat "$PID")" || echo "not running"; up && echo "answering on port $PORT";;
stop) mine || { echo "not running"; exit 0; }; p=$(cat "$PID"); kill "$p"  # only the server started here
  for _ in $(seq 40); do kill -0 "$p" 2>/dev/null || { rm "$PID"; echo stopped; exit 0; }; sleep 1; done; echo "pid $p is still stopping"; exit 1;;
*) echo "usage: $0 start|wait|status|stop"; exit 2;;
esac
