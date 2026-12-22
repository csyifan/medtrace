#!/usr/bin/env bash
# Serve N replicas of the frozen base model (one per GPU) for the re-perception reward and data annotation.
#   N=8 BASE_PORT=8100 bash scripts/rl/launch_verifiers.sh
# Then put the printed URLs into configs/rl.yaml: verifier.base_urls.
set -euo pipefail
MODEL=${MODEL:-Qwen/Qwen3.5-9B}
NAME=${NAME:-Qwen3.5-9B}
N=${N:-8}
BASE_PORT=${BASE_PORT:-8100}
GPU_OFFSET=${GPU_OFFSET:-0}
MAXLEN=${MAXLEN:-32768}
LOG_DIR=${LOG_DIR:-${TWI_LOGS:-logs}}
HOST=${VLLM_HOST:-127.0.0.1}
EXTRA_ARGS=(--seed 0)
if [ "${TRUST_REMOTE_CODE:-0}" = "1" ]; then
  EXTRA_ARGS+=(--trust-remote-code)
fi
mkdir -p "$LOG_DIR"
for i in $(seq 0 $((N - 1))); do
  CUDA_VISIBLE_DEVICES=$((GPU_OFFSET + i)) nohup python3 -m vllm.entrypoints.cli.main serve "$MODEL" \
    --served-model-name "$NAME" \
    --host "$HOST" \
    --port $((BASE_PORT + i)) \
    --max-model-len "$MAXLEN" \
    --max-logprobs 20 \
    --limit-mm-per-prompt '{"image": 6}' \
    --gpu-memory-utilization 0.9 \
    "${EXTRA_ARGS[@]}" > "$LOG_DIR/verifier_$i.log" 2>&1 &
done
if [ "$HOST" = 0.0.0.0 ]; then
  HOST=$(hostname -f 2>/dev/null || hostname)
fi
printf 'verifier.base_urls: ['
for i in $(seq 0 $((N - 1))); do
  printf 'http://%s:%d/v1' "$HOST" $((BASE_PORT + i))
  [ "$i" -lt $((N - 1)) ] && printf ', '
done
printf ']\n'
echo "wait until 'curl http://$HOST:$BASE_PORT/v1/models' answers, then run scripts/check_backend.py on one replica"
