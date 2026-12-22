#!/usr/bin/env bash
# Serve a Qwen3.5 base model for the main MedTrace runs.
set -euo pipefail
KEY=${1:?model key}
GPUS=${2:-0}
TP=$(awk -F, '{print NF}' <<< "$GPUS")
MAXLEN=${MAXLEN:-32768}
EXTRA_ARGS=(--seed 0)
if [ "${TRUST_REMOTE_CODE:-0}" = "1" ]; then
  EXTRA_ARGS+=(--trust-remote-code)
fi

case "$KEY" in
  qwen3.5-4b) HF=${QWEN35_4B_MODEL_PATH:-Qwen/Qwen3.5-4B}; NAME=Qwen3.5-4B; PORT=8004 ;;
  qwen3.5-9b) HF=${QWEN35_MODEL_PATH:-Qwen/Qwen3.5-9B}; NAME=Qwen3.5-9B; PORT=8009 ;;
  *) echo "unknown model key $KEY"; exit 1 ;;
esac

CUDA_VISIBLE_DEVICES=$GPUS python3 -m vllm.entrypoints.cli.main serve "$HF" \
  --served-model-name "$NAME" \
  --host "${VLLM_HOST:-127.0.0.1}" \
  --port "$PORT" \
  --tensor-parallel-size "$TP" \
  --max-model-len "$MAXLEN" \
  --max-logprobs 20 \
  --limit-mm-per-prompt '{"image": 6}' \
  --gpu-memory-utilization 0.9 \
  "${EXTRA_ARGS[@]}"
