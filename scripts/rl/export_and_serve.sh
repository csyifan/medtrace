#!/usr/bin/env bash
# verl FSDP checkpoint -> Hugging Face directory -> vLLM server for evaluation.
#   bash scripts/rl/export_and_serve.sh checkpoints/medtrace/global_step_80/actor ckpt_hf/medtrace medtrace 8013 0
# The MedTrace evaluation entry in configs/models.yaml uses port 8013 by default.
#   python scripts/run.py --bench medframeqa --model medtrace --method obs_answer
set -euo pipefail
CKPT=${1:?verl actor checkpoint dir}
OUT=${2:?output HF dir}
NAME=${3:?served model name}
PORT=${4:?port}
GPU=${5:-0}
BASE=${BASE:-${MODEL_PATH:-Qwen/Qwen3.5-9B}}
EXTRA_ARGS=(--seed 0)
if [ "${TRUST_REMOTE_CODE:-0}" = "1" ]; then
  EXTRA_ARGS+=(--trust-remote-code)
fi

if [ ! -f "$OUT/config.json" ]; then
  # newer verl
  python -m verl.model_merger merge --backend fsdp --local_dir "$CKPT" --target_dir "$OUT" \
    || python "$(python -c 'import verl,os;print(os.path.dirname(verl.__path__[0]))')/scripts/model_merger.py" \
         --backend fsdp --hf_model_path "$BASE" --local_dir "$CKPT" --target_dir "$OUT"
  # processor, tokenizer and chat template come from the base model
  python - "$BASE" "$OUT" "${TRUST_REMOTE_CODE:-0}" <<'EOF'
import sys
from transformers import AutoProcessor
AutoProcessor.from_pretrained(sys.argv[1], trust_remote_code=sys.argv[3] == "1").save_pretrained(sys.argv[2])
EOF
  # weight names the merge changed (vision tower prefix) and weights training dropped (Qwen3.5 MTP), from the base
  python "$(dirname "$0")/repair_hf_checkpoint.py" --merged "$OUT" --base "$BASE"
fi

CUDA_VISIBLE_DEVICES=$GPU python3 -m vllm.entrypoints.cli.main serve "$OUT" \
  --served-model-name "$NAME" \
  --host "${VLLM_HOST:-127.0.0.1}" \
  --port "$PORT" \
  --max-model-len 32768 \
  --max-logprobs 20 \
  --limit-mm-per-prompt '{"image": 6}' \
  --gpu-memory-utilization 0.9 \
  "${EXTRA_ARGS[@]}"
