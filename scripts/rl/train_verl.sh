#!/usr/bin/env bash
# Train MedTrace or the MedTrace-Next continuation with verl and segment-level credit.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
VARIANT=${VARIANT:-${TWI_RL_VARIANT:-medtrace}}
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen3.5-9B}
DATA=${DATA:-$REPO/rl_data}
CHECKPOINT_DIR=${CHECKPOINT_DIR:-${TWI_CHECKPOINTS:-$REPO/checkpoints}/$VARIANT}
LOGGER=${LOGGER:-'["console"]'}
NNODES=${NNODES:-2}
GPUS=${GPUS:-8}
ROLLOUT_N=${ROLLOUT_N:-8}
BATCH=${BATCH:-256}
MINI=${MINI:-64}
LR=${LR:-1e-6}
EPOCHS=${EPOCHS:-1}
CLIP_LOW=${CLIP_LOW:-0.2}
CLIP_HIGH=${CLIP_HIGH:-0.28}
TEST_FREQ=${TEST_FREQ:-20}
KEEP_CKPT=${KEEP_CKPT:-null}
SEED=${SEED:-42}                  # data order and rollout sampling; run two seeds to see run-to-run spread
TOTAL_STEPS=${TOTAL_STEPS:-}      # optional cap, e.g. equal rollout budget when ROLLOUT_N changes
ROLLOUT_DIR=${ROLLOUT_DIR:-$REPO/rollouts/${VARIANT}_s${SEED:-42}}
export TWI_METRICS_FILE=${TWI_METRICS_FILE:-$REPO/rollouts/${VARIANT}_s${SEED:-42}_metrics.jsonl}
mkdir -p "$ROLLOUT_DIR"
MAX_PROMPT=${MAX_PROMPT:-8192}
MAX_RESP=${MAX_RESP:-1024}
KL=${KL:-0.001}
ENTROPY_COEFF=${ENTROPY_COEFF:-0}
REMOVE_PADDING=${REMOVE_PADDING:-True}
ATTN_IMPL=${ATTN_IMPL:-}
MODEL_ARGS=(
  actor_rollout_ref.model.path="$MODEL_PATH"
  actor_rollout_ref.model.use_remove_padding="$REMOVE_PADDING"
  actor_rollout_ref.model.enable_gradient_checkpointing=True
)
# Remove-padding needs flash_attention_2 (varlen packing). Without a working flash-attn, run padded with the
# Hugging Face sdpa backend: ATTN_IMPL=sdpa REMOVE_PADDING=False.
if [ -n "$ATTN_IMPL" ]; then
  MODEL_ARGS+=("+actor_rollout_ref.model.override_config.attn_implementation=$ATTN_IMPL")
fi
TRAINER_ARGS=(trainer.critic_warmup=0)
# verl 0.9.0's V1 trainer requires the separate TransferQueue package and a different batch layout than the
# reward adapters use; the legacy V0 path is the checked one. Set USE_V1=True only after re-validating both.
if [ -n "${USE_V1:-}" ]; then
  TRAINER_ARGS+=("trainer.use_v1=$USE_V1")
fi
# Server-specific throughput tuning (space-separated hydra overrides), e.g. micro-batch sizes and vLLM memory.
# Kept out of the repository defaults so the published configuration is unchanged.
# shellcheck disable=SC2206
TWI_EXTRA=(${TWI_TRAIN_EXTRA:-})
export TWI_RL_VARIANT=$VARIANT
python3 "$REPO/scripts/rl/variant_info.py" "$VARIANT" credit >/dev/null
REWARD_ARGS=(
  reward.custom_reward_function.path="$REPO/twi/rl/adapters/verl_routed.py"
  reward.custom_reward_function.name=compute_score
  reward.reward_manager.source=importlib
  reward.reward_manager.name=TWIRoutedRewardManager
  reward.reward_manager.module.path="$REPO/twi/rl/adapters/verl_routed.py"
)
TRAIN_FILE=train.parquet
VAL_FILE=val.parquet
DEV_FILE=dev.parquet
if [ -f "$DATA/$DEV_FILE" ]; then     # held-out dev datasets (checkpoint selection), reported as twi_dev_*
  VAL_FILES="['$DATA/$VAL_FILE','$DATA/$DEV_FILE']"
else
  VAL_FILES="$DATA/$VAL_FILE"
fi

CONFIG_ONLY=0
for arg in "$@"; do
  case "$arg" in --cfg|--cfg=*|--help|-h) CONFIG_ONLY=1 ;; esac
done
if [ "$CONFIG_ONLY" = 0 ]; then
  DATA_FILES=("$DATA/$TRAIN_FILE" "$DATA/$VAL_FILE")
  [[ -f "$DATA/$DEV_FILE" ]] && DATA_FILES+=("$DATA/$DEV_FILE")
  python3 - "$VARIANT" "${DATA_FILES[@]}" <<'PY'
import sys
from pathlib import Path
from twi.rl.reward import RewardRuntime

runtime = RewardRuntime(variant=sys.argv[1])
runtime.judge
for path in sys.argv[2:]:
    if path and not Path(path).is_file():
        raise SystemExit(f"Training data missing: {path}; complete build_data.py before training")
PY
fi
echo "[train_verl] variant=$VARIANT credit=segment"

python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=twi_routed \
  "${REWARD_ARGS[@]}" \
  algorithm.use_kl_in_reward=False \
  data.train_files="$DATA/$TRAIN_FILE" \
  data.val_files="$VAL_FILES" \
  data.train_batch_size="$BATCH" \
  data.max_prompt_length="$MAX_PROMPT" \
  data.max_response_length="$MAX_RESP" \
  data.filter_overlong_prompts=True \
  data.truncation=error \
  data.image_key=images \
  ++data.apply_chat_template_kwargs.enable_thinking=False \
  "${MODEL_ARGS[@]}" \
  actor_rollout_ref.actor.optim.lr="$LR" \
  actor_rollout_ref.actor.ppo_mini_batch_size="$MINI" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef="$KL" \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  ++actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum-norm \
  actor_rollout_ref.actor.entropy_coeff="$ENTROPY_COEFF" \
  actor_rollout_ref.actor.clip_ratio_low="$CLIP_LOW" \
  actor_rollout_ref.actor.clip_ratio_high="$CLIP_HIGH" \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.n="$ROLLOUT_N" \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  ++reward.custom_reward_function.reward_kwargs.variant="$VARIANT" \
  "${TRAINER_ARGS[@]}" \
  trainer.logger="$LOGGER" \
  trainer.project_name=medtrace \
  trainer.experiment_name="${EXPERIMENT_NAME:-qwen35_${VARIANT}_s$SEED}" \
  trainer.n_gpus_per_node="$GPUS" \
  trainer.nnodes="$NNODES" \
  trainer.save_freq=20 \
  trainer.max_actor_ckpt_to_keep="$KEEP_CKPT" \
  trainer.test_freq="$TEST_FREQ" \
  trainer.rollout_data_dir="$ROLLOUT_DIR" \
  trainer.total_epochs="$EPOCHS" \
  ${TOTAL_STEPS:+trainer.total_training_steps="$TOTAL_STEPS"} \
  data.seed="$SEED" \
  actor_rollout_ref.rollout.seed="$SEED" \
  trainer.default_local_dir="$CHECKPOINT_DIR" \
  hydra.run.dir="$CHECKPOINT_DIR/hydra/$(date -u +%Y%m%dT%H%M%SZ)" \
  ${TWI_EXTRA[@]+"${TWI_EXTRA[@]}"} \
  "$@"
