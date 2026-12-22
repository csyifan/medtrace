#!/usr/bin/env bash
# Shared environment for multi-node verl training. Edit or override the values below for your cluster.
export TWI_REPO=${TWI_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
export PYTHONPATH="$TWI_REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1

# Base policy and frozen verifier model used for difficulty filtering / data annotation.
export MODEL_PATH=${MODEL_PATH:-Qwen/Qwen3.5-9B}
export MODEL="$MODEL_PATH"
export QWEN35_MODEL_PATH=${QWEN35_MODEL_PATH:-$MODEL_PATH}
export QWEN35_BASE_URL=${QWEN35_BASE_URL:-http://127.0.0.1:8100/v1}
export N=${N:-1}
export NNODES=${NNODES:-1}
export GPUS=${GPUS:-8}
export LOGGER=${LOGGER:-'["console"]'}

# Data roots (see configs/paths.yaml and configs/rl.yaml).
export M3COT_ROOT=${M3COT_ROOT:-/data/M3CoTBench}
export MEDFRAMEQA_ROOT=${MEDFRAMEQA_ROOT:-/data/MedFrameQA}
export M3COT_REPO=${M3COT_REPO:-/code/M3CoTBench}
export MEDFRAMEQA_REPO=${MEDFRAMEQA_REPO:-/code/MedFrameQA}
export PMCVQA_ROOT=${PMCVQA_ROOT:-/data/PMC-VQA}
export OMNIMEDVQA_ROOT=${OMNIMEDVQA_ROOT:-/data/OmniMedVQA}
export SLAKE_ROOT=${SLAKE_ROOT:-/data/SLAKE}
export VQARAD_ROOT=${VQARAD_ROOT:-/data/vqa-rad}
export PATHVQA_ROOT=${PATHVQA_ROOT:-/data/path-vqa}
export MSD_ROOT=${MSD_ROOT:-/data/MSD}

# Build output and artifacts.
export TWI_RL_DATA=${TWI_RL_DATA:-$TWI_REPO/rl_data}
export DATA=${DATA:-$TWI_RL_DATA}
export TWI_RUNS=${TWI_RUNS:-$TWI_REPO/runs}
export TWI_EVAL=${TWI_EVAL:-$TWI_REPO/eval_results}
export TWI_CACHE=${TWI_CACHE:-$TWI_REPO/cache}
export TWI_LOGS=${TWI_LOGS:-$TWI_REPO/logs}
export TWI_CHECKPOINTS=${TWI_CHECKPOINTS:-$TWI_REPO/checkpoints}

# External OpenAI-compatible text API for knowledge-question generation and the training text judge.
# The M3CoTBench evaluation judges (GPT-4o, Llama-3.3-70B, Gemini 2.5 Pro) are refused by twi/rl/api.py.
export RL_API_PROVIDER=${RL_API_PROVIDER:-openai}
export RL_JUDGE_PROVIDER=${RL_JUDGE_PROVIDER:-openai}
export RL_API_MODEL=${RL_API_MODEL:-}
export RL_JUDGE_MODEL=${RL_JUDGE_MODEL:-$RL_API_MODEL}
export RL_API_BASE=${RL_API_BASE:-https://api.openai.com/v1}
export RL_JUDGE_BASE=${RL_JUDGE_BASE:-$RL_API_BASE}
export RL_API_KEY_ENV=${RL_API_KEY_ENV:-RL_API_KEY}
export RL_JUDGE_KEY_ENV=${RL_JUDGE_KEY_ENV:-RL_API_KEY}

mkdir -p "$TWI_RL_DATA" "$TWI_RUNS" "$TWI_EVAL" "$TWI_CACHE" "$TWI_LOGS" "$TWI_CHECKPOINTS"
