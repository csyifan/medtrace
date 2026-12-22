#!/usr/bin/env bash
# Prepare the evaluation benchmarks and install MedTrace in the active Python environment.
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

export M3COT_ROOT=${M3COT_ROOT:-/data/M3CoTBench}
export MEDFRAMEQA_ROOT=${MEDFRAMEQA_ROOT:-/data/MedFrameQA}
export M3COT_REPO=${M3COT_REPO:-/code/M3CoTBench}
export MEDFRAMEQA_REPO=${MEDFRAMEQA_REPO:-/code/MedFrameQA}

python3 -m pip install -e "$REPO[fetch]"

[ -d "$M3COT_REPO" ] || git clone https://github.com/juntaoJianggavin/M3CoTBench "$M3COT_REPO"
[ -d "$MEDFRAMEQA_REPO" ] || git clone https://github.com/haojinw0027/MedFrameQA "$MEDFRAMEQA_REPO"

hf download --repo-type dataset APRIL-AIGC/M3CoTBench --local-dir "$M3COT_ROOT"
hf download --repo-type dataset SuhaoYu1020/MedFrameQA --local-dir "$MEDFRAMEQA_ROOT"

echo "Add these to your shell profile so configs/paths.yaml picks them up:"
printf 'export M3COT_ROOT=%q MEDFRAMEQA_ROOT=%q M3COT_REPO=%q MEDFRAMEQA_REPO=%q\n' \
  "$M3COT_ROOT" "$MEDFRAMEQA_ROOT" "$M3COT_REPO" "$MEDFRAMEQA_REPO"
