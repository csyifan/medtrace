#!/usr/bin/env bash
# Start this node's Ray daemon for verl training. Set RESTART_RAY=1 to explicitly restart it.
#   head node (the one that will run train_verl.sh):
#     bash scripts/rl/ray_cluster.sh head
#   every worker node, BEFORE the head runs training:
#     bash scripts/rl/ray_cluster.sh worker <head-ip>:6379
# All nodes must see the same repository checkout, .venv and rl_data (shared mount), and export the same
# environment (source scripts/rl/server_env.sh). Then run on the head:
#     NNODES=<n> bash scripts/rl/train_verl.sh
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
# shellcheck disable=SC1091
source "$REPO/scripts/rl/server_env.sh"

ROLE=${1:?usage: ray_cluster.sh head | ray_cluster.sh worker <head>:6379}
ADDR=${2:-}
case "$ROLE" in
  head) ;;
  worker) [ -n "$ADDR" ] || { echo "worker needs the head address, e.g. 10.0.0.1:6379" >&2; exit 2; } ;;
  *) echo "unknown role: $ROLE (expected head|worker)" >&2; exit 2 ;;
esac
if [ "${RESTART_RAY:-0}" = "1" ]; then
  ray stop
fi
if [ "$ROLE" = "head" ]; then
  ray start --head --port=6379 --include-dashboard=false --disable-usage-stats
  ray status | head -20
else
  ray start --address="$ADDR" --disable-usage-stats
  ray status --address="$ADDR" | head -20
fi
