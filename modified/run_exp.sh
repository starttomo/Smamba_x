#!/usr/bin/env bash
# Unified experiment launcher for Smamba_x (NO hidden algorithm hyperparam overrides on CLI).
# Usage:
#   bash modified/run_exp.sh <EXP_NAME> <GPUS> <MAX_STEPS> <RUN_DIR> [RESUME_CKPT]
# Example:
#   bash modified/run_exp.sh exp3_v33_full "[0,1]" 20000 /root/autodl-tmp/runs/exp3_20k ""
set -euo pipefail

if [ $# -lt 4 ] || [ $# -gt 5 ]; then
  echo "Usage: $0 <EXP_NAME> <GPUS> <MAX_STEPS> <RUN_DIR> [RESUME_CKPT]" >&2
  exit 1
fi

EXP_NAME="$1"
GPUS="$2"
MAX_STEPS="$3"
RUN_DIR="$4"
RESUME_CKPT="${5:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/.." && pwd)"
DATA="${DATA:-/root/autodl-tmp/event/peod_event_processed_u8_zstd}"
PY="${PY:-/root/miniconda3/envs/smamba/bin/python}"

YAML_PATH="$REPO/config/experiment/peod/${EXP_NAME}.yaml"
if [ ! -f "$YAML_PATH" ]; then
  echo "ERROR: Experiment YAML not found: $YAML_PATH" >&2
  exit 1
fi

# Count GPUs from scalar (e.g. "0") or list (e.g. "[0,1]")
NUM_GPUS="$("$PY" -c "
import ast, sys
raw = sys.argv[1].strip()
val = ast.literal_eval(raw)
if isinstance(val, int):
    print(1)
elif isinstance(val, (list, tuple)):
    assert len(val) > 0, 'Empty GPU list'
    print(len(val))
else:
    raise ValueError(f'Unsupported GPUS spec: {raw!r}')
" "$GPUS")"

if [ "$NUM_GPUS" -eq 1 ]; then
  ACC=2
  VAL_INT=20000
elif [ "$NUM_GPUS" -eq 2 ]; then
  ACC=1
  VAL_INT=10000
else
  echo "ERROR: NUM_GPUS=$NUM_GPUS unsupported; only 1 or 2 GPUs allowed to preserve Global B=4." >&2
  exit 1
fi

mkdir -p "$RUN_DIR"
cd "$REPO"

export WANDB_MODE=disabled
export SMAMBA_DRIVE_SYNC_DIR="$RUN_DIR"
export SMAMBA_SAVE_EVERY_STEPS="${SMAMBA_SAVE_EVERY_STEPS:-2500}"
export SMAMBA_LOG_EVERY_STEPS="${SMAMBA_LOG_EVERY_STEPS:-100}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

EXTRA_ARGS=()
if [ -n "$RESUME_CKPT" ]; then
  if [ ! -f "$RESUME_CKPT" ]; then
    echo "ERROR: RESUME_CKPT does not exist: $RESUME_CKPT" >&2
    exit 1
  fi
  EXTRA_ARGS+=("wandb.artifact_local_file=$RESUME_CKPT")
fi

CMD=(
  "$PY" train.py
  "dataset=peod"
  "+experiment=peod/${EXP_NAME}"
  "dataset.path=$DATA"
  "hardware.gpus=$GPUS"
  "training.accumulate_grad_batches=$ACC"
  "training.max_steps=$MAX_STEPS"
  "validation.val_check_interval=$VAL_INT"
  "++wandb.group_name=peod_${EXP_NAME}"
  "++wandb.mode=disabled"
  "++logging.train.high_dim.enable=false"
  "++logging.validation.high_dim.enable=false"
  "hydra.run.dir=$RUN_DIR/hydra_logs"
)
if [ ${#EXTRA_ARGS[@]} -gt 0 ]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

# Persist reproducibility metadata
GIT_HEAD="$(git rev-parse HEAD 2>/dev/null || echo 'NO_GIT')"
GIT_STATUS="$(git status -sb 2>/dev/null || echo 'NO_GIT')"
GIT_DIFF_STAT="$(git diff --stat 2>/dev/null || echo 'NO_GIT')"

{
  echo "timestamp: $(date '+%F %T %z')"
  echo "repo: $REPO"
  echo "exp_name: $EXP_NAME"
  echo "yaml: $YAML_PATH"
  echo "gpus: $GPUS (num_gpus=$NUM_GPUS, acc=$ACC, val_check_interval=$VAL_INT)"
  echo "max_steps: $MAX_STEPS"
  echo "run_dir: $RUN_DIR"
  echo "resume_ckpt: ${RESUME_CKPT:-<none>}"
  echo "data: $DATA"
  echo "git_head: $GIT_HEAD"
  echo "--- git status -sb ---"
  echo "$GIT_STATUS"
  echo "--- git diff --stat ---"
  echo "$GIT_DIFF_STAT"
  echo "--- command ---"
  printf '%q ' "${CMD[@]}"
  echo ""
} > "$RUN_DIR/run_meta.txt"

echo "=================================================="
echo "[run_exp] EXP=$EXP_NAME GPUS=$GPUS (n=$NUM_GPUS, acc=$ACC, val=$VAL_INT) MAX_STEPS=$MAX_STEPS"
echo "[run_exp] RUN_DIR=$RUN_DIR | GIT_HEAD=$GIT_HEAD"
echo "=================================================="

exec "${CMD[@]}"
