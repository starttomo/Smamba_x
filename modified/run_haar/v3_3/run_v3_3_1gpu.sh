#!/usr/bin/env bash
set -euo pipefail

# Override these env vars on Colab L4 if paths differ
RUN_DIR=${RUN_DIR:-/root/autodl-tmp/runs/v3_3_20k}
REPO=${REPO:-/root/autodl-tmp/Smamba_x}
DATA=${DATA:-/root/autodl-tmp/event/peod_event_processed_u8_zstd}
PY=${PY:-/root/miniconda3/envs/smamba/bin/python}
SYNC_DIR=${SMAMBA_DRIVE_SYNC_DIR:-$RUN_DIR}

mkdir -p "$RUN_DIR" "$SYNC_DIR"
cd "$REPO"

export WANDB_MODE=disabled
export SMAMBA_DRIVE_SYNC_DIR="$SYNC_DIR"
export SMAMBA_SAVE_EVERY_STEPS=2500
export SMAMBA_LOG_EVERY_STEPS=100
export OMP_NUM_THREADS=4

echo "=================================================="
echo "[V3.3 Plan B] Single-GPU Training (0 -> 20k, B=2, acc=2 -> Global B=4, T=5)"
echo "SYNC_DIR=$SYNC_DIR | Time: $(date '+%F %T')"
echo "=================================================="

RESUME_ARGS=()
if [ -f "$SYNC_DIR/latest_resume.ckpt" ]; then
  echo "[AutoResume] Found $SYNC_DIR/latest_resume.ckpt"
  RESUME_ARGS=(++wandb.artifact_name=local ++wandb.artifact_local_file="$SYNC_DIR/latest_resume.ckpt")
fi

"$PY" train.py \
  dataset=peod \
  +experiment=peod/hr_haar_v3_3 \
  dataset.path="$DATA" \
  hardware.gpus=[0] \
  batch_size.train=2 \
  batch_size.eval=2 \
  training.accumulate_grad_batches=2 \
  training.max_steps=20000 \
  training.learning_rate=0.000141 \
  training.lr_scheduler.total_steps=120000 \
  training.weight_decay=0.0 \
  validation.val_check_interval=20000 \
  hardware.num_workers.train=4 \
  hardware.num_workers.eval=2 \
  dataset.train.random.weighted_sampling=False \
  model.backbone.stca_log_compress=False \
  model.backbone.factor=1.2 \
  model.backbone.stca_min_keep_ratio=0.10 \
  model.backbone.stca_winsorize_q=0.95 \
  model.backbone.hr_folding.anti_flicker_gate=True \
  model.backbone.hr_folding.anti_flicker_tau=0.35 \
  ++wandb.group_name=peod_hr_haar_v3_3 \
  ++wandb.mode=disabled \
  ++logging.train.high_dim.enable=false \
  ++logging.validation.high_dim.enable=false \
  hydra.run.dir="$RUN_DIR/hydra_logs" \
  "${RESUME_ARGS[@]}"

if [ -f "$SYNC_DIR/final_step_020000.ckpt" ]; then
  CUDA_VISIBLE_DEVICES=0 "$PY" "$RUN_DIR/eval_24seq_v3_3.py" \
    --repo "$REPO" --exp peod/hr_haar_v3_3 \
    --ckpt "$SYNC_DIR/final_step_020000.ckpt" \
    --out "$SYNC_DIR/eval_20k_breakdown.json" \
    --data "$DATA" --bs 6 --step 20000 \
    2>&1 | tee "$SYNC_DIR/eval_20k.log"
fi

if [ -f "$SYNC_DIR/milestone_step_010000.ckpt" ]; then
  CUDA_VISIBLE_DEVICES=0 "$PY" "$RUN_DIR/eval_24seq_v3_3.py" \
    --repo "$REPO" --exp peod/hr_haar_v3_3 \
    --ckpt "$SYNC_DIR/milestone_step_010000.ckpt" \
    --out "$SYNC_DIR/eval_10k_breakdown.json" \
    --data "$DATA" --bs 6 --step 10000 \
    2>&1 | tee "$SYNC_DIR/eval_10k.log"
fi

echo "[V3.3 Plan B] ALL_DONE at $(date '+%F %T')"
