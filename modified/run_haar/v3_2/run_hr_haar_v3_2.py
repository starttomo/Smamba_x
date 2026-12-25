import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import torch

os.environ["WANDB_MODE"] = "disabled"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
os.environ.setdefault("MPLBACKEND", "Agg")

extra_args = list(sys.argv[1:])
target_max_steps = 20000
for arg in extra_args:
    m = re.match(r"^(?:\+\+|\+)?training\.max_steps=(\d+)$", arg)
    if m:
        target_max_steps = int(m.group(1))

cmd = [
    sys.executable, "train.py",
    "dataset=peod",
    "+experiment=peod/hr_haar_v3_2",
    "dataset.path=/root/autodl-tmp/event/peod_event_processed_u8_zstd",
    "hardware.gpus=[0]",
    "++wandb.group_name=peod_hr_haar_v3_2",
    "++wandb.mode=disabled",
    "++logging.train.high_dim.enable=false",
    "++logging.validation.high_dim.enable=false",
]

sync_dir_env = os.environ.get("SMAMBA_DRIVE_SYNC_DIR", "").strip()
if sync_dir_env:
    sync_dir = Path(sync_dir_env)
    candidates = []
    if (sync_dir / "latest_resume.ckpt").exists():
        candidates.append(sync_dir / "latest_resume.ckpt")
    candidates.extend(sorted(sync_dir.glob("milestone_step_*.ckpt"), reverse=True))
    local_resume = Path("/root/autodl-tmp/local_resume.ckpt")
    for cand in candidates:
        try:
            print(f"[AutoResume] Inspecting candidate checkpoint: {cand}", flush=True)
            shutil.copy2(cand, local_resume)
            ckpt = torch.load(local_resume, map_location="cpu")
            ckpt_step = int(ckpt.get("global_step", 0))
            ckpt_epoch = int(ckpt.get("epoch", 0))
            print(f"[AutoResume] Valid ckpt loaded: global_step={ckpt_step}, epoch={ckpt_epoch}", flush=True)
            if ckpt_step >= target_max_steps:
                print(f"[AutoResume] global_step ({ckpt_step}) >= target max_steps ({target_max_steps}); exiting cleanly.")
                sys.exit(0)
            cmd.extend([
                "++wandb.artifact_name=local",
                f"++wandb.artifact_local_file={local_resume}",
            ])
            break
        except Exception as exc:
            print(f"[AutoResume WARN] Candidate {cand} invalid ({exc}); trying fallback...", flush=True)
            if local_resume.exists():
                local_resume.unlink()

if extra_args:
    cmd.extend(extra_args)

print("=" * 50)
print("Starting HR-Haar V3.2 Training Command:")
print(" ".join(cmd))
print("=" * 50, flush=True)

res = subprocess.run(cmd)
sys.exit(res.returncode)
