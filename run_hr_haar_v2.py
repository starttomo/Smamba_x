import os
import sys
import subprocess

os.environ["WANDB_MODE"] = "disabled"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

cmd = [
    sys.executable, "train.py",
    "dataset=peod",
    "+experiment=peod/hr_haar_v2",
    "dataset.path=/root/autodl-tmp/event/peod_event_processed",
    "hardware.gpus=[0]",
    "++wandb.group_name=peod_hr_haar_v2",
    "++wandb.mode=disabled",
    "++logging.train.high_dim.enable=false",
    "++logging.validation.high_dim.enable=false",
]

if len(sys.argv) > 1:
    cmd.extend(sys.argv[1:])

print("=" * 50)
print("Starting HR-Haar V2 Training Command:")
print(" ".join(cmd))
print("=" * 50)

res = subprocess.run(cmd)
sys.exit(res.returncode)
