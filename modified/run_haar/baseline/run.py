import os
import sys
import subprocess

# 强制禁用 wandb 联网 & 优化显存碎片分配
os.environ["WANDB_MODE"] = "disabled"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

# 默认高速 Baseline 配置（RTX 4090 实测约 11.5GB 显存，3.5~5 小时跑完）
cmd = [
    "python", "train.py",
    "dataset=peod",
    "+experiment=peod/default",
    "dataset.path=/root/autodl-tmp/event/peod_event_processed",
    "hardware.gpus=[0]",
    "++wandb.group_name=peod_baseline_ds2_fast",
    "++wandb.mode=disabled",

    # 采样与数据加载（T=5 防止 OOM 并提速 1.8x）
    "dataset.train.sampling=stream",
    "dataset.sequence_length=5",
    "batch_size.train=4",
    "batch_size.eval=2",
    "hardware.num_workers.train=8",
    "hardware.num_workers.eval=2",

    # 学习率与训练/验证周期对齐
    "training.learning_rate=0.000141",
    "training.max_steps=80000",
    "validation.val_check_interval=10000",

    # 关闭可视化以节省资源
    "++logging.train.high_dim.enable=false",
    "++logging.validation.high_dim.enable=false",
]

# 允许通过命令行追加 Hydra 参数覆盖上述默认配置
if len(sys.argv) > 1:
    cmd.extend(sys.argv[1:])

print("=" * 50)
print("Starting Training Command:")
print(" ".join(cmd))
print("=" * 50)

res = subprocess.run(cmd)
sys.exit(res.returncode)
