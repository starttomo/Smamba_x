import sys, time, gc
import torch
import torch.nn as nn
from hydra import initialize_config_dir, compose

sys.path.insert(0, "/root/Smamba_x")
from config.modifier import dynamically_modify_train_config
from models.detection.yolox_extension.models.detector import YoloXDetector
from utils.padding import InputPadderFromShape

def run_bench(name, overrides, H, W, B, T, use_ckpt=False, use_unshuffle_stem=False):
    torch.cuda.empty_cache()
    gc.collect()
    with initialize_config_dir(config_dir="/root/Smamba_x/config", version_base="1.2"):
        cfg = compose(config_name="train", overrides=overrides)
        dynamically_modify_train_config(cfg)

    device = torch.device("cuda:0")
    model = YoloXDetector(cfg.model).to(device)
    if use_ckpt:
        for m in model.modules():
            if hasattr(m, "use_checkpoint"):
                m.use_checkpoint = True

    stem = None
    if use_unshuffle_stem:
        stem = nn.Sequential(
            nn.PixelUnshuffle(2),
            nn.Conv2d(80, 20, kernel_size=1, bias=False),
        ).to(device)

    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    if stem is not None:
        params_m += sum(p.numel() for p in stem.parameters()) / 1e6

    padder = InputPadderFromShape(desired_hw=tuple(cfg.model.backbone.in_res_hw))
    all_params = list(model.parameters()) + (list(stem.parameters()) if stem is not None else [])
    opt = torch.optim.AdamW(all_params, lr=1e-4)
    scaler = torch.cuda.amp.GradScaler()

    x_seq = [torch.rand((B, 20, H, W), device=device) for _ in range(T)]
    targets_batched = torch.zeros((B * T, 10, 5), device=device)
    targets_batched[:, 0, :] = torch.tensor([0.0, 100.0, 100.0, 40.0, 40.0], device=device)

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=True):
            prev_states = None
            feats_list = []
            for t in range(T):
                xt = x_seq[t]
                if stem is not None:
                    xt = stem(xt)
                xt = padder.pad_tensor_ev_repr(xt)
                feats, prev_states = model.forward_backbone(xt, prev_states)
                feats_list.append(feats)
            cat_feats = {k: torch.cat([f[k] for f in feats_list], dim=0) for k in feats_list[0].keys()}
            _, losses = model.forward_detect(cat_feats, targets_batched)
            loss = losses["loss"]
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    try:
        for _ in range(2):
            step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        iters = 10
        for _ in range(iters):
            step()
        torch.cuda.synchronize()
        dt = (time.time() - t0) / iters
        peak_gb = torch.cuda.max_memory_allocated() / 1024**3
        print(f"[{name}] OK | Params={params_m:.2f}M | {dt:.3f} s/step ({1/dt:.2f} it/s) | Peak VRAM={peak_gb:.2f} GB")
    except Exception as e:
        peak_gb = torch.cuda.max_memory_allocated() / 1024**3
        print(f"[{name}] FAIL | Params={params_m:.2f}M | Peak before fail={peak_gb:.2f} GB | {type(e).__name__}: {str(e).splitlines()[0]}")
    del model, stem, opt, scaler, x_seq, targets_batched
    torch.cuda.empty_cache()
    gc.collect()

base_ov = [
    "dataset=peod", "+experiment=peod/default",
    "dataset.path=/root/autodl-tmp/event/peod_event_processed",
    "++wandb.group_name=bench", "++wandb.mode=disabled",
    "dataset.sequence_length=5",
]

run_bench(
    "1. Naive 720p (736x1280, B=2, T=5, use_ckpt=False)",
    base_ov + ["dataset.downsample_by_factor_2=False", "dataset.resolution_hw=[720,1280]", "model.backbone.resolution_hw=[736,1280]", "batch_size.train=2"],
    H=720, W=1280, B=2, T=5, use_ckpt=False, use_unshuffle_stem=False
)

run_bench(
    "2. Naive 720p (736x1280, B=2, T=5, use_ckpt=True)",
    base_ov + ["dataset.downsample_by_factor_2=False", "dataset.resolution_hw=[720,1280]", "model.backbone.resolution_hw=[736,1280]", "batch_size.train=2"],
    H=720, W=1280, B=2, T=5, use_ckpt=True, use_unshuffle_stem=False
)

run_bench(
    "3. 720p PixelUnshuffle(2)+1x1Conv -> 384x640 (B=4, T=5)",
    base_ov + ["dataset.downsample_by_factor_2=True", "dataset.resolution_hw=[720,1280]", "batch_size.train=4"],
    H=720, W=1280, B=4, T=5, use_ckpt=False, use_unshuffle_stem=True
)