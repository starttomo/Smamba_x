"""Step A5: Verify exp0..exp3 (+ exp0_fix) configs, CPU frontend/STCA forward, and strict=True ckpt load.
Supports --mode {all,cfg,fwd,ckpt} --label <label> so each heavy model runs in a fresh process (<2 GiB RAM).
"""
import argparse
import gc
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import torch
import torch.nn.functional as F
from hydra import initialize_config_dir, compose
from omegaconf import OmegaConf

torch.set_num_threads(1)

REPO = Path("/root/autodl-tmp/Smamba_x")
sys.path.insert(0, str(REPO))
from config.modifier import dynamically_modify_train_config
from modules.utils.fetch import fetch_model_module

CKPT_V32_CLEAN = Path("/root/autodl-tmp/runs/v3_2_clean_20k/final_step_020000.ckpt")
OUT_PATH = REPO / "modified" / "audits" / "p0_rigor_v2" / "verify_configs_and_ckpt.json"

SPECS = [
    ("exp0_official", "exp0_official_720p", []),
    ("exp0_fix_p2t10", "exp0_official_720p", ["model.backbone.stca_fix_p2_t10=True"]),
    ("exp1_v32_clean", "exp1_v32_clean", []),
    ("exp2_v33_polarity", "exp2_v33_polarity", []),
    ("exp3_v33_full", "exp3_v33_full", []),
]
SPEC_MAP = {l: (e, ex) for l, e, ex in SPECS}


def load_cfg(exp_name: str, extra=None):
    overrides = [
        "dataset=peod",
        "dataset.path=/root/autodl-tmp/event/peod_event_processed_u8_zstd",
        f"+experiment=peod/{exp_name}",
    ]
    if extra:
        overrides.extend(extra)
    with initialize_config_dir(config_dir=str(REPO / "config"), version_base="1.2"):
        cfg = compose(config_name="train", overrides=overrides)
    dynamically_modify_train_config(cfg)
    return cfg


def get_nested(cfg, dotted: str):
    cur = cfg
    for k in dotted.split("."):
        cur = cur.get(k, None) if hasattr(cur, "get") else getattr(cur, k, None)
        if cur is None:
            return None
    if OmegaConf.is_list(cur):
        return list(cur)
    return cur


def load_json():
    if OUT_PATH.exists():
        return json.loads(OUT_PATH.read_text())
    return {}


def save_json(d):
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(d, indent=2))


def run_cfg():
    cfgs = {label: load_cfg(exp, extra) for label, exp, extra in SPECS}
    shared_keys = [
        "training.precision", "training.max_epochs", "training.max_steps",
        "training.learning_rate", "training.weight_decay", "training.accumulate_grad_batches",
        "training.sync_batchnorm", "training.lr_scheduler.use", "training.lr_scheduler.total_steps",
        "training.lr_scheduler.pct_start", "training.lr_scheduler.div_factor",
        "training.lr_scheduler.final_div_factor", "validation.val_check_interval",
        "validation.check_val_every_n_epoch", "batch_size.train", "batch_size.eval",
        "hardware.num_workers.train", "hardware.num_workers.eval",
        "dataset.train.sampling", "dataset.train.random.weighted_sampling",
        "dataset.train.mixed.w_stream", "dataset.train.mixed.w_random",
        "dataset.eval.sampling", "dataset.ev_repr_name", "dataset.sequence_length",
        "dataset.resolution_hw", "dataset.downsample_by_factor_2", "dataset.only_load_end_labels",
        "model.backbone.partition_split_32", "model.backbone.resolution_hw",
        "model.backbone.gaussian_kernel", "model.backbone.factor",
        "model.backbone.checkpoint_stages", "model.backbone.scmm_pool_hw",
        "model.backbone.stca_log_compress", "model.backbone.stage.attention.partition_size",
        "model.head.num_classes", "model.fpn.name", "model.fpn.in_stages",
    ]
    ref = "exp0_official"
    for k in shared_keys:
        rv = get_nested(cfgs[ref], k)
        for l in cfgs:
            v = get_nested(cfgs[l], k)
            assert v == rv, f"SHARED MISMATCH on {k}: {l}={v!r} vs {ref}={rv!r}"
    diff_keys = [
        "model.backbone.hr_folding.enable", "model.backbone.hr_folding.stem_stride_4",
        "model.backbone.hr_folding.return_hf_detail", "model.backbone.hr_folding.ll_norm_mode",
        "model.backbone.hr_folding.anti_flicker_gate", "model.backbone.hr_folding.anti_flicker_tau",
        "model.backbone.stca_min_keep_ratio", "model.backbone.stca_winsorize_q",
        "model.backbone.stca_fix_p2_t10",
    ]
    diff_table = {l: {k.split(".")[-1]: get_nested(cfgs[l], k) for k in diff_keys} for l in cfgs}
    d = load_json()
    d["shared_fields_checked"] = len(shared_keys)
    d["shared_fields_identical"] = True
    d["diff_table"] = diff_table
    d.setdefault("forward_report", {})
    save_json(d)
    print(f"[CFG] ALL {len(shared_keys)} shared fields IDENTICAL -> PASS")
    for l, row in diff_table.items():
        print(f"  {l}: {row}")


def run_fwd(label: str):
    exp, extra = SPEC_MAP[label]
    cfg = load_cfg(exp, extra)
    mod = fetch_model_module(config=cfg)
    mod.eval()
    n_params = sum(p.numel() for p in mod.parameters())
    bb = mod.mdl.backbone

    x_dummy = torch.zeros(1, 20, 736, 1280, dtype=torch.float32)
    x_dummy[:, :10, 100:340, 160:520] = 2.0  # pol A region (large normal area)
    x_dummy[:, 10:, 360:600, 560:920] = 2.0  # pol B region (equal magnitude!)
    # Realistic textured glare patch (~2% of active pixels) with strong polarity flips
    g_patch = torch.zeros(1, 20, 48, 64, dtype=torch.float32)
    g_patch[:, 0:10:2, 0::2, 0::2] = 60.0
    g_patch[:, 11:20:2, 0::2, 0::2] = 60.0
    g_patch[:, 0:10:2, 1::2, 1::2] = 20.0
    g_patch[:, 11:20:2, 1::2, 1::2] = 20.0
    x_dummy[:, :, 20:68, 960:1024] = g_patch

    with torch.inference_mode():
        hf_s8 = None
        if bb.hr_folding is not None:
            if bb.hr_folding.return_hf_detail:
                xf, xt, hf_s8 = bb.hr_folding(x_dummy)
            else:
                xf, xt = bb.hr_folding(x_dummy)
        else:
            xf = x_dummy
            if bb.stca_fix_p2_t10:
                n_bins = x_dummy.shape[1] // 2
                bins = torch.arange(1, n_bins + 1, dtype=x_dummy.dtype, device=x_dummy.device)
                w = torch.cat([bins, bins], dim=0).view(1, -1, 1, 1)
                xt = torch.sum(x_dummy * w, dim=1, keepdim=True)
            else:
                xt = x_dummy.clone()
                for i in range(xt.shape[1] // 2):
                    xt[:, 2 * i, :, :] = xt[:, 2 * i, :, :] * (i + 1)
                    xt[:, 2 * i + 1, :, :] = xt[:, 2 * i + 1, :, :] * (i + 1)
                xt = torch.sum(xt, dim=1, keepdim=True)
        xt_s1 = bb.time_embed(xt)
        B, C, H, W = xt_s1.shape
        xt_blur = F.conv2d(xt_s1, bb.gaussian_weight.float(), padding=bb.gaussian_kernel // 2)
        flat = xt_blur.flatten(2, 3).squeeze(1)
        cc = bb._compute_stca_threshold(flat, H, W)
        pe = bb.patch_embed(xf)
        assert torch.isfinite(pe).all() and torch.isfinite(xt_blur).all() and torch.isfinite(cc).all()
        if hf_s8 is not None:
            assert torch.isfinite(hf_s8).all()
        # Mean x_time_s1 in polA patch vs polB patch (to distinguish exp0 vs exp0_fix directly)
        polA_mean = float(xt_s1[0, 0, 35:75, 50:120].mean().item())
        polB_mean = float(xt_s1[0, 0, 100:140, 150:220].mean().item())
        hf_glare_e = float(hf_s8[0, :, 3:8, 120:128].abs().mean().item()) if hf_s8 is not None else None
        w_clean_glare = None
        w_clean_norm = None
        if bb.hr_folding is not None and getattr(bb.hr_folding, "anti_flicker_gate", False):
            g_s2 = bb.hr_folding._compute_flicker_s2(x_dummy)
            wc = bb.hr_folding._compute_w_clean(g_s2, bb.hr_folding.flicker_logit)
            w_clean_glare = float(wc[0, 0, 10:34, 480:512].mean().item())
            w_clean_norm = float(wc[0, 0, 60:160, 100:240].mean().item())
        row = {
            "params": int(n_params),
            "patch_embed_shape": list(pe.shape),
            "x_time_s1_shape": list(xt_s1.shape),
            "hf_s8_shape": list(hf_s8.shape) if hf_s8 is not None else None,
            "stca_cc_s1": float(cc.item()),
            "polA_xtime_mean": polA_mean,
            "polB_xtime_mean": polB_mean,
            "polB_over_polA": polB_mean / max(1e-8, polA_mean),
            "hf_s8_glare_abs_mean": hf_glare_e,
            "w_clean_glare_mean": w_clean_glare,
            "w_clean_norm_mean": w_clean_norm,
            "all_finite": True,
        }
    d = load_json()
    d.setdefault("forward_report", {})[label] = row
    save_json(d)
    print(
        f"[FWD] {label}: params={n_params:,} pe={tuple(pe.shape)} hf_s8={row['hf_s8_shape']} "
        f"cc_s1={row['stca_cc_s1']:.4f} polB/A={row['polB_over_polA']:.3f} hf_glare={hf_glare_e}"
    )


def run_ckpt():
    cfg = load_cfg("exp1_v32_clean", [])
    mod = fetch_model_module(config=cfg)
    ck = torch.load(str(CKPT_V32_CLEAN), map_location="cpu")
    sd = ck["state_dict"]
    inc = mod.load_state_dict(sd, strict=True)
    assert len(inc.missing_keys) == 0 and len(inc.unexpected_keys) == 0
    step = int(ck.get("global_step", -1))
    d = load_json()
    d["strict_ckpt_load"] = {
        "ckpt": str(CKPT_V32_CLEAN),
        "exp": "exp1_v32_clean",
        "strict": True,
        "missing": 0,
        "unexpected": 0,
        "global_step": step,
    }
    save_json(d)
    print(f"[CKPT] strict=True PASS! missing=0 unexpected=0 global_step={step}")


def run_check():
    d = load_json()
    fr = d["forward_report"]
    # Verify exp0 vs exp0_fix polarity ratio
    r0 = fr["exp0_official"]["polB_over_polA"]
    r0f = fr["exp0_fix_p2t10"]["polB_over_polA"]
    print(f"[CHECK] exp0 polB/A={r0:.3f} (expect ~2.667) vs exp0_fix polB/A={r0f:.3f} (expect ~1.000)")
    assert abs(r0 - 8.0 / 3.0) < 0.05 and abs(r0f - 1.0) < 0.01
    # Verify exp2 anti-flicker suppresses glare patch relative to normal patch
    wcg = fr["exp2_v33_polarity"]["w_clean_glare_mean"]
    wcn = fr["exp2_v33_polarity"]["w_clean_norm_mean"]
    print(f"[CHECK] exp2 w_clean: glare_patch={wcg:.4f} vs normal_patch={wcn:.4f} (expect glare << normal)")
    assert wcg is not None and wcn is not None and wcg < 0.5 and wcn > 0.99
    # Verify exp2 vs exp3 winsorize lowers glare-inflated threshold
    c2 = fr["exp2_v33_polarity"]["stca_cc_s1"]
    c3 = fr["exp3_v33_full"]["stca_cc_s1"]
    print(f"[CHECK] stca cc_s1: exp2={c2:.4f} vs exp3={c3:.4f} (expect exp3 < exp2)")
    assert c3 < c2
    # Verify param counts
    p1 = fr["exp1_v32_clean"]["params"]
    p2 = fr["exp2_v33_polarity"]["params"]
    p3 = fr["exp3_v33_full"]["params"]
    print(f"[CHECK] params: exp0={fr['exp0_official']['params']:,}, exp1={p1:,}, exp2={p2:,}, exp3={p3:,}")
    assert p2 == p1 + 1 and p3 == p2
    assert d["strict_ckpt_load"]["strict"] is True and d["strict_ckpt_load"]["missing"] == 0
    print("[ALL_REGRESSION_CHECKS_PASS]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["cfg", "fwd", "ckpt", "check"])
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    if args.mode == "cfg":
        run_cfg()
    elif args.mode == "fwd":
        run_fwd(args.label)
    elif args.mode == "ckpt":
        run_ckpt()
    elif args.mode == "check":
        run_check()


if __name__ == "__main__":
    main()
