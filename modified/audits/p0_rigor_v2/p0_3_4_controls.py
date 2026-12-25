"""P0-3 (non-circular Anti-Flicker ablation) & P0-4 (dataset-level iso-budget Winsorized STCA).
Runs STRICTLY on frozen config/splits/peod_dev_holdout.txt (10 train seqs x 10 frames = 100 frames, 0 test touch).
Supports --only {p0_3, p0_4} to keep peak RAM well below AutoDL 2.0 GiB cgroup limit.
"""
import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import hdf5plugin  # noqa: F401
import h5py
import numpy as np

REPO = Path("/root/autodl-tmp/Smamba_x")
DATA_ROOT = Path("/root/autodl-tmp/event/peod_event_processed_u8_zstd")
SPLIT_FILE = REPO / "config" / "splits" / "peod_dev_holdout.txt"
OUT_JSON = REPO / "modified" / "audits" / "p0_rigor_v2" / "p0_3_4_results.json"


def tie_aware_auc(pos_vals: np.ndarray, neg_vals: np.ndarray, max_samples: int = 200000, rng=None) -> float:
    if pos_vals.size == 0 or neg_vals.size == 0:
        return float("nan")
    if rng is None:
        rng = np.random.default_rng(42)
    if pos_vals.size > max_samples:
        pos_vals = pos_vals[rng.choice(pos_vals.size, size=max_samples, replace=False)]
    if neg_vals.size > max_samples:
        neg_vals = neg_vals[rng.choice(neg_vals.size, size=max_samples, replace=False)]
    n_pos, n_neg = int(pos_vals.size), int(neg_vals.size)
    vals = np.concatenate([pos_vals, neg_vals]).astype(np.float64, copy=False)
    labels = np.empty(n_pos + n_neg, dtype=np.uint8)
    labels[:n_pos] = 1
    labels[n_pos:] = 0
    order = np.argsort(vals, kind="mergesort")
    vals, labels = vals[order], labels[order]
    n = vals.size
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        vi = vals[i]
        while j < n and vals[j] == vi:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    return (float(ranks[labels == 1].sum()) - n_pos * (n_pos + 1) * 0.5) / (float(n_pos) * float(n_neg))


def parse_split():
    items = []
    for line in SPLIT_FILE.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        rel, dom = line.split()
        items.append((rel, dom))
    assert len(items) == 10, f"Expected 10 seqs in {SPLIT_FILE}, got {len(items)}"
    return items


def load_boxes(labels, obj2lbl, oi, n_obj):
    start = int(obj2lbl[oi])
    end = int(obj2lbl[oi + 1]) if oi + 1 < n_obj else len(labels)
    boxes = []
    for row in labels[start:end]:
        x1, y1, bw, bh = float(row["x"]), float(row["y"]), float(row["w"]), float(row["h"])
        if bw <= 0 or bh <= 0:
            continue
        x2, y2 = min(1280.0, max(0.0, x1 + bw)), min(720.0, max(0.0, y1 + bh))
        x1, y1 = min(1280.0, max(0.0, x1)), min(720.0, max(0.0, y1))
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2, y2, bw * bh))
    return boxes


def compute_f_flip_and_sum(x_np: np.ndarray):
    a_t, b_t = x_np[:10], x_np[10:]
    diff_t = a_t - b_t
    H, W = x_np.shape[1], x_np.shape[2]
    flips = np.zeros((H, W), dtype=np.float32)
    prev_sign = np.zeros((H, W), dtype=np.int8)
    for t in range(10):
        cur_sign = np.sign(diff_t[t]).astype(np.int8)
        flips += ((cur_sign != 0) & (prev_sign != 0) & (cur_sign != prev_sign)).astype(np.float32)
        nz = cur_sign != 0
        prev_sign = np.where(nz, cur_sign, prev_sign)
    return flips / 9.0, x_np.sum(axis=0, dtype=np.float32)


def avg2(arr: np.ndarray) -> np.ndarray:
    return 0.25 * (arr[0::2, 0::2] + arr[0::2, 1::2] + arr[1::2, 0::2] + arr[1::2, 1::2])


def pool_or(m: np.ndarray) -> np.ndarray:
    return m[0::2, 0::2] | m[0::2, 1::2] | m[1::2, 0::2] | m[1::2, 1::2]


def calibrate_tau(vals: np.ndarray, target_sup: float = 0.75) -> float:
    lo, hi = 1e-6, max(1.0, float(vals.max()) * 10.0)
    def sup(t):
        r = vals / t
        return float(np.mean(1.0 - 1.0 / (1.0 + r * r)))
    while sup(hi) > target_sup and hi < 1e9:
        hi *= 2.0
    while sup(lo) < target_sup and lo > 1e-12:
        lo *= 0.5
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if sup(mid) > target_sup:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def ret_pct(vals: np.ndarray, tau: float) -> float:
    if vals.size == 0:
        return float("nan")
    r = vals / tau
    return 100.0 * float(np.mean(1.0 / (1.0 + r * r)))


def load_json():
    return json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}


def save_json(d):
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(d, indent=2))


def run_p0_3():
    t0 = time.time()
    rng = np.random.default_rng(42)
    split_items = parse_split()
    s2_metrics = ("S_s2", "F_s2", "LinComb_s2", "g_s2")
    s2_regs = ("Chal_HeavyGlare_BG", "Norm_Bright_GT", "Chal_Dense_GT", "Sparse_Small_GT", "Normal_BG")
    buf_s2 = {r: {m: [] for m in s2_metrics} for r in s2_regs}
    buf_720 = {r: [] for r in s2_regs}
    g_s2_poolor_heavy = []

    CAP_NORM_BG = 2000
    CAP_DENSE_GT = 4000

    def cap_arr(arr: np.ndarray, cap: int):
        if arr.size <= cap:
            return arr
        return arr[rng.choice(arr.size, size=cap, replace=False)]

    print(f"[P0-3] Pure NumPy (no torch) on {len(split_items)} dev_holdout seqs...")
    for rel, dom in split_items:
        seq_dir = DATA_ROOT / rel
        ev_dir = seq_dir / "event_representations_v2" / "stacked_histogram_dt=33_nbins=10"
        obj2repr = np.load(ev_dir / "objframe_idx_2_repr_idx.npy")
        ld = np.load(seq_dir / "labels_v2" / "labels.npz")
        labels, obj2lbl = ld["labels"], ld["objframe_idx_2_label_idx"]
        n_obj = len(obj2lbl)
        objs = sorted(set(int(i) for i in np.linspace(0, n_obj - 1, num=min(10, n_obj), dtype=int)))

        with h5py.File(ev_dir / "event_representations.h5", "r") as hf:
            ds = hf["data"]
            for oi in objs:
                x_np = ds[int(obj2repr[oi])].astype(np.float32)
                boxes = load_boxes(labels, obj2lbl, oi, n_obj)
                f_flip, px_sum = compute_f_flip_and_sum(x_np)
                del x_np
                log_s = np.log1p(px_sum)
                lin_comb = f_flip * log_s
                g_raw = (f_flip * f_flip) * log_s

                s_s2, f_s2, lc_s2, g_s2 = avg2(px_sum), avg2(f_flip), avg2(lin_comb), avg2(g_raw)
                del f_flip, log_s, lin_comb

                active = px_sum > 0
                gt_any = np.zeros((720, 1280), dtype=bool)
                dense_gt = np.zeros((720, 1280), dtype=bool)
                small_gt = np.zeros((720, 1280), dtype=bool)
                for (x1, y1, x2, y2, area) in boxes:
                    ix1, iy1, ix2, iy2 = int(x1), int(y1), int(np.ceil(x2)), int(np.ceil(y2))
                    gt_any[iy1:iy2, ix1:ix2] = True
                    sub_act = active[iy1:iy2, ix1:ix2]
                    if sub_act.size > 0 and float(sub_act.mean()) >= 0.70:
                        dense_gt[iy1:iy2, ix1:ix2] = True
                    if area < 1024.0:
                        small_gt[iy1:iy2, ix1:ix2] = True

                gt_s2 = pool_or(gt_any)
                act_s2 = pool_or(active)
                m_s2_map = {"Sparse_Small_GT": pool_or(small_gt) & act_s2}
                if dom == "challenge":
                    m_s2_map["Chal_HeavyGlare_BG"] = (s_s2 > 15.0) & (~gt_s2)
                    m_s2_map["Chal_Dense_GT"] = pool_or(dense_gt) & act_s2
                    m_po = pool_or((px_sum > 15.0) & (~gt_any))
                    if m_po.any():
                        g_s2_poolor_heavy.append(g_s2[m_po])
                else:
                    m_s2_map["Norm_Bright_GT"] = (s_s2 > 15.0) & gt_s2
                    m_s2_map["Normal_BG"] = act_s2 & (~gt_s2) & (s_s2 <= 15.0)

                metric_arrs = {"S_s2": s_s2, "F_s2": f_s2, "LinComb_s2": lc_s2, "g_s2": g_s2}
                for reg, m in m_s2_map.items():
                    if not m.any():
                        continue
                    cap = CAP_NORM_BG if reg == "Normal_BG" else (CAP_DENSE_GT if reg == "Chal_Dense_GT" else None)
                    for mn, ma in metric_arrs.items():
                        v = ma[m]
                        buf_s2[reg][mn].append(cap_arr(v, cap) if cap else v)

                m_720_map = {"Sparse_Small_GT": active & small_gt}
                if dom == "challenge":
                    m_720_map["Chal_HeavyGlare_BG"] = (px_sum > 15.0) & (~gt_any)
                    m_720_map["Chal_Dense_GT"] = active & dense_gt
                else:
                    m_720_map["Norm_Bright_GT"] = (px_sum > 15.0) & gt_any
                    m_720_map["Normal_BG"] = active & (~gt_any) & (px_sum <= 15.0)
                for reg, m in m_720_map.items():
                    if not m.any():
                        continue
                    cap = CAP_NORM_BG if reg == "Normal_BG" else (CAP_DENSE_GT if reg == "Chal_Dense_GT" else None)
                    v = g_raw[m]
                    buf_720[reg].append(cap_arr(v, cap) if cap else v)
                del px_sum, g_raw, s_s2, f_s2, lc_s2, g_s2
        gc.collect()
        print(f"  [P0-3] done {rel} ({dom})")

    def cat_s2(reg, m):
        return np.concatenate(buf_s2[reg][m]).astype(np.float32) if buf_s2[reg][m] else np.array([], dtype=np.float32)

    def cat_720(reg):
        return np.concatenate(buf_720[reg]).astype(np.float32) if buf_720[reg] else np.array([], dtype=np.float32)

    counts_s2 = {r: int(cat_s2(r, "g_s2").size) for r in s2_regs}
    counts_720 = {r: int(cat_720(r).size) for r in s2_regs}
    p0_3_table = {}
    for m in s2_metrics:
        glare = cat_s2("Chal_HeavyGlare_BG", m)
        tau_star = calibrate_tau(glare, target_sup=0.75)
        rets = {r: ret_pct(cat_s2(r, m), tau_star) for r in s2_regs}
        p0_3_table[m] = {
            "scale": "s=2",
            "tau_75sup": float(tau_star),
            "chal_heavy_glare_sup_pct": 100.0 - rets["Chal_HeavyGlare_BG"],
            "retention_pct": rets,
            "auc_ChalHeavyGlare_vs_NormBrightGT_Sgt15": float(tie_aware_auc(glare, cat_s2("Norm_Bright_GT", m), rng=rng)),
            "auc_ChalHeavyGlare_vs_ChalDenseGT": float(tie_aware_auc(glare, cat_s2("Chal_Dense_GT", m), rng=rng)),
            "auc_ChalHeavyGlare_vs_SparseSmallGT": float(tie_aware_auc(glare, cat_s2("Sparse_Small_GT", m), rng=rng)),
        }
    glare720 = cat_720("Chal_HeavyGlare_BG")
    tau720 = calibrate_tau(glare720, target_sup=0.75)
    rets720 = {r: ret_pct(cat_720(r), tau720) for r in s2_regs}
    p0_3_table["g_raw_720p"] = {
        "scale": "720p",
        "tau_75sup": float(tau720),
        "chal_heavy_glare_sup_pct": 100.0 - rets720["Chal_HeavyGlare_BG"],
        "retention_pct": rets720,
        "auc_ChalHeavyGlare_vs_NormBrightGT_Sgt15": float(tie_aware_auc(glare720, cat_720("Norm_Bright_GT"), rng=rng)),
        "auc_ChalHeavyGlare_vs_ChalDenseGT": float(tie_aware_auc(glare720, cat_720("Chal_Dense_GT"), rng=rng)),
        "auc_ChalHeavyGlare_vs_SparseSmallGT": float(tie_aware_auc(glare720, cat_720("Sparse_Small_GT"), rng=rng)),
    }
    locked_tau = 0.35
    g_po = np.concatenate(g_s2_poolor_heavy).astype(np.float32) if g_s2_poolor_heavy else np.array([], dtype=np.float32)
    locked_check = {
        "tau_locked": locked_tau,
        "retention_pct_s2": {r: ret_pct(cat_s2(r, "g_s2"), locked_tau) for r in s2_regs},
        "chal_heavy_glare_s2_sup_pct": 100.0 - ret_pct(cat_s2("Chal_HeavyGlare_BG", "g_s2"), locked_tau),
        "chal_heavy_glare_poolor720_sup_pct": 100.0 - ret_pct(g_po, locked_tau),
        "chal_heavy_glare_poolor720_cells": int(g_po.size),
    }

    print("\n=== P0-3 REGION COUNTS ===")
    print("  s=2 cells:", counts_s2)
    print("  720p px  :", counts_720)
    print("=== P0-3 NON-CIRCULAR ABLATION (~75% sup on Chal Heavy_Glare_BG S>15) ===")
    for k, v in p0_3_table.items():
        rt = v["retention_pct"]
        print(
            f"  {k:12s} tau*={v['tau_75sup']:.4f} | sup={v['chal_heavy_glare_sup_pct']:.2f}% | "
            f"NormBrightGT={rt['Norm_Bright_GT']:.2f}% ChalDense={rt['Chal_Dense_GT']:.2f}% "
            f"SmallGT={rt['Sparse_Small_GT']:.2f}% NormBG={rt['Normal_BG']:.2f}% | "
            f"AUC(SameInt)={v['auc_ChalHeavyGlare_vs_NormBrightGT_Sgt15']:.4f}"
        )
    print(
        f"  g_s2 LOCKED tau=0.35: ChalHeavy(s2>15) sup={locked_check['chal_heavy_glare_s2_sup_pct']:.2f}%, "
        f"ChalHeavy(poolOR 720>15) sup={locked_check['chal_heavy_glare_poolor720_sup_pct']:.2f}%, "
        f"NormBrightGT ret={locked_check['retention_pct_s2']['Norm_Bright_GT']:.2f}%, "
        f"ChalDense ret={locked_check['retention_pct_s2']['Chal_Dense_GT']:.2f}%, "
        f"SmallGT ret={locked_check['retention_pct_s2']['Sparse_Small_GT']:.2f}%, "
        f"NormBG ret={locked_check['retention_pct_s2']['Normal_BG']:.2f}%"
    )
    d = load_json()
    d.setdefault("meta", {})["split_file"] = str(SPLIT_FILE)
    d["meta"]["p0_3_elapsed_sec"] = time.time() - t0
    d["p0_3_non_circular_antiflicker"] = {
        "counts_s2": counts_s2,
        "counts_720p": counts_720,
        "iso_75sup_ablation": p0_3_table,
        "locked_tau_035_check": locked_check,
    }
    save_json(d)
    print(f"[P0-3 DONE] Saved {OUT_JSON} in {time.time()-t0:.1f}s")


def run_p0_4():
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(1)
    sys.path.insert(0, str(REPO))
    from models.detection.recurrent_backbone.utils import get_gaussian_kernel

    t0 = time.time()
    split_items = parse_split()
    hr_sd_path = Path("/tmp/glare_stca_diag/hr_sd_v32clean.pt")
    if hr_sd_path.exists():
        noise_alpha = torch.load(hr_sd_path, map_location="cpu")["noise_alpha"].float().view(1, 20, 1, 1)
    else:
        noise_alpha = torch.full((1, 20, 1, 1), -0.22010192, dtype=torch.float32)
    bins = torch.arange(1, 11, dtype=torch.float32)
    w_p2t10 = torch.cat([bins, bins], dim=0).view(1, 20, 1, 1)
    g_weight = get_gaussian_kernel(kernel_size=5).weight.data.clone().float()

    def compute_st_haar_x_time(x_t):
        with torch.no_grad():
            B, C, H, W = x_t.shape
            H2, W2, n_bins = H // 2, W // 2, C // 2
            x00, x01 = x_t[:, :, 0::2, 0::2], x_t[:, :, 0::2, 1::2]
            x10, x11 = x_t[:, :, 1::2, 0::2], x_t[:, :, 1::2, 1::2]
            s = x00 + x01 + x10 + x11
            ll = 0.5 * s
            hh = 0.5 * (x00 - x01 - x10 + x11)
            x_any = (x_t > 0).any(dim=1, keepdim=True).float()
            n_any = x_any[:, :, 0::2, 0::2] + x_any[:, :, 0::2, 1::2] + x_any[:, :, 1::2, 0::2] + x_any[:, :, 1::2, 1::2]
            single_px = (n_any <= 1.0).float()
            impulse_ratio = (hh.abs() / (ll.abs() + 1e-3)).clamp(0.0, 1.0)
            s_bin = (s > 0).float().view(B, 2, n_bins, H2, W2)
            s_dil = F.max_pool2d(s_bin.view(B * 2, n_bins, H2, W2), kernel_size=3, stride=1, padding=1).view(B, 2, n_bins, H2, W2)
            adj = torch.zeros_like(s_dil)
            adj[:, :, 1:, :, :] += s_dil[:, :, :-1, :, :]
            adj[:, :, :-1, :, :] += s_dil[:, :, 1:, :, :]
            adj_cont = (adj > 0).float().view(B, C, H2, W2)
            st_isolated = single_px * impulse_ratio * (1.0 - adj_cont)
            denoise_gate = (1.0 - torch.sigmoid(noise_alpha) * st_isolated).clamp(min=0.0)
            ll_density = (0.25 * s) * denoise_gate
            return torch.sum(F.relu(ll_density) * w_p2t10, dim=1, keepdim=True)

    # Compact per-(frame, stage) cache: only sorted ascending values + prefix sums (uint16/int32)
    cache = []
    print(f"[P0-4] Building exact STHaarFolding x_time cache on {len(split_items)} dev_holdout seqs...")
    for rel, dom in split_items:
        seq_dir = DATA_ROOT / rel
        ev_dir = seq_dir / "event_representations_v2" / "stacked_histogram_dt=33_nbins=10"
        obj2repr = np.load(ev_dir / "objframe_idx_2_repr_idx.npy")
        ld = np.load(seq_dir / "labels_v2" / "labels.npz")
        labels, obj2lbl = ld["labels"], ld["objframe_idx_2_label_idx"]
        n_obj = len(obj2lbl)
        objs = sorted(set(int(i) for i in np.linspace(0, n_obj - 1, num=min(10, n_obj), dtype=int)))
        with h5py.File(ev_dir / "event_representations.h5", "r") as hf:
            ds = hf["data"]
            for oi in objs:
                x_np = ds[int(obj2repr[oi])].astype(np.float32)
                boxes = load_boxes(labels, obj2lbl, oi, n_obj)
                x_t = torch.from_numpy(x_np).unsqueeze(0)
                del x_np
                x_pad = F.pad(x_t, (0, 0, 0, 16))
                del x_t
                xt = F.avg_pool2d(compute_st_haar_x_time(x_pad), 2, 2)
                del x_pad
                xt = F.conv2d(xt, g_weight, padding=2)
                st_recs = []
                for s_idx in range(4):
                    _, _, Hs, Ws = xt.shape
                    stride = 4 * (2 ** s_idx)
                    arr = xt.flatten().numpy().astype(np.float32, copy=True)
                    ord_desc = np.argsort(-arr, kind="mergesort")
                    vals_asc = arr[ord_desc][::-1].copy()  # ascending for fast searchsorted
                    gm = np.zeros((Hs, Ws), dtype=bool)
                    sm = np.zeros((Hs, Ws), dtype=bool)
                    for (x1, y1, x2, y2, area) in boxes:
                        ix1, iy1 = max(0, int(np.floor(x1 / stride))), max(0, int(np.floor(y1 / stride)))
                        ix2, iy2 = min(Ws, int(np.ceil(x2 / stride))), min(Hs, int(np.ceil(y2 / stride)))
                        if ix2 > ix1 and iy2 > iy1:
                            gm[iy1:iy2, ix1:ix2] = True
                            if area < 1024.0:
                                sm[iy1:iy2, ix1:ix2] = True
                    gt_pref = np.cumsum(gm.ravel()[ord_desc], dtype=np.int32)
                    sm_pref = np.cumsum(sm.ravel()[ord_desc], dtype=np.int32)
                    lin_mean = float(arr.mean())
                    act = arr[arr > 0]
                    q95_mean = float(np.minimum(arr, float(np.quantile(act, 0.95))).mean()) if act.size >= 20 else lin_mean
                    st_recs.append((vals_asc, gt_pref, sm_pref, lin_mean, q95_mean))
                    if s_idx < 3:
                        xt = F.avg_pool2d(xt, 2, 2)
                del xt
                cache.append((dom, st_recs))
        gc.collect()
        print(f"  [P0-4] cached {rel} ({dom})")

    def eval_stage(s: int, mode: str, factor: float = 1.2, fixed_k: int = None, min_keep: float = 0.10):
        accs = {d: {"keep": [], "gt_hit": 0, "gt_tot": 0, "sm_hit": 0, "sm_tot": 0, "bg_hit": 0, "bg_tot": 0}
                for d in ("all", "challenge", "normal")}
        for dom, st_recs in cache:
            vals_asc, gt_pref, sm_pref, lin_mean, q95_mean = st_recs[s]
            N = vals_asc.size
            if mode == "fixed_topk":
                k_keep = max(1, min(int(fixed_k), N))
            else:
                cc = (lin_mean if mode == "linear" else q95_mean) / factor
                k_raw = N - int(np.searchsorted(vals_asc, cc, side="left"))
                min_k = max(1, int(N * min_keep))
                k_keep = max(min_k, min(k_raw, N))
            gt_tot, sm_tot = int(gt_pref[-1]), int(sm_pref[-1])
            gt_hit, sm_hit = int(gt_pref[k_keep - 1]), int(sm_pref[k_keep - 1])
            bg_hit, bg_tot = k_keep - gt_hit, N - gt_tot
            for key in ("all", dom):
                a = accs[key]
                a["keep"].append(k_keep / float(N))
                a["gt_hit"] += gt_hit
                a["gt_tot"] += gt_tot
                a["sm_hit"] += sm_hit
                a["sm_tot"] += sm_tot
                a["bg_hit"] += bg_hit
                a["bg_tot"] += bg_tot
        return {
            k: {
                "keep_pct": 100.0 * float(np.mean(a["keep"])),
                "gt_pct": 100.0 * a["gt_hit"] / max(1, a["gt_tot"]),
                "sm_pct": 100.0 * a["sm_hit"] / max(1, a["sm_tot"]),
                "bg_pct": 100.0 * a["bg_hit"] / max(1, a["bg_tot"]),
            }
            for k, a in accs.items()
        }

    def find_iso_f(s: int, target_kp: float):
        lo, hi = 1.0, 5.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if eval_stage(s, "linear", factor=mid)["all"]["keep_pct"] < target_kp:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    win_stages = [eval_stage(s, "winsor_p95", factor=1.2) for s in range(4)]
    target_avg_kp = float(np.mean([w["all"]["keep_pct"] for w in win_stages]))
    lo, hi = 1.0, 5.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if float(np.mean([eval_stage(s, "linear", factor=mid)["all"]["keep_pct"] for s in range(4)])) < target_avg_kp:
            lo = mid
        else:
            hi = mid
    global_iso_f = 0.5 * (lo + hi)

    p0_4 = {"global_iso_factor": float(global_iso_f), "per_stage": [], "stage_avg": {}}
    print("\n=== P0-4 ISO-BUDGET STCA (dev_holdout 100 frames) ===")
    for s in range(4):
        N = cache[0][1][s][0].size
        lin_12 = eval_stage(s, "linear", factor=1.2)
        win_p95 = win_stages[s]
        tkp = win_p95["all"]["keep_pct"]
        fs = find_iso_f(s, tkp)
        lin_iso = eval_stage(s, "linear", factor=fs)
        lin_giso = eval_stage(s, "linear", factor=global_iso_f)
        k_fix = int(round((tkp / 100.0) * N))
        fix_tk = eval_stage(s, "fixed_topk", fixed_k=k_fix)
        p0_4["per_stage"].append({
            "stage": s + 1, "N_tokens": int(N), "iso_factor_stage": float(fs), "fixed_k": int(k_fix),
            "linear_f12": lin_12, "linear_iso": lin_iso, "linear_global_iso": lin_giso,
            "winsor_p95_f12": win_p95, "fixed_topk": fix_tk,
        })
        print(f"  Stage {s+1} (target={tkp:.2f}%, f*_s={fs:.3f}, k_fix={k_fix}):")
        for mn, md in [("linear_f12", lin_12), ("linear_iso", lin_iso), ("winsor_p95", win_p95), ("fixed_topk", fix_tk)]:
            print(
                f"    {mn:11s} | ALL {md['all']['keep_pct']:5.2f}% (GT {md['all']['gt_pct']:5.2f}/Sm {md['all']['sm_pct']:5.2f}/BG {md['all']['bg_pct']:5.2f}) "
                f"| CHAL {md['challenge']['keep_pct']:5.2f}% (GT {md['challenge']['gt_pct']:5.2f}/Sm {md['challenge']['sm_pct']:5.2f}) "
                f"| NORM {md['normal']['keep_pct']:5.2f}% (GT {md['normal']['gt_pct']:5.2f}/Sm {md['normal']['sm_pct']:5.2f})"
            )

    for mn in ("linear_f12", "linear_iso", "linear_global_iso", "winsor_p95_f12", "fixed_topk"):
        p0_4["stage_avg"][mn] = {
            dom: {
                metric: float(np.mean([st[mn][dom][metric] for st in p0_4["per_stage"]]))
                for metric in ("keep_pct", "gt_pct", "sm_pct", "bg_pct")
            }
            for dom in ("all", "challenge", "normal")
        }
    print(f"  [GLOBAL ISO f*={global_iso_f:.3f}] Stage-Avg:")
    for mn in ("linear_f12", "linear_iso", "linear_global_iso", "winsor_p95_f12", "fixed_topk"):
        a = p0_4["stage_avg"][mn]
        print(
            f"    {mn:18s} | ALL {a['all']['keep_pct']:5.2f}% (GT {a['all']['gt_pct']:5.2f}/Sm {a['all']['sm_pct']:5.2f}/BG {a['all']['bg_pct']:5.2f}) "
            f"| CHAL {a['challenge']['keep_pct']:5.2f}% (GT {a['challenge']['gt_pct']:5.2f}/Sm {a['challenge']['sm_pct']:5.2f}) "
            f"| NORM {a['normal']['keep_pct']:5.2f}% (GT {a['normal']['gt_pct']:5.2f}/Sm {a['normal']['sm_pct']:5.2f})"
        )

    d = load_json()
    d.setdefault("meta", {})["p0_4_elapsed_sec"] = time.time() - t0
    d["meta"]["n_frames"] = len(cache)
    d["p0_4_iso_budget_stca"] = p0_4
    save_json(d)
    print(f"[P0-4 DONE] Saved {OUT_JSON} in {time.time()-t0:.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", required=True, choices=["p0_3", "p0_4"])
    args = ap.parse_args()
    if args.only == "p0_3":
        run_p0_3()
    else:
        run_p0_4()


if __name__ == "__main__":
    main()
