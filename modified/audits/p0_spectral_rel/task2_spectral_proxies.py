"""Priority 2 (Exploratory, PURE NumPy - NO PyTorch): Short-window temporal spectral & literature proxies.
Strictly uses frozen config/splits/peod_dev_holdout.txt (10 train seqs x 10 frames = 100 frames, 0 test touch).
Note: Chal_HeavyGlare_BG (S>15) is a high-intensity hard background proxy, NOT ground-truth sensor noise.
"""
import gc
import json
import os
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
OUT_JSON = REPO / "modified" / "audits" / "p0_spectral_rel" / "task2_spectral_proxies.json"


def parse_split():
    items = []
    for line in SPLIT_FILE.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        rel, dom = line.split()
        items.append((rel, dom))
    assert len(items) == 10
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


def avg2(arr: np.ndarray) -> np.ndarray:
    return 0.25 * (arr[0::2, 0::2] + arr[0::2, 1::2] + arr[1::2, 0::2] + arr[1::2, 1::2])


def pool_or(m: np.ndarray) -> np.ndarray:
    return m[0::2, 0::2] | m[0::2, 1::2] | m[1::2, 0::2] | m[1::2, 1::2]


def box3_sum(arr: np.ndarray) -> np.ndarray:
    p = np.pad(arr, ((1, 1), (1, 1)), mode="constant", constant_values=0.0)
    out = np.zeros_like(arr, dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            out += p[dy : dy + arr.shape[0], dx : dx + arr.shape[1]]
    return out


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


def calibrate_tau(vals: np.ndarray, target_sup: float = 0.75) -> float:
    lo, hi = 1e-8, max(1.0, float(vals.max()) * 10.0)
    def sup(t):
        r = vals / t
        return float(np.mean(1.0 - 1.0 / (1.0 + r * r)))
    while sup(hi) > target_sup and hi < 1e9:
        hi *= 2.0
    while sup(lo) < target_sup and lo > 1e-12:
        lo *= 0.5
    for _ in range(64):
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


def compute_frame_metrics_s2(x_np: np.ndarray):
    """Returns dict of 10 (360, 640) float32 maps + (720, 1280) dom_phase_deg & dom_cpower & px_sum."""
    H, W = x_np.shape[1], x_np.shape[2]
    p = x_np[:10]  # (10, H, W)
    n = x_np[10:]  # (10, H, W)
    px_sum = p.sum(axis=0, dtype=np.float32) + n.sum(axis=0, dtype=np.float32)
    act = px_sum > 0
    ys, xs = np.nonzero(act)

    # Active-only temporal sequences (M, 10)
    pa = p[:, ys, xs].T.astype(np.float32)  # (M, 10)
    na = n[:, ys, xs].T.astype(np.float32)  # (M, 10)
    sa = px_sum[ys, xs]
    log_s = np.log1p(sa)
    da = pa - na

    # 1. Flip count & F_flip
    flips_a = np.zeros(pa.shape[0], dtype=np.float32)
    prev_sign = np.zeros(pa.shape[0], dtype=np.int8)
    for t in range(10):
        cur_sign = np.sign(da[:, t]).astype(np.int8)
        flips_a += ((cur_sign != 0) & (prev_sign != 0) & (cur_sign != prev_sign)).astype(np.float32)
        nz = cur_sign != 0
        prev_sign = np.where(nz, cur_sign, prev_sign)
    f_flip_a = flips_a / 9.0
    g_a = (f_flip_a * f_flip_a) * log_s

    # 2. Short-window HF energy on d_t = P_t - N_t (10-pt rfft -> k=0..5)
    D = np.fft.rfft(da, axis=1)  # (M, 6) complex
    D_pow = (D.real * D.real + D.imag * D.imag).astype(np.float32)
    e_hf_a = D_pow[:, 3:6].sum(axis=1) / (D_pow.sum(axis=1) + 1e-6)
    e_hf_w_a = (e_hf_a * e_hf_a) * log_s
    del D, D_pow

    # 3. Demeaned P_t, N_t spectral coupling (magnitude & anti-phase real part) + dominant HF phase diff
    p_dm = pa - pa.mean(axis=1, keepdims=True)
    n_dm = na - na.mean(axis=1, keepdims=True)
    P_f = np.fft.rfft(p_dm, axis=1)
    N_f = np.fft.rfft(n_dm, axis=1)
    P_pow = (P_f.real * P_f.real + P_f.imag * P_f.imag).sum(axis=1).astype(np.float32)
    N_pow = (N_f.real * N_f.real + N_f.imag * N_f.imag).sum(axis=1).astype(np.float32)
    denom = np.sqrt(P_pow * N_pow) + 1e-6

    cross_hf = P_f[:, 3:6] * np.conj(N_f[:, 3:6])  # (M, 3)
    cross_mag_hf = np.abs(cross_hf).astype(np.float32)
    gamma_mag_a = cross_mag_hf.sum(axis=1) / denom
    gamma_mag_w_a = gamma_mag_a * log_s
    gamma_anti_a = np.maximum(0.0, -cross_hf.real.sum(axis=1).astype(np.float32)) / denom
    gamma_anti_w_a = gamma_anti_a * log_s

    # Dominant HF bin phase diff in [0, 180] deg
    dom_k = np.argmax(cross_mag_hf, axis=1)
    row_idx = np.arange(pa.shape[0])
    dom_cp = cross_mag_hf[row_idx, dom_k]
    dom_c = cross_hf[row_idx, dom_k]
    dom_phase_deg_a = np.abs(np.degrees(np.angle(dom_c))).astype(np.float32)
    del P_f, N_f, p_dm, n_dm, cross_hf, cross_mag_hf

    # 4. SPIF polarity-blind hot proxy: active_bins/10 * log1p(S)
    active_bins_a = ((pa + na) > 0).sum(axis=1).astype(np.float32)
    spif_a = (active_bins_a / 10.0) * log_s

    # Scatter back to (720, 1280) and compute PFD-B 3x3 neighborhood flip density
    def scatter(vals):
        m = np.zeros((H, W), dtype=np.float32)
        m[ys, xs] = vals
        return m

    flips_map = scatter(flips_a)
    act_f = act.astype(np.float32)
    pfd_b_map = (box3_sum(flips_map) / (box3_sum(act_f) + 1e-6)) * act_f

    dom_phase_map = np.full((H, W), -1.0, dtype=np.float32)
    dom_phase_map[ys, xs] = dom_phase_deg_a
    dom_cp_map = np.zeros((H, W), dtype=np.float32)
    dom_cp_map[ys, xs] = dom_cp

    maps_s2 = {
        "S_s2": avg2(px_sum),
        "g_s2": avg2(scatter(g_a)),
        "ShortWin_HF_pure": avg2(scatter(e_hf_a)),
        "ShortWin_HF_weighted": avg2(scatter(e_hf_w_a)),
        "PN_Mag_pure": avg2(scatter(gamma_mag_a)),
        "PN_Mag_weighted": avg2(scatter(gamma_mag_w_a)),
        "PN_Anti_pure": avg2(scatter(gamma_anti_a)),
        "PN_Anti_weighted": avg2(scatter(gamma_anti_w_a)),
        "PFD_B_proxy": avg2(pfd_b_map),
        "SPIF_Hot_proxy": avg2(scatter(spif_a)),
    }
    return maps_s2, px_sum, dom_phase_map, dom_cp_map


def summarize_phase(deg_list):
    if not deg_list:
        return {"n": 0}
    a = np.concatenate(deg_list).astype(np.float32)
    return {
        "n": int(a.size),
        "mean_deg": float(a.mean()),
        "p25_deg": float(np.percentile(a, 25)),
        "p50_deg": float(np.percentile(a, 50)),
        "p75_deg": float(np.percentile(a, 75)),
        "pct_lt_45_inphase": 100.0 * float((a < 45.0).mean()),
        "pct_45_to_135_quad": 100.0 * float(((a >= 45.0) & (a <= 135.0)).mean()),
        "pct_gt_135_antiphase": 100.0 * float((a > 135.0).mean()),
    }


def main():
    t0 = time.time()
    rng = np.random.default_rng(42)
    split_items = parse_split()

    metric_specs = {
        "S_s2": ("AvgPool2x2(sum_t(P_t+N_t))", "iso_calibrated_on_dev_holdout"),
        "g_s2": ("AvgPool2x2(F_flip^2 * log1p(S))", "iso_calibrated_on_dev_holdout (exp2 baseline form)"),
        "ShortWin_HF_pure": ("AvgPool2x2(sum_{k=3..5}|D_k|^2 / (sum_{k=0..5}|D_k|^2 + 1e-6)), D=rfft(P-N)", "iso_calibrated_on_dev_holdout"),
        "ShortWin_HF_weighted": ("AvgPool2x2(E_hf^2 * log1p(S))", "iso_calibrated_on_dev_holdout"),
        "PN_Mag_pure": ("AvgPool2x2(sum_{k=3..5}|P~_k*conj(N~_k)| / (sqrt(EP*EN)+1e-6)), demeaned rfft", "iso_calibrated_on_dev_holdout"),
        "PN_Mag_weighted": ("AvgPool2x2(gamma_mag * log1p(S))", "iso_calibrated_on_dev_holdout"),
        "PN_Anti_pure": ("AvgPool2x2(max(0, -sum_{k=3..5} Re(P~_k*conj(N~_k))) / (sqrt(EP*EN)+1e-6))", "iso_calibrated_on_dev_holdout"),
        "PN_Anti_weighted": ("AvgPool2x2(gamma_anti * log1p(S))", "iso_calibrated_on_dev_holdout"),
        "PFD_B_proxy": ("AvgPool2x2((box3(flips)/(box3(active)+1e-6))*active)", "iso_calibrated_on_dev_holdout"),
        "SPIF_Hot_proxy": ("AvgPool2x2((active_bins/10)*log1p(S))", "iso_calibrated_on_dev_holdout"),
    }
    mnames = list(metric_specs.keys())
    regs = ("Chal_HeavyGlare_BG", "Norm_Bright_GT", "Chal_Dense_GT", "Sparse_Small_GT", "Normal_BG")
    # Narrow band masks for 15 < S_s2 <= 25
    buf = {r: {m: [] for m in mnames} for r in regs}
    buf_narrow = {"Chal_HeavyGlare_BG": {m: [] for m in mnames}, "Norm_Bright_GT": {m: [] for m in mnames}}
    # Per-sequence storage for target regions
    seq_buf = {rel: {r: {m: [] for m in mnames} for r in ("Chal_HeavyGlare_BG", "Chal_Dense_GT", "Sparse_Small_GT", "Norm_Bright_GT")} for rel, _ in split_items}
    phase_chal, phase_norm = [], []

    CAP_NORM_BG = 1500
    CAP_DENSE_GT = 3000

    def cap_arr(arr: np.ndarray, cap: int):
        if arr.size <= cap:
            return arr
        return arr[rng.choice(arr.size, size=cap, replace=False)]

    print(f"[Task 2] Pure NumPy spectral & proxy controls on {len(split_items)} dev_holdout seqs...")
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
                maps_s2, px_sum, dom_phase, dom_cp = compute_frame_metrics_s2(x_np)
                del x_np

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

                # Phase difference distribution (720p S>15, cross-power > 1e-6)
                if dom == "challenge":
                    pm = (px_sum > 15.0) & (~gt_any) & (dom_cp > 1e-6) & (dom_phase >= 0.0)
                    if pm.any():
                        phase_chal.append(dom_phase[pm])
                else:
                    pm = (px_sum > 15.0) & gt_any & (dom_cp > 1e-6) & (dom_phase >= 0.0)
                    if pm.any():
                        phase_norm.append(dom_phase[pm])

                s_s2 = maps_s2["S_s2"]
                gt_s2 = pool_or(gt_any)
                act_s2 = pool_or(active)
                m_map = {"Sparse_Small_GT": pool_or(small_gt) & act_s2}
                if dom == "challenge":
                    m_map["Chal_HeavyGlare_BG"] = (s_s2 > 15.0) & (~gt_s2)
                    m_map["Chal_Dense_GT"] = pool_or(dense_gt) & act_s2
                    m_nar = (s_s2 > 15.0) & (s_s2 <= 25.0) & (~gt_s2)
                    if m_nar.any():
                        for mn in mnames:
                            buf_narrow["Chal_HeavyGlare_BG"][mn].append(maps_s2[mn][m_nar])
                else:
                    m_map["Norm_Bright_GT"] = (s_s2 > 15.0) & gt_s2
                    m_map["Normal_BG"] = act_s2 & (~gt_s2) & (s_s2 <= 15.0)
                    m_nar = (s_s2 > 15.0) & (s_s2 <= 25.0) & gt_s2
                    if m_nar.any():
                        for mn in mnames:
                            buf_narrow["Norm_Bright_GT"][mn].append(maps_s2[mn][m_nar])

                for reg, m in m_map.items():
                    if not m.any():
                        continue
                    cap = CAP_NORM_BG if reg == "Normal_BG" else (CAP_DENSE_GT if reg == "Chal_Dense_GT" else None)
                    for mn in mnames:
                        v = maps_s2[mn][m]
                        if reg in seq_buf[rel]:
                            seq_buf[rel][reg][mn].append(v)
                        buf[reg][mn].append(cap_arr(v, cap) if cap else v)
                del maps_s2, px_sum, dom_phase, dom_cp
        gc.collect()
        print(f"  [Task 2] done {rel} ({dom})")

    def cat_reg(r, m):
        return np.concatenate(buf[r][m]).astype(np.float32) if buf[r][m] else np.array([], dtype=np.float32)

    def cat_nar(r, m):
        return np.concatenate(buf_narrow[r][m]).astype(np.float32) if buf_narrow[r][m] else np.array([], dtype=np.float32)

    counts = {r: int(cat_reg(r, "S_s2").size) for r in regs}
    counts_narrow = {r: int(cat_nar(r, "S_s2").size) for r in ("Chal_HeavyGlare_BG", "Norm_Bright_GT")}
    phase_summary = {
        "Chal_HeavyGlare_BG_720p_Sgt15": summarize_phase(phase_chal),
        "Norm_Bright_GT_720p_Sgt15": summarize_phase(phase_norm),
    }

    print("\n=== TASK 2 REGION COUNTS ===")
    print("  s=2 full (S>15):", counts)
    print("  s=2 narrow (15<S<=25):", counts_narrow)
    print("=== DOMINANT HF PHASE DIFF (|Δφ| deg, cross_power > 1e-6) ===")
    print("  Chal_HeavyGlare_BG:", json.dumps(phase_summary["Chal_HeavyGlare_BG_720p_Sgt15"]))
    print("  Norm_Bright_GT    :", json.dumps(phase_summary["Norm_Bright_GT_720p_Sgt15"]))

    print("\n=== TASK 2 SUMMARY (calibrated to 75.00% sup on Chal_HeavyGlare_BG S>15) ===")
    metrics_out = {}
    for mn in mnames:
        glare = cat_reg("Chal_HeavyGlare_BG", mn)
        tau = calibrate_tau(glare, target_sup=0.75)
        rets = {r: ret_pct(cat_reg(r, mn), tau) for r in regs}
        auc_full = float(tie_aware_auc(glare, cat_reg("Norm_Bright_GT", mn), rng=rng))
        auc_nar = float(tie_aware_auc(cat_nar("Chal_HeavyGlare_BG", mn), cat_nar("Norm_Bright_GT", mn), rng=rng))

        # Per-sequence metrics at this tau*
        per_seq = {}
        chal_sups, chal_dense_rets, chal_sm_rets, norm_bgt_rets = [], [], [], []
        for rel, dom in split_items:
            row = {"domain": dom}
            if dom == "challenge":
                for reg, lbl in [("Chal_HeavyGlare_BG", "heavy_glare"), ("Chal_Dense_GT", "dense_gt"), ("Sparse_Small_GT", "small_gt")]:
                    arr = np.concatenate(seq_buf[rel][reg][mn]).astype(np.float32) if seq_buf[rel][reg][mn] else np.array([], dtype=np.float32)
                    if arr.size > 0:
                        rv = ret_pct(arr, tau)
                        if lbl == "heavy_glare":
                            row["heavy_glare_sup_pct"] = round(100.0 - rv, 2)
                            row["heavy_glare_n"] = int(arr.size)
                            chal_sups.append(100.0 - rv)
                        elif lbl == "dense_gt":
                            row["dense_gt_ret_pct"] = round(rv, 2)
                            row["dense_gt_n"] = int(arr.size)
                            chal_dense_rets.append(rv)
                        else:
                            row["small_gt_ret_pct"] = round(rv, 2)
                            row["small_gt_n"] = int(arr.size)
                            chal_sm_rets.append(rv)
            else:
                arr = np.concatenate(seq_buf[rel]["Norm_Bright_GT"][mn]).astype(np.float32) if seq_buf[rel]["Norm_Bright_GT"][mn] else np.array([], dtype=np.float32)
                if arr.size > 0:
                    rv = ret_pct(arr, tau)
                    row["norm_bright_gt_ret_pct"] = round(rv, 2)
                    row["norm_bright_gt_n"] = int(arr.size)
                    norm_bgt_rets.append(rv)
            per_seq[rel] = row

        fdef, psrc = metric_specs[mn]
        metrics_out[mn] = {
            "formula_def": fdef,
            "param_source": psrc,
            "used_dev_for_selection": True,
            "hard_negative_note": "Chal_HeavyGlare_BG (S>15) is a high-intensity hard background proxy, NOT sensor noise GT.",
            "tau_75sup": float(tau),
            "chal_heavy_glare_sup_pct": 100.0 - rets["Chal_HeavyGlare_BG"],
            "retention_pct": rets,
            "auc_full_S_gt_15": auc_full,
            "auc_narrow_15_to_25": auc_nar,
            "seq_macro_summary": {
                "chal_heavy_glare_sup_mean": float(np.mean(chal_sups)) if chal_sups else None,
                "chal_heavy_glare_sup_std": float(np.std(chal_sups)) if chal_sups else None,
                "chal_dense_gt_ret_mean": float(np.mean(chal_dense_rets)) if chal_dense_rets else None,
                "chal_small_gt_ret_mean": float(np.mean(chal_sm_rets)) if chal_sm_rets else None,
                "norm_bright_gt_ret_mean": float(np.mean(norm_bgt_rets)) if norm_bgt_rets else None,
                "norm_bright_gt_ret_std": float(np.std(norm_bgt_rets)) if norm_bgt_rets else None,
            },
            "per_seq": per_seq,
        }
        print(
            f"  {mn:21s} tau*={tau:7.4f} | NormBGT={rets['Norm_Bright_GT']:5.2f}% "
            f"ChalDense={rets['Chal_Dense_GT']:5.2f}% SmallGT={rets['Sparse_Small_GT']:5.2f}% NormBG={rets['Normal_BG']:5.2f}% "
            f"| AUC_full={auc_full:.4f} AUC_15_25={auc_nar:.4f}"
        )

    payload = {
        "meta": {
            "split_file": str(SPLIT_FILE),
            "n_seqs": len(split_items),
            "n_frames": 100,
            "counts_s2_full_S_gt_15": counts,
            "counts_s2_narrow_15_to_25": counts_narrow,
            "elapsed_sec": round(time.time() - t0, 1),
            "note": "Exploratory pure-NumPy spectral & literature proxy controls. Chal_HeavyGlare_BG (S>15) is a high-intensity hard background proxy, NOT ground-truth noise.",
        },
        "phase_diff_analysis": phase_summary,
        "metrics": metrics_out,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\n[Task 2 DONE] Saved {OUT_JSON} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
