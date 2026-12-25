"""Priority 1: Reliability-Guided STCA 2x2 Factorial Control vs Winsorized p95.
Strictly uses frozen config/splits/peod_dev_holdout.txt (10 train seqs x 10 frames = 100 frames, 0 test touch).
Single-threaded, compact prefix-sum cache (< 1 GiB RAM).
"""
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
import torch
import torch.nn.functional as F

torch.set_num_threads(1)

REPO = Path("/root/autodl-tmp/Smamba_x")
sys.path.insert(0, str(REPO))
from models.detection.recurrent_backbone.utils import get_gaussian_kernel

DATA_ROOT = Path("/root/autodl-tmp/event/peod_event_processed_u8_zstd")
SPLIT_FILE = REPO / "config" / "splits" / "peod_dev_holdout.txt"
OUT_JSON = REPO / "modified" / "audits" / "p0_spectral_rel" / "task1_rel_stca_2x2.json"

LOCKED_TAU = 0.35
MIN_KEEP = 0.10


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


def compute_g_and_s_s2(x_np: np.ndarray):
    """Exact p2_t10 F_flip^2 * log1p(S) and S averaged to s=2 (360, 640)."""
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
    f_flip = flips / 9.0
    px_sum = x_np.sum(axis=0, dtype=np.float32)
    g_raw = (f_flip * f_flip) * np.log1p(px_sum)
    g_s2 = 0.25 * (g_raw[0::2, 0::2] + g_raw[0::2, 1::2] + g_raw[1::2, 0::2] + g_raw[1::2, 1::2])
    s_s2 = 0.25 * (px_sum[0::2, 0::2] + px_sum[0::2, 1::2] + px_sum[1::2, 0::2] + px_sum[1::2, 1::2])
    return g_s2, s_s2


def build_score_rec(score_arr: np.ndarray, gm_flat: np.ndarray, sm_flat: np.ndarray, gl_flat: np.ndarray):
    ord_desc = np.argsort(-score_arr, kind="mergesort")
    vals_asc = score_arr[ord_desc][::-1].copy()
    gt_pref = np.cumsum(gm_flat[ord_desc], dtype=np.int32)
    sm_pref = np.cumsum(sm_flat[ord_desc], dtype=np.int32)
    gl_pref = np.cumsum(gl_flat[ord_desc], dtype=np.int32)
    return (vals_asc, gt_pref, sm_pref, gl_pref)


def main():
    t0 = time.time()
    split_items = parse_split()
    hr_sd_path = Path("/tmp/glare_stca_diag/hr_sd_v32clean.pt")
    assert hr_sd_path.exists(), f"Missing {hr_sd_path}"
    noise_alpha = torch.load(hr_sd_path, map_location="cpu")["noise_alpha"].float().view(1, 20, 1, 1)
    bins = torch.arange(1, 11, dtype=torch.float32)
    w_p2t10 = torch.cat([bins, bins], dim=0).view(1, 20, 1, 1)
    g_weight = get_gaussian_kernel(kernel_size=5).weight.data.clone().float()

    def compute_st_haar_x_time(x_t: torch.Tensor) -> torch.Tensor:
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

    cache = []
    print(f"[Task 1] Caching Stage 1-4 x_time, R=w_clean(tau={LOCKED_TAU}), and glare masks on 10 dev_holdout seqs...")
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

                # Reliability map R at s=2 (360, 640), pad bottom 8 rows with 1.0 -> (368, 640)
                g_s2, s_s2 = compute_g_and_s_s2(x_np)
                r_s2 = (1.0 / (1.0 + (g_s2 / LOCKED_TAU) ** 2)).astype(np.float32)
                r_t = F.pad(torch.from_numpy(r_s2).unsqueeze(0).unsqueeze(0), (0, 0, 0, 8), value=1.0)
                r_t = F.avg_pool2d(r_t, 2, 2)  # Stage 1: (1, 1, 184, 320)

                # Challenge Heavy_Glare_BG mask at s=2 (s_s2 > 15 & outside GT), pad bottom 8 rows with 0
                if dom == "challenge":
                    gt_s2 = np.zeros((360, 640), dtype=bool)
                    for (x1, y1, x2, y2, _) in boxes:
                        ix1, iy1 = max(0, int(np.floor(x1 / 2.0))), max(0, int(np.floor(y1 / 2.0)))
                        ix2, iy2 = min(640, int(np.ceil(x2 / 2.0))), min(360, int(np.ceil(y2 / 2.0)))
                        if ix2 > ix1 and iy2 > iy1:
                            gt_s2[iy1:iy2, ix1:ix2] = True
                    gl_s2 = ((s_s2 > 15.0) & (~gt_s2)).astype(np.float32)
                    gl_t = F.pad(torch.from_numpy(gl_s2).unsqueeze(0).unsqueeze(0), (0, 0, 0, 8), value=0.0)
                    gl_t = F.max_pool2d(gl_t, 2, 2)  # Stage 1: (1, 1, 184, 320)
                else:
                    gl_t = None

                # Exact STHaarFolding x_time -> AvgPool(2) -> Gaussian(5)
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
                    arr_raw = xt.flatten().numpy().astype(np.float32, copy=True)
                    arr_r = r_t.flatten().numpy().astype(np.float32, copy=True)
                    arr_r05 = np.sqrt(np.clip(arr_r, 0.0, 1.0)).astype(np.float32)

                    gm = np.zeros((Hs, Ws), dtype=bool)
                    sm = np.zeros((Hs, Ws), dtype=bool)
                    for (x1, y1, x2, y2, area) in boxes:
                        ix1, iy1 = max(0, int(np.floor(x1 / stride))), max(0, int(np.floor(y1 / stride)))
                        ix2, iy2 = min(Ws, int(np.ceil(x2 / stride))), min(Hs, int(np.ceil(y2 / stride)))
                        if ix2 > ix1 and iy2 > iy1:
                            gm[iy1:iy2, ix1:ix2] = True
                            if area < 1024.0:
                                sm[iy1:iy2, ix1:ix2] = True
                    gm_f = gm.ravel()
                    sm_f = sm.ravel()
                    if gl_t is not None:
                        gl_f = (gl_t.flatten().numpy() > 0.5) & (~gm_f)
                    else:
                        gl_f = np.zeros_like(gm_f)

                    rec_raw = build_score_rec(arr_raw, gm_f, sm_f, gl_f)
                    rec_r10 = build_score_rec(arr_raw * arr_r, gm_f, sm_f, gl_f)
                    rec_r05 = build_score_rec(arr_raw * arr_r05, gm_f, sm_f, gl_f)

                    mu_raw = float(arr_raw.mean())
                    mu_r = float((arr_raw * arr_r).sum() / (arr_r.sum() + 1e-6))
                    act = arr_raw[arr_raw > 0]
                    mu_q95 = float(np.minimum(arr_raw, float(np.quantile(act, 0.95))).mean()) if act.size >= 20 else mu_raw

                    st_recs.append({
                        "raw": rec_raw,
                        "r10": rec_r10,
                        "r05": rec_r05,
                        "mu_raw": mu_raw,
                        "mu_r": mu_r,
                        "mu_q95": mu_q95,
                    })
                    if s_idx < 3:
                        xt = F.avg_pool2d(xt, 2, 2)
                        r_t = F.avg_pool2d(r_t, 2, 2)
                        if gl_t is not None:
                            gl_t = F.max_pool2d(gl_t, 2, 2)
                del xt, r_t, gl_t
                cache.append((rel, dom, st_recs))
        gc.collect()
        print(f"  [Task 1] cached {rel} ({dom})")

    def eval_all(score_key: str, mean_key: str, factor: float = 1.2, fixed_ks=None):
        def make_acc():
            return {"keep": [], "gt_hit": 0, "gt_tot": 0, "sm_hit": 0, "sm_tot": 0, "bg_hit": 0, "bg_tot": 0, "gl_hit": 0, "gl_tot": 0}
        per_stage = []
        seq_stage_accs = {rel: [make_acc() for _ in range(4)] for rel, _ in split_items}
        for s in range(4):
            accs = {"all": make_acc(), "challenge": make_acc(), "normal": make_acc()}
            for rel, dom, st_recs in cache:
                sr = st_recs[s]
                vals_asc, gt_pref, sm_pref, gl_pref = sr[score_key]
                N = vals_asc.size
                if fixed_ks is not None:
                    k_keep = max(1, min(int(fixed_ks[s]), N))
                else:
                    cc = sr[mean_key] / factor
                    k_raw = N - int(np.searchsorted(vals_asc, cc, side="left"))
                    min_k = max(1, int(N * MIN_KEEP))
                    k_keep = max(min_k, min(k_raw, N))
                gt_tot, sm_tot, gl_tot = int(gt_pref[-1]), int(sm_pref[-1]), int(gl_pref[-1])
                gt_hit, sm_hit, gl_hit = int(gt_pref[k_keep - 1]), int(sm_pref[k_keep - 1]), int(gl_pref[k_keep - 1])
                bg_hit, bg_tot = k_keep - gt_hit, N - gt_tot
                for bucket in (accs["all"], accs[dom], seq_stage_accs[rel][s]):
                    bucket["keep"].append(k_keep / float(N))
                    bucket["gt_hit"] += gt_hit
                    bucket["gt_tot"] += gt_tot
                    bucket["sm_hit"] += sm_hit
                    bucket["sm_tot"] += sm_tot
                    bucket["bg_hit"] += bg_hit
                    bucket["bg_tot"] += bg_tot
                    bucket["gl_hit"] += gl_hit
                    bucket["gl_tot"] += gl_tot

            def finalize(a):
                return {
                    "keep_pct": 100.0 * float(np.mean(a["keep"])),
                    "gt_pct": 100.0 * a["gt_hit"] / max(1, a["gt_tot"]),
                    "sm_pct": 100.0 * a["sm_hit"] / max(1, a["sm_tot"]) if a["sm_tot"] > 0 else None,
                    "bg_pct": 100.0 * a["bg_hit"] / max(1, a["bg_tot"]),
                    "chal_glare_passthrough_pct": (100.0 * a["gl_hit"] / a["gl_tot"]) if a["gl_tot"] > 0 else None,
                }
            per_stage.append({k: finalize(v) for k, v in accs.items()})

        stage_avg = {}
        for dom in ("all", "challenge", "normal"):
            stage_avg[dom] = {}
            for m in ("keep_pct", "gt_pct", "sm_pct", "bg_pct", "chal_glare_passthrough_pct"):
                vals = [st[dom][m] for st in per_stage if st[dom][m] is not None]
                stage_avg[dom][m] = float(np.mean(vals)) if vals else None

        per_seq = {}
        for rel, dom in split_items:
            seq_st = []
            for s in range(4):
                a = seq_stage_accs[rel][s]
                seq_st.append({
                    "keep_pct": 100.0 * float(np.mean(a["keep"])),
                    "gt_pct": 100.0 * a["gt_hit"] / max(1, a["gt_tot"]),
                    "sm_pct": 100.0 * a["sm_hit"] / max(1, a["sm_tot"]) if a["sm_tot"] > 0 else None,
                    "bg_pct": 100.0 * a["bg_hit"] / max(1, a["bg_tot"]),
                    "glare_passthrough_pct": (100.0 * a["gl_hit"] / a["gl_tot"]) if a["gl_tot"] > 0 else None,
                })
            per_seq[rel] = {"domain": dom}
            for m in ("keep_pct", "gt_pct", "sm_pct", "bg_pct", "glare_passthrough_pct"):
                vals = [x[m] for x in seq_st if x[m] is not None]
                per_seq[rel][m] = float(np.mean(vals)) if vals else None

        return {"per_stage": per_stage, "stage_avg": stage_avg, "per_seq_stage_avg": per_seq}

    def find_global_factor(score_key: str, mean_key: str, target_keep_pct: float):
        lo, hi = 0.5, 6.0
        # larger factor -> smaller cc -> larger keep_pct
        while eval_all(score_key, mean_key, factor=hi)["stage_avg"]["all"]["keep_pct"] < target_keep_pct and hi < 50.0:
            hi *= 2.0
        for _ in range(32):
            mid = 0.5 * (lo + hi)
            kp = eval_all(score_key, mean_key, factor=mid)["stage_avg"]["all"]["keep_pct"]
            if kp < target_keep_pct:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    # Anchor = Winsorized p95 (f=1.2)
    res_win = eval_all("raw", "mu_q95", factor=1.2)
    target_keep = res_win["stage_avg"]["all"]["keep_pct"]
    fixed_ks = [int(round((res_win["per_stage"][s]["all"]["keep_pct"] / 100.0) * cache[0][2][s]["raw"][0].size)) for s in range(4)]

    print(f"\n[Task 1] P0-4 anchor (winsor_p95_f12) Stage 1-4 avg keep = {target_keep:.3f}% | fixed_ks={fixed_ks}")

    strategies = [
        ("linear_f12", "raw", "mu_raw", 1.2, None,
         "score=x_time; cc=mean(x_time)/1.2; min_keep=0.10",
         "frozen_baseline_f12", False),
        ("linear_global_iso", "raw", "mu_raw", "ISO", None,
         "score=x_time; cc=mean(x_time)/factor*; min_keep=0.10",
         "iso_calibrated_on_dev_holdout", True),
        ("winsor_p95_f12", "raw", "mu_q95", 1.2, None,
         "score=x_time; cc=mean(clamp(x_time, max=q95_active))/1.2; min_keep=0.10",
         "frozen_prior_q95_f12", False),
        ("fixed_topk", "raw", "mu_raw", None, fixed_ks,
         "score=x_time; fixed per-frame k_s=round(mu_s*N_s)",
         "iso_calibrated_on_dev_holdout", True),
        ("R1_thresh_only", "raw", "mu_r", "ISO", None,
         "score=x_time; cc=(sum(R*x_time)/(sum(R)+1e-6))/factor*; R=1/(1+(g_s2/0.35)^2)",
         "frozen_from_prior_tau035 + iso_factor_on_dev_holdout", True),
        ("Score_only_a10", "r10", "mu_raw", "ISO", None,
         "score=R*x_time; cc=mean(x_time)/factor*; R=1/(1+(g_s2/0.35)^2)",
         "frozen_from_prior_tau035 + iso_factor_on_dev_holdout", True),
        ("Score_only_a05", "r05", "mu_raw", "ISO", None,
         "score=sqrt(R)*x_time; cc=mean(x_time)/factor*; R=1/(1+(g_s2/0.35)^2)",
         "frozen_from_prior_tau035 + iso_factor_on_dev_holdout", True),
        ("R2_dual_a10", "r10", "mu_r", "ISO", None,
         "score=R*x_time; cc=(sum(R*x_time)/(sum(R)+1e-6))/factor*; R=1/(1+(g_s2/0.35)^2)",
         "frozen_from_prior_tau035 + iso_factor_on_dev_holdout", True),
        ("R2_soft_a05", "r05", "mu_r", "ISO", None,
         "score=sqrt(R)*x_time; cc=(sum(R*x_time)/(sum(R)+1e-6))/factor*; R=1/(1+(g_s2/0.35)^2)",
         "frozen_from_prior_tau035 + iso_factor_on_dev_holdout", True),
    ]

    results = {}
    print("\n=== TASK 1: 2x2 RELIABILITY-GUIDED STCA (Stage 1-4 Avg, dev_holdout 100 frames) ===")
    for name, sk, mk, fac_spec, fks, fdef, psrc, used_dev in strategies:
        if fac_spec == "ISO":
            f_val = find_global_factor(sk, mk, target_keep)
            out = eval_all(sk, mk, factor=f_val)
        elif fks is not None:
            f_val = None
            out = eval_all(sk, mk, fixed_ks=fks)
        else:
            f_val = float(fac_spec)
            out = res_win if name == "winsor_p95_f12" else eval_all(sk, mk, factor=f_val)
        out["factor"] = round(f_val, 5) if f_val is not None else None
        out["formula_def"] = fdef
        out["param_source"] = psrc
        out["used_dev_for_selection"] = used_dev
        results[name] = out
        a, c, n = out["stage_avg"]["all"], out["stage_avg"]["challenge"], out["stage_avg"]["normal"]
        print(
            f"  {name:18s} f={str(out['factor']):>7s} | ALL {a['keep_pct']:5.2f}% (GT {a['gt_pct']:5.2f}/Sm {a['sm_pct']:5.2f}/BG {a['bg_pct']:5.2f}) "
            f"| CHAL {c['keep_pct']:5.2f}% (GT {c['gt_pct']:5.2f}/Sm {c['sm_pct']:5.2f}/GlPass {c['chal_glare_passthrough_pct']:5.2f}%) "
            f"| NORM {n['keep_pct']:5.2f}% (GT {n['gt_pct']:5.2f}/Sm {n['sm_pct']:5.2f})"
        )

    print("\n=== PER-SEQUENCE COMPARISON (key strategies: linear_global_iso vs winsor_p95 vs R1 vs Score_only_a10 vs R2 vs R2_soft) ===")
    key_strats = ["linear_global_iso", "winsor_p95_f12", "R1_thresh_only", "Score_only_a10", "R2_dual_a10", "R2_soft_a05"]
    for rel, dom in split_items:
        parts = []
        for ks in key_strats:
            ps = results[ks]["per_seq_stage_avg"][rel]
            short = ks.replace("linear_global_iso", "LinIso").replace("winsor_p95_f12", "Win95").replace("R1_thresh_only", "R1").replace("Score_only_a10", "Sc10").replace("R2_dual_a10", "R2").replace("R2_soft_a05", "R2s")
            sm_str = f"{ps['sm_pct']:5.1f}" if ps["sm_pct"] is not None else "  n/a"
            parts.append(f"{short}:{ps['keep_pct']:4.1f}/{ps['gt_pct']:4.1f}/{sm_str}")
        print(f"  {rel:19s} ({dom[:4]}): " + " | ".join(parts))

    payload = {
        "meta": {
            "split_file": str(SPLIT_FILE),
            "n_seqs": len(split_items),
            "n_frames": len(cache),
            "locked_tau": LOCKED_TAU,
            "min_keep_ratio": MIN_KEEP,
            "iso_anchor_strategy": "winsor_p95_f12",
            "iso_anchor_keep_pct": target_keep,
            "elapsed_sec": round(time.time() - t0, 1),
            "note": "Offline mechanism screening only on frozen dev_holdout; no tuning performed on official test.",
        },
        "strategies": results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\n[Task 1 DONE] Saved {OUT_JSON} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
