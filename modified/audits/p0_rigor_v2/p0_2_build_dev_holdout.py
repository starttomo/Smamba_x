"""P0-2: Build frozen independent 10-seq train-only dev_holdout split (0 overlap with test & prior dev_stat)."""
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

DATA_ROOT = Path("/root/autodl-tmp/event/peod_event_processed_u8_zstd")
REPO = Path("/root/autodl-tmp/Smamba_x")
OUT_SPLIT = REPO / "config" / "splits" / "peod_dev_holdout.txt"
OUT_JSON = REPO / "modified" / "audits" / "p0_rigor_v2" / "p0_2_dev_holdout_stats.json"

PRIOR_DEV_STAT = {
    "sequence_003", "sequence_012", "sequence_014", "sequence_015", "sequence_029",
    "sequence_058", "sequence_066", "sequence_075", "sequence_084", "sequence_093",
}


def scan_seq(seq_name: str, n_frames: int = 10):
    seq_dir = DATA_ROOT / "train" / seq_name
    ev_dir = seq_dir / "event_representations_v2" / "stacked_histogram_dt=33_nbins=10"
    h5_path = ev_dir / "event_representations.h5"
    obj2repr = np.load(ev_dir / "objframe_idx_2_repr_idx.npy")
    ld = np.load(seq_dir / "labels_v2" / "labels.npz")
    labels, obj2lbl = ld["labels"], ld["objframe_idx_2_label_idx"]
    n_obj = len(obj2lbl)
    objs = sorted(set(int(i) for i in np.linspace(0, n_obj - 1, num=min(n_frames, n_obj), dtype=int)))

    gt_cnt = 0
    sm_cnt = 0
    heavy_glare_bg_s2 = 0
    bright_gt_s2 = 0
    bright_gt_720 = 0
    dense_gt_px = 0
    small_gt_px = 0
    with h5py.File(h5_path, "r") as hf:
        ds = hf["data"]
        for oi in objs:
            ri = int(obj2repr[oi])
            x = ds[ri]
            px_sum = x.sum(axis=0, dtype=np.uint16)  # (720, 1280)
            s_s2 = 0.25 * (
                px_sum[0::2, 0::2].astype(np.float32)
                + px_sum[0::2, 1::2].astype(np.float32)
                + px_sum[1::2, 0::2].astype(np.float32)
                + px_sum[1::2, 1::2].astype(np.float32)
            )
            start = int(obj2lbl[oi])
            end = int(obj2lbl[oi + 1]) if oi + 1 < n_obj else len(labels)
            gt_m = np.zeros((720, 1280), dtype=bool)
            dense_m = np.zeros((720, 1280), dtype=bool)
            small_m = np.zeros((720, 1280), dtype=bool)
            act = px_sum > 0
            for row in labels[start:end]:
                x1, y1, bw, bh = float(row["x"]), float(row["y"]), float(row["w"]), float(row["h"])
                if bw <= 0 or bh <= 0:
                    continue
                ix1, iy1 = max(0, int(x1)), max(0, int(y1))
                ix2, iy2 = min(1280, int(np.ceil(x1 + bw))), min(720, int(np.ceil(y1 + bh)))
                if ix2 <= ix1 or iy2 <= iy1:
                    continue
                gt_cnt += 1
                gt_m[iy1:iy2, ix1:ix2] = True
                sub_act = act[iy1:iy2, ix1:ix2]
                if sub_act.size > 0 and float(sub_act.mean()) >= 0.70:
                    dense_m[iy1:iy2, ix1:ix2] = True
                if bw * bh < 1024.0:
                    sm_cnt += 1
                    small_m[iy1:iy2, ix1:ix2] = True
            gt_s2 = gt_m[0::2, 0::2] | gt_m[0::2, 1::2] | gt_m[1::2, 0::2] | gt_m[1::2, 1::2]
            heavy_glare_bg_s2 += int(((s_s2 > 15.0) & (~gt_s2)).sum())
            bright_gt_s2 += int(((s_s2 > 15.0) & gt_s2).sum())
            bright_gt_720 += int(((px_sum > 15) & gt_m).sum())
            dense_gt_px += int((act & dense_m).sum())
            small_gt_px += int((act & small_m).sum())
    return {
        "seq": seq_name,
        "seq_idx": int(seq_name.split("_")[1]),
        "n_obj_total": int(n_obj),
        "frames_sampled": len(objs),
        "gt_cnt": int(gt_cnt),
        "sm_cnt": int(sm_cnt),
        "heavy_glare_bg_s2": int(heavy_glare_bg_s2),
        "bright_gt_s2": int(bright_gt_s2),
        "bright_gt_720": int(bright_gt_720),
        "dense_gt_px": int(dense_gt_px),
        "small_gt_px": int(small_gt_px),
    }


def pick_non_adjacent(cands, k=5, min_gap=2):
    picked = []
    for c in cands:
        if all(abs(c["seq_idx"] - p["seq_idx"]) >= min_gap for p in picked):
            picked.append(c)
            if len(picked) == k:
                return picked
    # relax gap if needed
    for c in cands:
        if c not in picked:
            picked.append(c)
            if len(picked) == k:
                return picked
    return picked


def main():
    t0 = time.time()
    chal_pool = [f"sequence_{i:03d}" for i in range(1, 34) if f"sequence_{i:03d}" not in PRIOR_DEV_STAT]
    norm_pool = [f"sequence_{i:03d}" for i in range(54, 98) if f"sequence_{i:03d}" not in PRIOR_DEV_STAT]
    print(f"[P0-2] Candidate pools: {len(chal_pool)} challenge, {len(norm_pool)} normal (excl prior 10 dev_stat)")

    chal_stats = []
    for i, s in enumerate(chal_pool, 1):
        st = scan_seq(s, 10)
        chal_stats.append(st)
        if i % 10 == 0 or i == len(chal_pool):
            print(f"  scanned chal {i}/{len(chal_pool)} ({time.time()-t0:.1f}s)")
    norm_stats = []
    for i, s in enumerate(norm_pool, 1):
        st = scan_seq(s, 10)
        norm_stats.append(st)
        if i % 10 == 0 or i == len(norm_pool):
            print(f"  scanned norm {i}/{len(norm_pool)} ({time.time()-t0:.1f}s)")

    # Rank challenge: must have real GT (>=10) and prefer rich glare + dense/small GT
    chal_ranked = sorted(
        chal_stats,
        key=lambda d: (d["gt_cnt"] >= 10, d["heavy_glare_bg_s2"] > 1000, d["dense_gt_px"] > 500 or d["small_gt_px"] > 100, d["heavy_glare_bg_s2"]),
        reverse=True,
    )
    # Pick top 5 non-adjacent challenge sequences, ensuring we have substantial dense & small GT coverage
    chal_picked = pick_non_adjacent(chal_ranked, k=5, min_gap=2)
    # If small_gt_px sum is 0, swap last picked with highest small_gt_px challenge seq that has glare > 0
    if sum(d["small_gt_px"] for d in chal_picked) == 0:
        sm_cands = [d for d in chal_stats if d not in chal_picked and d["small_gt_px"] > 0 and d["heavy_glare_bg_s2"] > 500]
        sm_cands.sort(key=lambda d: (d["small_gt_px"], d["heavy_glare_bg_s2"]), reverse=True)
        if sm_cands:
            chal_picked[-1] = sm_cands[0]

    # Rank normal: prioritize strong bright_gt_s2 (for P0-3 same-intensity S>15 control!) + dense_gt + small_gt
    norm_ranked = sorted(
        norm_stats,
        key=lambda d: (d["bright_gt_s2"] > 500, d["small_gt_px"] > 500, d["bright_gt_s2"]),
        reverse=True,
    )
    norm_picked = pick_non_adjacent(norm_ranked, k=5, min_gap=2)

    chal_picked.sort(key=lambda d: d["seq_idx"])
    norm_picked.sort(key=lambda d: d["seq_idx"])

    OUT_SPLIT.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# PEOD Frozen Independent dev_holdout Split (10 sequences = 5 Challenge + 5 Normal)",
        "# ZERO overlap with 24 official test/val sequences (val/sequence_001..024).",
        "# ZERO overlap with 10 prior dev_stat sequences (003,012,014,015,029,058,066,075,084,093).",
        "# Standard workflow: use 87 train / 10 dev_holdout for short-run screening & ablations;",
        "# after freezing final method, retrain on full 97 train and evaluate ONCE on 24 official test.",
        "# Challenge (from train/challenge 001..033):",
    ]
    for d in chal_picked:
        lines.append(f"train/{d['seq']} challenge")
    lines.append("# Normal (from train/normal 054..097):")
    for d in norm_picked:
        lines.append(f"train/{d['seq']} normal")
    OUT_SPLIT.write_text("\n".join(lines) + "\n")

    summary = {
        "meta": {"elapsed_sec": time.time() - t0, "excluded_prior_dev_stat": sorted(PRIOR_DEV_STAT)},
        "challenge_picked": chal_picked,
        "normal_picked": norm_picked,
        "totals_picked": {
            "chal_heavy_glare_bg_s2": sum(d["heavy_glare_bg_s2"] for d in chal_picked),
            "chal_dense_gt_px": sum(d["dense_gt_px"] for d in chal_picked),
            "chal_small_gt_px": sum(d["small_gt_px"] for d in chal_picked),
            "norm_bright_gt_s2": sum(d["bright_gt_s2"] for d in norm_picked),
            "norm_bright_gt_720": sum(d["bright_gt_720"] for d in norm_picked),
            "norm_dense_gt_px": sum(d["dense_gt_px"] for d in norm_picked),
            "norm_small_gt_px": sum(d["small_gt_px"] for d in norm_picked),
        },
        "all_challenge_scanned": chal_stats,
        "all_normal_scanned": norm_stats,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print("\n=== P0-2 FROZEN dev_holdout ===")
    for d in chal_picked:
        print(f"  CHAL train/{d['seq']}: glare_s2={d['heavy_glare_bg_s2']}, dense_gt={d['dense_gt_px']}, small_gt={d['small_gt_px']}, gt={d['gt_cnt']}")
    for d in norm_picked:
        print(f"  NORM train/{d['seq']}: bright_gt_s2={d['bright_gt_s2']}, bright_gt_720={d['bright_gt_720']}, dense_gt={d['dense_gt_px']}, small_gt={d['small_gt_px']}, gt={d['gt_cnt']}")
    print("Totals:", summary["totals_picked"])
    print(f"[DONE] Saved {OUT_SPLIT} & {OUT_JSON} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
