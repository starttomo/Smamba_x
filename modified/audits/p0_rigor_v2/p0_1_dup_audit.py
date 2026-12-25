"""P0-1: Cross-split duplication & near-duplicate audit between train (97) and val/test (24)."""
import hashlib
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
OUT_JSON = Path("/root/autodl-tmp/Smamba_x/modified/audits/p0_rigor_v2/p0_1_dup_results.json")


def frame_descriptor(x_u8: np.ndarray) -> np.ndarray:
    """Downsample (20, 720, 1280) -> sum polarity/time -> (18, 32) L2-normalized vector."""
    s = x_u8.sum(axis=0, dtype=np.float32)  # (720, 1280)
    d = s.reshape(18, 40, 32, 40).mean(axis=(1, 3)).reshape(-1)
    nrm = float(np.linalg.norm(d))
    if nrm > 1e-8:
        d = d / nrm
    return d


def scan_split(split: str):
    split_dir = DATA_ROOT / split
    seqs = sorted(p for p in split_dir.iterdir() if p.is_dir())
    records = []
    frame_md5s = []
    descs = []
    for p in seqs:
        ev_dir = p / "event_representations_v2" / "stacked_histogram_dt=33_nbins=10"
        h5_path = ev_dir / "event_representations.h5"
        ts_path = ev_dir / "timestamps_us.npy"
        ld_path = p / "labels_v2" / "labels.npz"
        h5_bytes = int(h5_path.stat().st_size)
        ts = np.load(ts_path) if ts_path.exists() else None
        ld = np.load(ld_path)
        n_obj = int(len(ld["objframe_idx_2_label_idx"]))
        n_box = int(len(ld["labels"]))
        with h5py.File(h5_path, "r") as hf:
            ds = hf["data"]
            shape = list(ds.shape)
            n_frames = int(shape[0])
            sample_idxs = sorted(set([0, n_frames // 2, max(0, n_frames - 1)]))
            f_md5 = {}
            for idx in sample_idxs:
                arr = ds[idx]
                h = hashlib.md5(arr.tobytes()).hexdigest()
                f_md5[int(idx)] = h
                frame_md5s.append((f"{split}/{p.name}", int(idx), h))
                descs.append((f"{split}/{p.name}", int(idx), frame_descriptor(arr)))
        rec = {
            "seq": f"{split}/{p.name}",
            "h5_bytes": h5_bytes,
            "h5_shape": shape,
            "n_objframes": n_obj,
            "n_boxes": n_box,
            "ts_len": int(len(ts)) if ts is not None else None,
            "ts_t0": int(ts[0]) if ts is not None and len(ts) > 0 else None,
            "ts_t_end": int(ts[-1]) if ts is not None and len(ts) > 0 else None,
            "ts_dur_us": int(ts[-1] - ts[0]) if ts is not None and len(ts) > 1 else None,
            "sample_md5": f_md5,
        }
        records.append(rec)
    return records, frame_md5s, descs


def main():
    t0 = time.time()
    print("[P0-1] Scanning train (97)...")
    tr_recs, tr_md5s, tr_descs = scan_split("train")
    print(f"  train scanned: {len(tr_recs)} seqs, {len(tr_md5s)} sampled frames ({time.time()-t0:.1f}s)")
    print("[P0-1] Scanning val/test (24)...")
    va_recs, va_md5s, va_descs = scan_split("val")
    print(f"  val scanned: {len(va_recs)} seqs, {len(va_md5s)} sampled frames ({time.time()-t0:.1f}s)")

    # 1. Exact h5_bytes + h5_shape collisions
    tr_size_map = {}
    for r in tr_recs:
        tr_size_map.setdefault((r["h5_bytes"], tuple(r["h5_shape"])), []).append(r["seq"])
    size_collisions = []
    for r in va_recs:
        key = (r["h5_bytes"], tuple(r["h5_shape"]))
        if key in tr_size_map:
            size_collisions.append({"val": r["seq"], "train": tr_size_map[key], "h5_bytes": r["h5_bytes"], "h5_shape": r["h5_shape"]})

    # 2. Exact timestamps_us (t0, t_end, ts_len) collisions
    tr_ts_map = {}
    for r in tr_recs:
        if r["ts_t0"] is not None:
            tr_ts_map.setdefault((r["ts_len"], r["ts_t0"], r["ts_t_end"]), []).append(r["seq"])
    ts_collisions = []
    for r in va_recs:
        key = (r["ts_len"], r["ts_t0"], r["ts_t_end"])
        if key in tr_ts_map:
            ts_collisions.append({"val": r["seq"], "train": tr_ts_map[key], "ts_key": list(key)})

    # 2b. Also check (n_frames, ts_dur_us) identical duration check
    tr_dur_map = {}
    for r in tr_recs:
        tr_dur_map.setdefault((r["h5_shape"][0], r["ts_dur_us"]), []).append(r["seq"])
    dur_collisions = []
    for r in va_recs:
        key = (r["h5_shape"][0], r["ts_dur_us"])
        if key in tr_dur_map:
            dur_collisions.append({"val": r["seq"], "train": tr_dur_map[key], "n_frames_dur_us": list(key)})

    # 3. Exact raw frame MD5 collisions
    tr_md5_map = {}
    for seq, idx, h in tr_md5s:
        tr_md5_map.setdefault(h, []).append(f"{seq}[f{idx}]")
    md5_collisions = []
    for seq, idx, h in va_md5s:
        if h in tr_md5_map:
            md5_collisions.append({"val": f"{seq}[f{idx}]", "train": tr_md5_map[h], "md5": h})

    # 4. Pairwise cosine similarity on 18x32 descriptors (all sampled frames)
    tr_mat = np.stack([d[2] for d in tr_descs], axis=0)  # (N_tr, 576)
    va_mat = np.stack([d[2] for d in va_descs], axis=0)  # (N_va, 576)
    sim = va_mat @ tr_mat.T  # (N_va, N_tr)
    # Get top-10 highest cross-split frame pairs (unique seq-pair top-5 too)
    flat_idx = np.argsort(sim.ravel())[::-1][:50]
    top_frame_pairs = []
    top_seq_pairs = []
    seen_sp = set()
    for fi in flat_idx:
        vi = int(fi // tr_mat.shape[0])
        ti = int(fi % tr_mat.shape[0])
        s = float(sim[vi, ti])
        item = {
            "val": f"{va_descs[vi][0]}[f{va_descs[vi][1]}]",
            "train": f"{tr_descs[ti][0]}[f{tr_descs[ti][1]}]",
            "cosine": s,
        }
        if len(top_frame_pairs) < 10:
            top_frame_pairs.append(item)
        sp = (va_descs[vi][0], tr_descs[ti][0])
        if sp not in seen_sp and len(top_seq_pairs) < 5:
            seen_sp.add(sp)
            top_seq_pairs.append(item)

    res = {
        "meta": {
            "train_seqs": len(tr_recs),
            "val_seqs": len(va_recs),
            "cross_split_seq_pairs": len(tr_recs) * len(va_recs),
            "train_sampled_frames": len(tr_md5s),
            "val_sampled_frames": len(va_md5s),
            "elapsed_sec": time.time() - t0,
        },
        "exact_h5_bytes_and_shape_collisions": size_collisions,
        "exact_timestamps_collisions": ts_collisions,
        "exact_nframes_and_duration_collisions": dur_collisions,
        "exact_frame_md5_collisions": md5_collisions,
        "cos_sim_summary": {
            "max": float(sim.max()),
            "p99": float(np.percentile(sim, 99)),
            "p95": float(np.percentile(sim, 95)),
            "median": float(np.median(sim)),
            "n_ge_095": int((sim >= 0.95).sum()),
            "n_ge_098": int((sim >= 0.98).sum()),
            "n_ge_099": int((sim >= 0.99).sum()),
        },
        "top_5_seq_pairs": top_seq_pairs,
        "top_10_frame_pairs": top_frame_pairs,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print("\n=== P0-1 SUMMARY ===")
    print(f"  h5_bytes+shape collisions : {len(size_collisions)}")
    print(f"  timestamps (len,t0,t_end) : {len(ts_collisions)}")
    print(f"  (n_frames, dur_us) match  : {len(dur_collisions)}")
    print(f"  frame MD5 collisions      : {len(md5_collisions)}")
    print(f"  cosine max/p99/p95/med    : {res['cos_sim_summary']['max']:.4f} / {res['cos_sim_summary']['p99']:.4f} / {res['cos_sim_summary']['p95']:.4f} / {res['cos_sim_summary']['median']:.4f}")
    print(f"  top-5 cross-split pairs:")
    for it in top_seq_pairs:
        print(f"    {it['val']} <-> {it['train']}: cos={it['cosine']:.4f}")
    print(f"[DONE] Saved {OUT_JSON} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
