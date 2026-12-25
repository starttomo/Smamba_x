import argparse
import contextlib
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from hydra import initialize_config_dir, compose
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

CLASSES_6 = ("car", "person", "bus", "truck", "2-wheeler", "3-wheeler")


def compute_coco_breakdown(gt_frame_list, dt_frame_list, height=736, width=1280):
    from utils.evaluation.prophesee.metrics.coco_eval import _to_coco_format

    flattened_gt, flattened_dt = [], []
    for gt_boxes, dt_boxes in zip(gt_frame_list, dt_frame_list):
        if len(gt_boxes) == 0:
            continue
        flattened_gt.append(gt_boxes)
        flattened_dt.append(dt_boxes)

    num_det = sum(d.size for d in flattened_dt)
    out = {"AP": 0.0, "AP_50": 0.0, "AP_75": 0.0, "AP_S": 0.0, "AP_M": 0.0, "AP_L": 0.0}
    per_cls = {c: 0.0 for c in CLASSES_6}
    if num_det == 0 or len(flattened_gt) == 0:
        return out, per_cls

    categories = [{"id": i + 1, "name": c, "supercategory": "none"} for i, c in enumerate(CLASSES_6)]
    dataset, results = _to_coco_format(flattened_gt, flattened_dt, categories, height=height, width=width)
    coco_gt = COCO()
    coco_gt.dataset = dataset
    coco_gt.createIndex()
    coco_pred = coco_gt.loadRes(results)
    ev = COCOeval(coco_gt, coco_pred, "bbox")
    ev.params.imgIds = np.arange(1, len(flattened_gt) + 1, dtype=int)
    ev.evaluate()
    ev.accumulate()
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        ev.summarize()
    keys = ("AP", "AP_50", "AP_75", "AP_S", "AP_M", "AP_L")
    for idx, k in enumerate(keys):
        out[k] = round(float(ev.stats[idx]) * 100.0, 2)
    prec = ev.eval["precision"]  # (T, R, K, A, M)
    for k, cname in enumerate(CLASSES_6):
        pk = prec[:, :, k, 0, 2]
        valid = pk[pk > -1]
        per_cls[cname] = round(float(np.mean(valid) * 100.0), 2) if valid.size > 0 else 0.0
    return out, per_cls


def save_coco_preds_json(out_path, all_names, gt_by_seq, dt_by_seq, height=736, width=1280):
    """Save 24-sequence raw COCO dt predictions JSON (skipping empty-GT frames to match COCOeval)."""
    from utils.evaluation.prophesee.metrics.coco_eval import _to_coco_format

    categories = [{"id": i + 1, "name": c, "supercategory": "none"} for i, c in enumerate(CLASSES_6)]
    images_meta = []
    flat_gt, flat_dt = [], []
    for sname in all_names:
        for f_idx, (g_p, d_p) in enumerate(zip(gt_by_seq[sname], dt_by_seq[sname])):
            if len(g_p) == 0:
                continue
            flat_gt.append(g_p)
            flat_dt.append(d_p)
            images_meta.append({
                "image_id": len(flat_gt),
                "sequence": sname,
                "frame_idx": int(f_idx),
                "t": int(g_p["t"][0]) if "t" in g_p.dtype.names and len(g_p) > 0 else 0,
            })

    _, results = _to_coco_format(flat_gt, flat_dt, categories, height=height, width=width)
    clean_results = [
        {
            "image_id": int(r["image_id"]),
            "category_id": int(r["category_id"]),
            "score": float(r["score"]),
            "bbox": [float(x) for x in r["bbox"]],
        }
        for r in results
    ]
    payload = {
        "categories": categories,
        "num_images": len(images_meta),
        "num_detections": len(clean_results),
        "images": images_meta,
        "detections": clean_results,
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload), encoding="utf-8")
    return len(images_meta), len(clean_results)


def benchmark_bs1_forward(mod, padder, sample_tensors, warmup_frames=20):
    """Pure-GPU model-forward-only latency benchmark (batch_size=1, excl dataloader).
    Keeps only a single reusable padded GPU input buffer to reflect true BS=1 peak VRAM.
    Returns explicit metadata dict; values are None when CUDA is unavailable.
    """
    meta = {
        "scope": "model_forward_only_excl_dataloader",
        "batch_size": 1,
        "warmup_frames": int(warmup_frames),
        "measured_frames": 0,
        "status": "NOT_TESTED_NO_CUDA",
        "baseline_allocated_mib": None,
        "inference_ms_per_frame": None,
        "inference_fps": None,
        "peak_vram_mib": None,
    }
    if not torch.cuda.is_available() or not sample_tensors:
        return meta

    n_total = len(sample_tensors)
    gpu_buf = padder.pad_tensor_ev_repr(sample_tensors[0].float()).cuda(non_blocking=False)
    prev_states = None
    bb_feats = None
    states = None
    with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.float16):
        for i in range(int(warmup_frames)):
            t_cpu_pad = padder.pad_tensor_ev_repr(sample_tensors[i % n_total].float())
            gpu_buf.copy_(t_cpu_pad, non_blocking=False)
            bb_feats, states = mod.mdl.forward_backbone(x=gpu_buf, previous_states=prev_states)
            _ = mod.mdl.forward_detect(backbone_features=bb_feats)
            prev_states = [(h.detach(), c.detach()) for (h, c) in states]
        prev_states = None
        bb_feats = None
        states = None
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        baseline_allocated_mib = round(torch.cuda.memory_allocated() / (1024 ** 2), 1)
        torch.cuda.reset_peak_memory_stats()

        elapsed = 0.0
        for t in sample_tensors:
            t_cpu_pad = padder.pad_tensor_ev_repr(t.float())
            gpu_buf.copy_(t_cpu_pad, non_blocking=False)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            bb_feats, states = mod.mdl.forward_backbone(x=gpu_buf, previous_states=prev_states)
            _ = mod.mdl.forward_detect(backbone_features=bb_feats)
            torch.cuda.synchronize()
            elapsed += time.perf_counter() - t0
            prev_states = [(h.detach(), c.detach()) for (h, c) in states]

    peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    ms_per_frame = round((elapsed * 1000.0) / max(1, n_total), 3)
    fps = round(n_total / max(1e-6, elapsed), 2)
    del gpu_buf, prev_states, bb_feats, states
    torch.cuda.empty_cache()
    meta.update({
        "measured_frames": int(n_total),
        "infer_sec": round(elapsed, 4),
        "status": "OK",
        "baseline_allocated_mib": baseline_allocated_mib,
        "inference_ms_per_frame": ms_per_frame,
        "inference_fps": fps,
        "peak_vram_mib": peak_vram_mib,
    })
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="/root/autodl-tmp/event/peod_event_processed_u8_zstd")
    ap.add_argument("--bs", type=int, default=6)
    ap.add_argument("--step", type=int, default=20000)
    ap.add_argument("--save_preds", default=None, help="Optional path to save 24-seq raw COCO dt predictions JSON (default: None).")
    ap.add_argument("--override", action="append", default=[])
    args = ap.parse_args()

    sys.path.insert(0, args.repo)
    from config.modifier import dynamically_modify_train_config
    from data.genx_utils.collate import custom_collate
    from data.genx_utils.sequence_for_streaming import SequenceForIter
    from data.utils.types import DataType, DatasetType
    from models.detection.yolox.utils.boxes import postprocess
    from modules.utils.detection import BackboneFeatureSelector
    from modules.utils.fetch import fetch_model_module
    from utils.evaluation.prophesee.io.box_loading import to_prophesee

    t_start = time.time()
    with initialize_config_dir(config_dir=f"{args.repo}/config", version_base="1.2"):
        cfg = compose(
            config_name="train",
            overrides=[
                "dataset=peod",
                f"+experiment={args.exp}",
                f"dataset.path={args.data}",
                "hardware.gpus=[0]",
                *args.override,
            ],
        )
    dynamically_modify_train_config(cfg)
    mod = fetch_model_module(cfg)
    ckpt = torch.load(args.ckpt, map_location="cpu")
    mod.load_state_dict(ckpt["state_dict"], strict=True)
    has_cuda = torch.cuda.is_available()
    mod = mod.cuda().eval() if has_cuda else mod.eval()

    n_params = sum(p.numel() for p in mod.mdl.parameters())
    bb = mod.mdl.backbone
    weights_info = {"params_total": int(n_params)}
    if hasattr(bb, "hf_s8_scale") and bb.hf_s8_scale is not None:
        s = bb.hf_s8_scale.detach().float()
        weights_info["hf_s8_scale"] = {
            "mean": round(float(s.mean()), 4),
            "abs_mean": round(float(s.abs().mean()), 4),
            "min": round(float(s.min()), 4),
            "max": round(float(s.max()), 4),
        }
    if hasattr(bb, "hr_folding") and bb.hr_folding is not None:
        na = torch.sigmoid(bb.hr_folding.noise_alpha.detach().float())
        eb = torch.sigmoid(bb.hr_folding.edge_beta.detach().float())
        weights_info["noise_alpha_sig"] = {
            "mean": round(float(na.mean()), 4),
            "min": round(float(na.min()), 4),
            "max": round(float(na.max()), 4),
        }
        weights_info["edge_beta_sig"] = {
            "mean": round(float(eb.mean()), 4),
            "min": round(float(eb.min()), 4),
            "max": round(float(eb.max()), 4),
        }
        if hasattr(bb.hr_folding, "flicker_logit") and bb.hr_folding.flicker_logit is not None:
            fl_s = 0.25 + 2.25 * torch.sigmoid(bb.hr_folding.flicker_logit.detach().float())
            weights_info["flicker_strength"] = round(float(fl_s.item()), 4)
            weights_info["anti_flicker_tau"] = round(float(bb.hr_folding.anti_flicker_tau), 4)
    weights_info["stca_winsorize_q"] = float(bb.stca_winsorize_q) if getattr(bb, "stca_winsorize_q", None) is not None else None
    print("[Internal Weights]", json.dumps(weights_info), flush=True)

    padder = mod.input_padder
    conf_thre = float(cfg.model.postprocess.confidence_threshold)
    nms_thre = float(cfg.model.postprocess.nms_threshold)
    num_classes = int(cfg.model.head.num_classes)
    print(f"[Eval Config] repo={args.repo} exp={args.exp} ckpt={args.ckpt} conf={conf_thre} nms={nms_thre} ncls={num_classes} bs={args.bs}", flush=True)

    val_root = Path(args.data) / "val"
    seq_dirs = sorted([d for d in val_root.iterdir() if d.is_dir()])
    assert len(seq_dirs) == 24, f"Expected 24 val seqs, got {len(seq_dirs)}"

    gt_by_seq = {d.name: [] for d in seq_dirs}
    dt_by_seq = {d.name: [] for d in seq_dirs}
    pairs = []
    for d in seq_dirs:
        s = SequenceForIter(
            path=d,
            ev_representation_name=cfg.dataset.ev_repr_name,
            sequence_length=int(cfg.dataset.sequence_length),
            dataset_type=DatasetType.GEN4,
            downsample_by_factor_2=bool(cfg.dataset.downsample_by_factor_2),
        )
        pairs.append((d, s))
    pairs.sort(key=lambda x: len(x[1]), reverse=True)

    bs = args.bs
    n_groups = (len(pairs) + bs - 1) // bs
    if has_cuda:
        torch.cuda.reset_peak_memory_stats()
    total_infer_sec = 0.0
    total_frames = 0
    bench_samples_bs1 = []
    BENCH_MEASURE_FRAMES = 100
    for g_idx in range(0, len(pairs), bs):
        g0 = time.time()
        group = pairs[g_idx : g_idx + bs]
        group_dirs = [p[0] for p in group]
        group_seqs = [p[1] for p in group]
        seq_states = [None] * len(group_seqs)
        max_steps = max(len(s) for s in group_seqs)

        for step_idx in range(max_steps):
            active = [i for i, s in enumerate(group_seqs) if step_idx < len(s)]
            samples = [group_seqs[i][step_idx] for i in active]
            data = custom_collate(samples)
            ev_seq = data[DataType.EV_REPR]
            sparse_seq = data[DataType.OBJLABELS_SEQ]

            if len(bench_samples_bs1) < BENCH_MEASURE_FRAMES:
                for tidx in range(len(ev_seq)):
                    if len(bench_samples_bs1) >= BENCH_MEASURE_FRAMES:
                        break
                    bench_samples_bs1.append(ev_seq[tidx][0:1].clone())

            if all(seq_states[i] is None for i in active):
                prev_states = None
            else:
                n_stages = len(seq_states[active[0]])
                prev_states = []
                for s_i in range(n_stages):
                    h_cat = torch.cat([seq_states[i][s_i][0] for i in active], dim=0)
                    c_cat = torch.cat([seq_states[i][s_i][1] for i in active], dim=0)
                    prev_states.append((h_cat, c_cat))

            selector = BackboneFeatureSelector()
            obj_labels = []
            obj_seq_names = []
            if has_cuda:
                torch.cuda.synchronize()
            t_inf0 = time.perf_counter()
            amp_ctx = torch.cuda.amp.autocast(dtype=torch.float16) if has_cuda else contextlib.nullcontext()
            with torch.no_grad(), amp_ctx:
                for tidx in range(len(ev_seq)):
                    ev_in = ev_seq[tidx].cuda(non_blocking=True).float() if has_cuda else ev_seq[tidx].float()
                    ev_t = padder.pad_tensor_ev_repr(ev_in)
                    total_frames += len(active)
                    bb_feats, states = mod.mdl.forward_backbone(x=ev_t, previous_states=prev_states)
                    prev_states = states
                    cur_labels, valid_idx = sparse_seq[tidx].get_valid_labels_and_batch_indices()
                    if len(cur_labels) > 0:
                        selector.add_backbone_features(backbone_features=bb_feats, selected_indices=valid_idx)
                        obj_labels.extend(cur_labels)
                        for v in valid_idx:
                            obj_seq_names.append(group_dirs[active[v]].name)

                for pos, seq_i in enumerate(active):
                    seq_states[seq_i] = [(h[pos : pos + 1].detach(), c[pos : pos + 1].detach()) for (h, c) in prev_states]

                if len(obj_labels) == 0:
                    if has_cuda:
                        torch.cuda.synchronize()
                    total_infer_sec += time.perf_counter() - t_inf0
                    continue
                sel_feats = selector.get_batched_backbone_features()
                preds, _ = mod.mdl.forward_detect(backbone_features=sel_feats)
                pred_proc = postprocess(prediction=preds, num_classes=num_classes, conf_thre=conf_thre, nms_thre=nms_thre)
            if has_cuda:
                torch.cuda.synchronize()
            total_infer_sec += time.perf_counter() - t_inf0

            gt_proph, dt_proph = to_prophesee(obj_labels, pred_proc)
            for sname, g_p, d_p in zip(obj_seq_names, gt_proph, dt_proph):
                gt_by_seq[sname].append(g_p)
                dt_by_seq[sname].append(d_p)

        vram_str = f"{torch.cuda.max_memory_allocated() / (1024**2):.0f} MiB" if has_cuda else "null"
        print(f"Group {g_idx//bs + 1}/{n_groups} ({len(group_dirs)} seqs, max_steps={max_steps}) done in {time.time()-g0:.1f}s | peak_vram={vram_str}", flush=True)

    eval_loop_peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024**2), 1) if has_cuda else None
    eval_loop_ms_per_frame = round((total_infer_sec * 1000.0) / max(1, total_frames), 3) if has_cuda else None
    eval_loop_fps = round(total_frames / max(1e-6, total_infer_sec), 2) if has_cuda else None

    # Release BS=6 eval loop GPU tensors before BS=1 peak VRAM benchmark
    seq_states = prev_states = bb_feats = sel_feats = preds = pred_proc = ev_in = ev_t = states = selector = None
    if has_cuda:
        gc.collect()
        torch.cuda.empty_cache()

    latency_benchmark = benchmark_bs1_forward(mod, padder, bench_samples_bs1, warmup_frames=20)
    efficiency = {
        "total_frames": int(total_frames),
        "eval_batch_size": int(bs),
        "eval_loop_infer_sec": round(total_infer_sec, 2) if has_cuda else None,
        "eval_loop_ms_per_frame": eval_loop_ms_per_frame,
        "eval_loop_fps": eval_loop_fps,
        "eval_loop_peak_vram_mib": eval_loop_peak_vram_mib,
        "baseline_allocated_mib": latency_benchmark["baseline_allocated_mib"],
        "inference_ms_per_frame": latency_benchmark["inference_ms_per_frame"],
        "inference_fps": latency_benchmark["inference_fps"],
        "peak_vram_mib": latency_benchmark["peak_vram_mib"],
    }

    chal_names = [f"sequence_{i:03d}" for i in range(1, 13)]
    norm_names = [f"sequence_{i:03d}" for i in range(13, 25)]
    all_names = chal_names + norm_names

    if args.save_preds:
        n_img, n_det = save_coco_preds_json(args.save_preds, all_names, gt_by_seq, dt_by_seq)
        print(f"[Saved Raw Preds] path={args.save_preds} images={n_img} detections={n_det}", flush=True)

    overall_m, overall_cls = compute_coco_breakdown([g for n in all_names for g in gt_by_seq[n]], [d for n in all_names for d in dt_by_seq[n]])
    chal_m, chal_cls = compute_coco_breakdown([g for n in chal_names for g in gt_by_seq[n]], [d for n in chal_names for d in dt_by_seq[n]])
    norm_m, norm_cls = compute_coco_breakdown([g for n in norm_names for g in gt_by_seq[n]], [d for n in norm_names for d in dt_by_seq[n]])

    chal_per_seq = {}
    for n in chal_names:
        sm, _ = compute_coco_breakdown(gt_by_seq[n], dt_by_seq[n])
        chal_per_seq[n] = {
            "AP": sm["AP"], "AP_50": sm["AP_50"], "AP_S": sm["AP_S"],
            "gt": int(sum(len(x) for x in gt_by_seq[n])),
            "dt": int(sum(len(x) for x in dt_by_seq[n])),
        }

    norm_per_seq = {}
    for n in norm_names:
        sm, _ = compute_coco_breakdown(gt_by_seq[n], dt_by_seq[n])
        norm_per_seq[n] = {
            "AP": sm["AP"], "AP_50": sm["AP_50"], "AP_S": sm["AP_S"],
            "gt": int(sum(len(x) for x in gt_by_seq[n])),
            "dt": int(sum(len(x) for x in dt_by_seq[n])),
        }

    report = {
        "step": args.step,
        "ckpt": args.ckpt,
        "conf_thre": conf_thre,
        "elapsed_sec": round(time.time() - t_start, 1),
        "inference_ms_per_frame": latency_benchmark["inference_ms_per_frame"],
        "inference_fps": latency_benchmark["inference_fps"],
        "peak_vram_mib": latency_benchmark["peak_vram_mib"],
        "latency_benchmark": latency_benchmark,
        "weights_info": weights_info,
        "efficiency": efficiency,
        "overall": {"metrics": overall_m, "per_class": overall_cls},
        "challenge": {"metrics": chal_m, "per_class": chal_cls, "per_seq": chal_per_seq},
        "normal": {"metrics": norm_m, "per_class": norm_cls, "per_seq": norm_per_seq},
    }
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== SUMMARY @ STEP {args.step} (conf>={conf_thre}) ===", flush=True)
    print("LatencyBS1:", json.dumps(latency_benchmark), flush=True)
    print("Efficiency:", json.dumps(efficiency), flush=True)
    print("Overall  :", overall_m, "| cls:", overall_cls, flush=True)
    print("Challenge:", chal_m, "| cls:", chal_cls, flush=True)
    print("Normal   :", norm_m, "| cls:", norm_cls, flush=True)
    print("Chal/Seq :", json.dumps(chal_per_seq), flush=True)
    print("Norm/Seq :", json.dumps(norm_per_seq), flush=True)
    print("EVAL_24SEQ_DONE", flush=True)


if __name__ == "__main__":
    main()
