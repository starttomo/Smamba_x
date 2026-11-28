import os, sys, time, contextlib, types
from pathlib import Path
import h5py
import numpy as np
import torch
from hydra import initialize_config_dir, compose
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, "/root/Smamba_x")
from config.modifier import dynamically_modify_train_config
from data.genx_utils.collate import custom_collate_streaming
from data.genx_utils.sequence_for_streaming import SequenceForIter
from data.utils.types import DataType, DatasetType
from models.detection.yolox.utils.boxes import postprocess
from modules.utils.detection import BackboneFeatureSelector
from modules.utils.fetch import fetch_model_module
from utils.evaluation.prophesee.io.box_loading import to_prophesee
from utils.evaluation.prophesee.metrics.coco_eval import _match_times, _to_coco_format

CLASSES_6 = ("car", "person", "bus", "truck", "2-wheeler", "3-wheeler")

def run_coco(gt_list, dt_list, height=720, width=1280, classes=CLASSES_6):
    flattened_gt, flattened_dt = [], []
    for gt_boxes, dt_boxes in zip(gt_list, dt_list):
        if len(gt_boxes) > 1:
            assert np.all(gt_boxes["t"][1:] >= gt_boxes["t"][:-1])
        if len(dt_boxes) > 1:
            assert np.all(dt_boxes["t"][1:] >= dt_boxes["t"][:-1])
        all_ts = np.unique(gt_boxes["t"])
        gt_win, dt_win = _match_times(all_ts, gt_boxes, dt_boxes, time_tol=50000)
        flattened_gt.extend(gt_win)
        flattened_dt.extend(dt_win)

    categories = [{"id": i + 1, "name": name, "supercategory": "none"} for i, name in enumerate(classes)]
    dataset, results = _to_coco_format(flattened_gt, flattened_dt, categories, height=height, width=width)
    coco_gt = COCO()
    coco_gt.dataset = dataset
    with open(os.devnull, "w") as f, contextlib.redirect_stdout(f):
        coco_gt.createIndex()
        coco_pred = coco_gt.loadRes(results) if len(results) > 0 else coco_gt.loadRes([])
        coco_eval = COCOeval(coco_gt, coco_pred, "bbox")
        coco_eval.params.imgIds = np.arange(1, len(flattened_gt) + 1, dtype=int)
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

    out_keys = ("AP", "AP_50", "AP_75", "AP_S", "AP_M", "AP_L")
    res = {k: float(coco_eval.stats[i]) for i, k in enumerate(out_keys)}
    prec = coco_eval.eval["precision"]
    cls_aps = {}
    for k, name in enumerate(classes):
        p = prec[:, :, k, 0, 2]
        valid = p[p > -1]
        cls_aps[name] = float(valid.mean()) if valid.size > 0 else 0.0
    res["per_class"] = cls_aps
    return res

def rescale_boxes(box_list, scale=2.0):
    out = []
    for arr in box_list:
        c = arr.copy()
        if len(c) > 0:
            c["x"] *= scale
            c["y"] *= scale
            c["w"] *= scale
            c["h"] *= scale
        out.append(c)
    return out

def filter_conf(box_list, min_conf=0.10):
    return [arr[arr["class_confidence"] >= min_conf] if len(arr) > 0 else arr for arr in box_list]

def infer_model(label, overrides, ckpt_path, rescale_to_720=False):
    print(f"\n=== Running inference: {label} ===", flush=True)
    with initialize_config_dir(config_dir="/root/Smamba_x/config", version_base="1.2"):
        cfg = compose(config_name="val", overrides=overrides)
        dynamically_modify_train_config(cfg)

    module = fetch_model_module(cfg)
    module = module.load_from_checkpoint(ckpt_path, strict=False, full_config=cfg)
    module.cuda().eval()

    # Inspect noise_alpha if present
    if hasattr(module.mdl.backbone, "hr_folding") and module.mdl.backbone.hr_folding is not None:
        alpha = torch.sigmoid(module.mdl.backbone.hr_folding.noise_alpha).detach().cpu().flatten().numpy()
        on_a, off_a = alpha[:10], alpha[10:]
        print(f"Learned noise_alpha sigmoid | ON(0-9): min={on_a.min():.4f}, mean={on_a.mean():.4f}, max={on_a.max():.4f} | vals={np.round(on_a, 4).tolist()}", flush=True)
        print(f"Learned noise_alpha sigmoid | OFF(10-19): min={off_a.min():.4f}, mean={off_a.mean():.4f}, max={off_a.max():.4f} | vals={np.round(off_a, 4).tolist()}", flush=True)

    val_dir = Path("/root/autodl-tmp/event/peod_event_processed/val")
    seq_dirs = sorted([d for d in val_dir.iterdir() if d.is_dir()])

    seq_gts, seq_preds = {}, {}
    t0 = time.time()
    with torch.inference_mode():
        for s_idx, seq_dir in enumerate(seq_dirs):
            seq = SequenceForIter(
                path=seq_dir,
                ev_representation_name=cfg.dataset.ev_repr_name,
                sequence_length=cfg.dataset.sequence_length,
                dataset_type=DatasetType.GEN4,
                downsample_by_factor_2=cfg.dataset.downsample_by_factor_2,
            )
            h5f = h5py.File(str(seq.ev_repr_file), "r")
            h5_ds = h5f["data"]

            def fast_get_ev(self_seq, start_idx: int, end_idx: int):
                ev_repr = h5_ds[start_idx:end_idx]
                ev_repr = torch.from_numpy(ev_repr)
                if ev_repr.dtype != torch.uint8:
                    ev_repr = torch.asarray(ev_repr, dtype=torch.float32)
                ev_repr = torch.split(ev_repr, 1, dim=0)
                return [x[0] for x in ev_repr]

            seq._get_event_repr_torch = types.MethodType(fast_get_ev, seq)

            gts_seq, preds_seq = [], []
            prev_states = None
            try:
                for idx in range(len(seq)):
                    batch = custom_collate_streaming(([seq[idx]], 0))
                    data = batch["data"]
                    ev_seq = data[DataType.EV_REPR]
                    lbl_seq = data[DataType.OBJLABELS_SEQ]
                    if bool(data[DataType.IS_FIRST_SAMPLE][0]):
                        prev_states = None

                    feat_sel = BackboneFeatureSelector()
                    obj_labels = []
                    with torch.cuda.amp.autocast(enabled=True):
                        for tidx in range(len(ev_seq)):
                            ev = ev_seq[tidx].cuda(non_blocking=True).float()
                            ev = module.input_padder.pad_tensor_ev_repr(ev)
                            feats, prev_states = module.mdl.forward_backbone(x=ev, previous_states=prev_states)
                            cur_lbls, valid_idx = lbl_seq[tidx].get_valid_labels_and_batch_indices()
                            if len(cur_lbls) > 0:
                                feat_sel.add_backbone_features(backbone_features=feats, selected_indices=valid_idx)
                                obj_labels.extend(cur_lbls)
                        if len(obj_labels) == 0:
                            continue
                        sel_feats = feat_sel.get_batched_backbone_features()
                        preds, _ = module.mdl.forward_detect(backbone_features=sel_feats)

                    pred_proc = postprocess(
                        prediction=preds,
                        num_classes=cfg.model.head.num_classes,
                        conf_thre=0.01,
                        nms_thre=cfg.model.postprocess.nms_threshold,
                    )
                    gt_p, dt_p = to_prophesee(obj_labels, pred_proc)
                    gts_seq.extend(gt_p)
                    preds_seq.extend(dt_p)
            finally:
                h5f.close()

            if rescale_to_720:
                gts_seq = rescale_boxes(gts_seq, 2.0)
                preds_seq = rescale_boxes(preds_seq, 2.0)

            seq_gts[seq_dir.name] = gts_seq
            seq_preds[seq_dir.name] = preds_seq
            if (s_idx + 1) % 6 == 0:
                print(f"  [{label}] {s_idx+1}/{len(seq_dirs)} sequences ({time.time()-t0:.1f}s)", flush=True)

    del module
    torch.cuda.empty_cache()
    print(f"Finished inference for {label} in {time.time()-t0:.1f}s", flush=True)
    return seq_gts, seq_preds

def summarize(label, seq_gts, seq_preds):
    t0 = time.time()
    all_names = [f"sequence_{i:03d}" for i in range(1, 25)]
    chal_names = [f"sequence_{i:03d}" for i in range(1, 13)]
    norm_names = [f"sequence_{i:03d}" for i in range(13, 25)]

    all_gt = [x for n in all_names for x in seq_gts[n]]
    all_dt_001 = [x for n in all_names for x in seq_preds[n]]
    all_dt_010 = filter_conf(all_dt_001, 0.10)

    chal_gt = [x for n in chal_names for x in seq_gts[n]]
    chal_dt_001 = [x for n in chal_names for x in seq_preds[n]]
    norm_gt = [x for n in norm_names for x in seq_gts[n]]
    norm_dt_001 = [x for n in norm_names for x in seq_preds[n]]

    print(f"\n>>> Metrics for {label} (720x1280 physical scale, 6 classes) <<<", flush=True)
    n001 = sum(len(a) for a in all_dt_001); n010 = sum(len(a) for a in all_dt_010); print(f"  pred counts: conf>=0.01 -> {n001}, conf>=0.10 -> {n010}", flush=True); print("  [conf=0.10 Overall]:", run_coco(all_gt, all_dt_010), flush=True)
    print("  [conf=0.01 Overall]:", run_coco(all_gt, all_dt_001), flush=True)
    print("  [conf=0.01 Challenge (001-012)]:", run_coco(chal_gt, chal_dt_001), flush=True)
    print("  [conf=0.01 Normal    (013-024)]:", run_coco(norm_gt, norm_dt_001), flush=True)
    print(f"  (COCO eval took {time.time()-t0:.1f}s)", flush=True)

def main():
    ds2_ov = [
        "dataset=peod", "+experiment=peod/default",
        "dataset.path=/root/autodl-tmp/event/peod_event_processed",
        "checkpoint=saved_ckpts/baseline_ds2_80k.ckpt",
        "use_test_set=False", "hardware.gpus=0",
        "batch_size.eval=1", "hardware.num_workers.eval=2",
        "dataset.sequence_length=5",
    ]
    v1_ov = [
        "dataset=peod", "+experiment=peod/hr_haar_v1",
        "dataset.path=/root/autodl-tmp/event/peod_event_processed",
        "checkpoint=\"2lb2fpv2/checkpoints/epoch=000-step=30000-val_AP=0.13.ckpt\"",
        "use_test_set=False", "hardware.gpus=0",
        "batch_size.eval=1", "hardware.num_workers.eval=2",
    ]

    ds2_gt, ds2_dt = infer_model("ds2_80k", ds2_ov, "/root/Smamba_x/saved_ckpts/baseline_ds2_80k.ckpt", rescale_to_720=True)
    summarize("ds2_80k", ds2_gt, ds2_dt)

    v1_gt, v1_dt = infer_model("hr_haar_v1_30k", v1_ov, "/root/Smamba_x/2lb2fpv2/checkpoints/epoch=000-step=30000-val_AP=0.13.ckpt", rescale_to_720=False)
    summarize("hr_haar_v1_30k", v1_gt, v1_dt)

if __name__ == "__main__":
    main()