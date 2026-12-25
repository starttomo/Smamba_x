import os, sys, time, copy, contextlib
from pathlib import Path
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

CLASSES_3 = ("pedestrian", "two-wheeler", "car")
CLASSES_6 = ("car", "bus", "truck", "two-wheeler", "three-wheeler", "person")

def run_coco(gt_list, dt_list, height, width, classes, per_class=False):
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
    if per_class:
        prec = coco_eval.eval["precision"]  # (T, R, K, A, M)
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

def main():
    with initialize_config_dir(config_dir="/root/Smamba_x/config", version_base="1.2"):
        cfg = compose(config_name="val", overrides=[
            "dataset=peod",
            "+experiment=peod/default",
            "dataset.path=/root/autodl-tmp/event/peod_event_processed",
            "checkpoint=saved_ckpts/baseline_ds2_80k.ckpt",
            "use_test_set=False",
            "hardware.gpus=0",
            "batch_size.eval=1",
            "hardware.num_workers.eval=2",
            "dataset.sequence_length=5",
        ])
        dynamically_modify_train_config(cfg)

    module = fetch_model_module(cfg)
    module = module.load_from_checkpoint("/root/Smamba_x/saved_ckpts/baseline_ds2_80k.ckpt", strict=False, full_config=cfg)
    module.cuda().eval()

    val_dir = Path("/root/autodl-tmp/event/peod_event_processed/val")
    seq_dirs = sorted([d for d in val_dir.iterdir() if d.is_dir()])

    seq_gts, seq_preds = {}, {}
    t0 = time.time()
    with torch.inference_mode():
        for seq_dir in seq_dirs:
            seq = SequenceForIter(
                path=seq_dir,
                ev_representation_name=cfg.dataset.ev_repr_name,
                sequence_length=cfg.dataset.sequence_length,
                dataset_type=DatasetType.GEN4,
                downsample_by_factor_2=cfg.dataset.downsample_by_factor_2,
            )
            gts_seq, preds_seq = [], []
            prev_states = None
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
                        ev = ev_seq[tidx].cuda().float()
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
                    conf_thre=cfg.model.postprocess.confidence_threshold,
                    nms_thre=cfg.model.postprocess.nms_threshold,
                )
                gt_p, dt_p = to_prophesee(obj_labels, pred_proc)
                gts_seq.extend(gt_p)
                preds_seq.extend(dt_p)

            seq_gts[seq_dir.name] = gts_seq
            seq_preds[seq_dir.name] = preds_seq

    print(f"Inference on {len(seq_dirs)} val sequences finished in {time.time() - t0:.1f}s")

    all_gt_360 = [x for s in seq_dirs for x in seq_gts[s.name]]
    all_dt_360 = [x for s in seq_dirs for x in seq_preds[s.name]]

    print("\n--- 1. Sanity Check (Old 3-class, 360x640 coords) ---")
    r_old = run_coco(all_gt_360, all_dt_360, 384, 640, CLASSES_3)
    print(r_old)

    print("\n--- 2. True 6-class (360x640 coords, Overall 24 seqs) ---")
    r_360 = run_coco(all_gt_360, all_dt_360, 384, 640, CLASSES_6, per_class=True)
    print(r_360)

    all_gt_720 = rescale_boxes(all_gt_360, 2.0)
    all_dt_720 = rescale_boxes(all_dt_360, 2.0)
    print("\n--- 3. True 6-class (720x1280 rescaled coords, Overall 24 seqs) ---")
    r_720 = run_coco(all_gt_720, all_dt_720, 720, 1280, CLASSES_6, per_class=True)
    print(r_720)

    chal_names = [f"sequence_{i:03d}" for i in range(1, 13)]
    norm_names = [f"sequence_{i:03d}" for i in range(13, 25)]

    chal_gt_720 = rescale_boxes([x for n in chal_names for x in seq_gts[n]], 2.0)
    chal_dt_720 = rescale_boxes([x for n in chal_names for x in seq_preds[n]], 2.0)
    print("\n--- 4. Illumination Challenge Subset (seq 001-012, 720x1280 rescaled, 6-class) ---")
    r_chal = run_coco(chal_gt_720, chal_dt_720, 720, 1280, CLASSES_6, per_class=True)
    print(r_chal)

    norm_gt_720 = rescale_boxes([x for n in norm_names for x in seq_gts[n]], 2.0)
    norm_dt_720 = rescale_boxes([x for n in norm_names for x in seq_preds[n]], 2.0)
    print("\n--- 5. Normal Subset (seq 013-024, 720x1280 rescaled, 6-class) ---")
    r_norm = run_coco(norm_gt_720, norm_dt_720, 720, 1280, CLASSES_6, per_class=True)
    print(r_norm)

if __name__ == "__main__":
    main()