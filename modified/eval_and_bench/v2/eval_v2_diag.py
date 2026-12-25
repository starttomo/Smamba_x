import sys, time
from pathlib import Path
import numpy as np
import torch
torch.multiprocessing.set_sharing_strategy("file_system")
from torch.utils.data import Dataset, DataLoader
from hydra import initialize_config_dir, compose

sys.path.insert(0, "/root/Smamba_x")
from config.modifier import dynamically_modify_train_config
from data.genx_utils.collate import custom_collate_streaming
from data.genx_utils.sequence_for_streaming import SequenceForIter
from data.utils.types import DataType, DatasetType
from models.detection.yolox.utils.boxes import postprocess
from modules.utils.detection import BackboneFeatureSelector
from modules.utils.fetch import fetch_model_module
from utils.evaluation.prophesee.io.box_loading import to_prophesee, BBOX_DTYPE
import compare_ds2_vs_v1 as cmp_mod

class SeqWrapDataset(Dataset):
    def __init__(self, seq_dirs, ev_repr_name, seq_len, ds2):
        self.seqs = []
        self.index_map = []
        for sdir in seq_dirs:
            s = SequenceForIter(
                path=sdir,
                ev_representation_name=ev_repr_name,
                sequence_length=seq_len,
                dataset_type=DatasetType.GEN4,
                downsample_by_factor_2=ds2,
            )
            s_idx = len(self.seqs)
            self.seqs.append((sdir.name, s))
            for local_idx in range(len(s)):
                self.index_map.append((s_idx, local_idx))

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        s_idx, local_idx = self.index_map[idx]
        name, s = self.seqs[s_idx]
        return name, custom_collate_streaming(([s[local_idx]], 0))

def collate_identity(b):
    return b[0]

def preds_to_bbox_arrays(gt_p_list, pred_proc, score_mode="prod", min_obj_cls=0.01):
    out_list = []
    for gt_arr, det in zip(gt_p_list, pred_proc):
        ts = int(np.unique(gt_arr["t"])[0]) if len(gt_arr) > 0 else 0
        if det is None or len(det) == 0:
            out_list.append(np.zeros((0,), dtype=BBOX_DTYPE))
            continue
        arr = det.detach().cpu().numpy()
        scores_prod = arr[:, 4] * arr[:, 5]
        if min_obj_cls > 0.01:
            mask = scores_prod >= min_obj_cls
            arr = arr[mask]
            scores_prod = scores_prod[mask]
        n = len(arr)
        box = np.zeros((n,), dtype=BBOX_DTYPE)
        if n > 0:
            box["t"] = ts
            box["x"] = arr[:, 0]
            box["y"] = arr[:, 1]
            box["w"] = arr[:, 2] - arr[:, 0]
            box["h"] = arr[:, 3] - arr[:, 1]
            box["class_id"] = arr[:, 6]
            box["class_confidence"] = scores_prod if score_mode == "prod" else arr[:, 5]
        out_list.append(box)
    return out_list

def main():
    ckpt_rel = "i4mn9smm/checkpoints/epoch=000-step=40000-val_AP=0.17.ckpt"
    ckpt_path = f"/root/Smamba_x/{ckpt_rel}"
    v2_ov = [
        "dataset=peod", "+experiment=peod/hr_haar_v2",
        "dataset.path=/root/autodl-tmp/event/peod_event_processed",
        f'checkpoint="{ckpt_rel}"',
        "use_test_set=False", "hardware.gpus=0",
        "batch_size.eval=1", "hardware.num_workers.eval=8",
    ]
    with initialize_config_dir(config_dir="/root/Smamba_x/config", version_base="1.2"):
        cfg = compose(config_name="val", overrides=v2_ov)
        dynamically_modify_train_config(cfg)

    module = fetch_model_module(cfg)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    module.load_state_dict(ckpt["state_dict"], strict=True)
    module.cuda().eval()

    total_params = sum(p.numel() for p in module.mdl.parameters())
    print(f"Loaded V2 40k checkpoint (strict=True) | Total params = {total_params/1e6:.3f}M", flush=True)

    if hasattr(module.mdl.backbone, "hr_folding") and module.mdl.backbone.hr_folding is not None:
        alpha = torch.sigmoid(module.mdl.backbone.hr_folding.noise_alpha).detach().cpu().flatten().numpy()
        on_a, off_a = alpha[:10], alpha[10:]
        print(f"Learned noise_alpha sigmoid | ON(0-9): min={on_a.min():.4f}, mean={on_a.mean():.4f}, max={on_a.max():.4f} | vals={np.round(on_a, 4).tolist()}", flush=True)
        print(f"Learned noise_alpha sigmoid | OFF(10-19): min={off_a.min():.4f}, mean={off_a.mean():.4f}, max={off_a.max():.4f} | vals={np.round(off_a, 4).tolist()}", flush=True)

    # Single-frame latency benchmark
    dummy = torch.zeros((1, 20, 768, 1280), device="cuda", dtype=torch.float32)
    with torch.inference_mode(), torch.cuda.amp.autocast(enabled=True):
        for _ in range(50):
            _ = module.mdl(dummy, None)
        torch.cuda.synchronize()
        t_lat = time.time()
        for _ in range(100):
            _ = module.mdl(dummy, None)
        torch.cuda.synchronize()
        ms_per_frame = (time.time() - t_lat) * 1000.0 / 100.0
    print(f"Single-frame GPU inference latency (B=1, 768x1280, AMP): {ms_per_frame:.2f} ms ({1000.0/ms_per_frame:.1f} FPS)", flush=True)

    val_dir = Path("/root/autodl-tmp/event/peod_event_processed/val")
    seq_dirs = sorted([d for d in val_dir.iterdir() if d.is_dir()])
    ds = SeqWrapDataset(seq_dirs, cfg.dataset.ev_repr_name, cfg.dataset.sequence_length, cfg.dataset.downsample_by_factor_2)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=8, prefetch_factor=2, collate_fn=collate_identity)

    seq_gts = {d.name: [] for d in seq_dirs}
    seq_preds_cls01 = {d.name: [] for d in seq_dirs}
    seq_preds_cls001 = {d.name: [] for d in seq_dirs}
    seq_preds_prod001 = {d.name: [] for d in seq_dirs}

    cur_seq = None
    done_seqs = 0
    prev_states = None
    t0 = time.time()

    with torch.inference_mode():
        for seq_name, batch in loader:
            if seq_name != cur_seq:
                if cur_seq is not None:
                    done_seqs += 1
                    if done_seqs % 4 == 0:
                        print(f"  [hr_haar_v2_40k] {done_seqs}/{len(seq_dirs)} sequences ({time.time()-t0:.1f}s)", flush=True)
                cur_seq = seq_name
                prev_states = None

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
            gt_p, dt_p_cls001 = to_prophesee(obj_labels, pred_proc)
            dt_p_cls01 = preds_to_bbox_arrays(gt_p, pred_proc, score_mode="cls", min_obj_cls=0.10)
            dt_p_prod001 = preds_to_bbox_arrays(gt_p, pred_proc, score_mode="prod", min_obj_cls=0.01)

            seq_gts[seq_name].extend(gt_p)
            seq_preds_cls001[seq_name].extend(dt_p_cls001)
            seq_preds_cls01[seq_name].extend(dt_p_cls01)
            seq_preds_prod001[seq_name].extend(dt_p_prod001)

    print(f"  [hr_haar_v2_40k] {len(seq_dirs)}/{len(seq_dirs)} sequences finished in {time.time()-t0:.1f}s", flush=True)

    # 1. Exact train.py val/AP protocol (obj*cls >= 0.10, score=class_conf)
    all_names = [f"sequence_{i:03d}" for i in range(1, 25)]
    chal_names = [f"sequence_{i:03d}" for i in range(1, 13)]
    norm_names = [f"sequence_{i:03d}" for i in range(13, 25)]

    all_gt = [x for n in all_names for x in seq_gts[n]]
    chal_gt = [x for n in chal_names for x in seq_gts[n]]
    norm_gt = [x for n in norm_names for x in seq_gts[n]]

    all_cls01 = [x for n in all_names for x in seq_preds_cls01[n]]
    print(f"\n>>> [Exact train.py protocol: obj*cls>=0.10, score=class_conf] pred_cnt={sum(len(a) for a in all_cls01)} <<<", flush=True)
    print("  [Overall]:", cmp_mod.run_coco(all_gt, all_cls01), flush=True)
    print("  [Challenge 001-012]:", cmp_mod.run_coco(chal_gt, [x for n in chal_names for x in seq_preds_cls01[n]]), flush=True)
    print("  [Normal    013-024]:", cmp_mod.run_coco(norm_gt, [x for n in norm_names for x in seq_preds_cls01[n]]), flush=True)

    # 2. Upstream box_loading + README conf=0.01 (comparable to compare_ds2_vs_v1.py)
    cmp_mod.summarize("hr_haar_v2_40k [upstream box_loading: class_conf]", seq_gts, seq_preds_cls001)

    # 3. Standard YOLOX/COCO score (obj*class_conf, conf=0.01)
    cmp_mod.summarize("hr_haar_v2_40k [std_yolox: obj*class_conf]", seq_gts, seq_preds_prod001)

if __name__ == "__main__":
    main()
