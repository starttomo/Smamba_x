import sys, time
from pathlib import Path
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
from utils.evaluation.prophesee.io.box_loading import to_prophesee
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

def main():
    v1_ov = [
        "dataset=peod", "+experiment=peod/hr_haar_v1",
        "dataset.path=/root/autodl-tmp/event/peod_event_processed",
        "checkpoint=\"2lb2fpv2/checkpoints/epoch=000-step=30000-val_AP=0.13.ckpt\"",
        "use_test_set=False", "hardware.gpus=0",
        "batch_size.eval=1", "hardware.num_workers.eval=8",
    ]
    with initialize_config_dir(config_dir="/root/Smamba_x/config", version_base="1.2"):
        cfg = compose(config_name="val", overrides=v1_ov)
        dynamically_modify_train_config(cfg)

    module = fetch_model_module(cfg)
    ckpt_path = "/root/Smamba_x/2lb2fpv2/checkpoints/epoch=000-step=30000-val_AP=0.13.ckpt"
    module = module.load_from_checkpoint(ckpt_path, strict=False, full_config=cfg)
    module.cuda().eval()

    val_dir = Path("/root/autodl-tmp/event/peod_event_processed/val")
    seq_dirs = sorted([d for d in val_dir.iterdir() if d.is_dir()])
    ds = SeqWrapDataset(seq_dirs, cfg.dataset.ev_repr_name, cfg.dataset.sequence_length, cfg.dataset.downsample_by_factor_2)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=8, prefetch_factor=2, collate_fn=collate_identity)

    seq_gts = {d.name: [] for d in seq_dirs}
    seq_preds = {d.name: [] for d in seq_dirs}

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
                        print(f"  [hr_haar_v1_30k fast] {done_seqs}/{len(seq_dirs)} sequences ({time.time()-t0:.1f}s)", flush=True)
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
            gt_p, dt_p = to_prophesee(obj_labels, pred_proc)
            seq_gts[seq_name].extend(gt_p)
            seq_preds[seq_name].extend(dt_p)

    print(f"  [hr_haar_v1_30k fast] {len(seq_dirs)}/{len(seq_dirs)} sequences finished in {time.time()-t0:.1f}s", flush=True)
    cmp_mod.summarize("hr_haar_v1_30k", seq_gts, seq_preds)

if __name__ == "__main__":
    main()