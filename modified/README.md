# `modified/` — Custom Experiments, Scripts & Audit Artifacts

This directory centralizes all custom launchers, evaluation/benchmark scripts, rigor audits, archived configs, and logs added on top of [`SMamba_AAAI2025`](https://github.com/Zizzzzzzz/SMamba_AAAI2025).

## 1. Core Files Modified vs. Official `SMamba_AAAI2025`

| Category | File | Summary of Change |
|---|---|---|
| Backbone | `models/detection/recurrent_backbone/hr_folding.py` | `EventHaarFolding` & `STHaarFolding` (`p2_t10`, `sqrt_damped`, `hf_s8`, V3.3 `anti_flicker_gate`) |
| Backbone | `models/detection/recurrent_backbone/SMamba.py` | `hr_folding`, `hf_s8` fusion, `Pooled-SCMM`, `stca_log_compress`, `stca_min_keep_ratio`, `stca_winsorize_q`, `stca_fix_p2_t10` |
| Config | `config/model/smamba_yolox/default.yaml` | Safe backward-compatible defaults (`stca_winsorize_q: null`, `stca_fix_p2_t10: False`, `anti_flicker_gate: False`, `anti_flicker_tau: 0.35`) |
| Config | `config/general.yaml` | Adds `training.sync_batchnorm: "auto"` |
| Config | `config/experiment/peod/exp{0..3}_*.yaml` | 4 strictly self-contained paired PEOD configs |
| Config | `config/splits/peod_dev_holdout.txt` | Frozen 10-sequence train-only `dev_holdout` (0 overlap with 24 official `test` & prior 10 `dev_stat`) |
| Config | `config/modifier.py` | Sets `num_classes=6` for `peod` and computes folded `partition_size` |
| Data | `data/utils/spatial.py`, `data/genx_utils/{dataset_rnd,dataset_streaming}.py` | Maps `peod` → `DatasetType.GEN4` (`720×1280`) |
| Eval | `utils/evaluation/prophesee/evaluation.py` | PEOD 6-class list and skips GEN4 `filter_boxes` (`camera != "peod"`) |
| Train | `train.py` | DDP / `accumulate_grad_batches`, explicit `training.sync_batchnorm`, and `wandb.artifact_local_file` local resume |

## 2. Unified Launcher

```bash
bash modified/run_exp.sh <EXP_NAME> <GPUS> <MAX_STEPS> <RUN_DIR> [RESUME_CKPT]
# Example (2×4090 DDP, Global B=4):
bash modified/run_exp.sh exp3_v33_full "[0,1]" 20000 /root/autodl-tmp/runs/exp3_20k ""
```

Zero algorithm hyperparameters are overridden on the CLI. Every launch writes `$RUN_DIR/run_meta.txt` (`git rev-parse HEAD`, `git diff --stat`, exact command) and persists `.hydra/config.yaml` under `$RUN_DIR/hydra_logs/`.

## 3. Paired Experiment Matrix (`config/experiment/peod/`)

- `exp0_official_720p.yaml`: Pure Official 720p baseline (`hr_folding.enable=False, stca_min_keep_ratio=0.0, stca_fix_p2_t10=False`).
- `exp1_v32_clean.yaml`: `STHaarFolding + hf_s8 + stca_min_keep_ratio=0.10`.
- `exp2_v33_polarity.yaml`: `exp1` + **ONLY** `anti_flicker_gate=True (tau=0.35)`.
- `exp3_v33_full.yaml`: `exp2` + **ONLY** `stca_winsorize_q=0.95`.

## 4. Offline Evaluation (`eval_and_bench/v3_3/eval_24seq_v3_3.py`)

- Reports fixed-step `overall / challenge / normal` metrics, 6-class AP, and all 24 `per_seq` breakdowns (`challenge.per_seq` + `normal.per_seq`).
- Includes an isolated single-buffer `BS=1` GPU forward latency & peak VRAM benchmark (`baseline_allocated_mib`, `warmup=20`, `measured=100`, `scope="model_forward_only_excl_dataloader"`, releasing `BS=6` eval tensors beforehand).
- Supports optional `--save_preds <path>` (default `None`) to export raw COCO `dt` predictions JSON.

## 5. Directory Taxonomy

```text
modified/
├── README.md
├── run_exp.sh                 # Single unified launcher (no CLI hyperparam drift)
├── archive_configs/           # Archived legacy PEOD YAMLs (hr_haar_v1..v3_3)
├── run_haar/                  # Legacy versioned training launchers
├── eval_and_bench/            # Versioned evaluation & profiling scripts
│   └── v3_3/eval_24seq_v3_3.py
├── audits/
│   ├── p0_rigor_audit/        # Step 1 audit (dev_stat_list.txt + JSON)
│   ├── p0_rigor_v2/           # Regression check + P0-1..P0-4 scientific controls
│   └── p0_spectral_rel/       # Reliability-guided STCA 2x2 & spectral proxy controls
└── archive_logs/              # Archived training logs & Hydra snapshots (gitignored)
```
