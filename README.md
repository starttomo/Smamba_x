# Smamba_x: High-Resolution Anti-Flicker & Outlier-Robust Sparse Mamba for Event-Based Object Detection

**Smamba_x** builds upon the AAAI 2025 paper [**SMamba: Sparse Mamba for Event-based Object Detection**](https://github.com/Zizzzzzzz/SMamba_AAAI2025) to address high-resolution (native `720×1280`) **PEOD** event-based object detection under severe nighttime LED flicker, headlight glare overload, and small-object sparsity.

---

## Key Technical Contributions (`V3.1 → V3.2-Clean → V3.3`)

1. **`STHaarFolding` (`models/detection/recurrent_backbone/hr_folding.py`)**
   - Lossless stride-2 2D Haar DWT folding on native `720p` (`20`-channel `p2_t10` stacked histogram) inputs without dropping sub-pixel events.
   - `sqrt_damped` LL normalization, cross-bin temporal continuity impulse denoising (`st_isolated`), and a stride-8 high-frequency detail bypass (`hf_s8`) with LayerScale + activity gating fused into Stage 2.

2. **Polarity-Flip `Anti-Flicker Gate` (`V3.3`, `anti_flicker_gate: true`)**
   - Lightweight physical flicker/glare reliability gate computed at `s=2`:
     $$g_{s2} = \operatorname{AvgPool}_{2\times2}\!\left(F_{\text{flip}}^2 \cdot \log(1 + S)\right), \qquad w_{\text{clean}} = \frac{1}{1 + \alpha \cdot (g_{s2} / \tau)^2}$$
     with frozen $\tau = 0.35$ and **1 learnable scalar** $\alpha$ (`flicker_strength` constrained to `[0.25, 2.5]`, initialized at `1.0`).
   - Suppresses nighttime LED/headlight flicker solely in `coherent_edge` and the `hf_s8` bypass while keeping the main `LL` pathway strictly untouched.
   - Validated against short-window spectral and literature proxies (`modified/audits/p0_spectral_rel/task2_spectral_proxies.py`), achieving strong Pareto retention and cross-sequence stability on frozen train-only `dev_holdout`.

3. **Outlier-Robust `Winsorized p95 STCA` (`V3.3`, `stca_winsorize_q: 0.95`)**
   - Computes the STCA token-pruning threshold in FP32 by clamping active tokens (`x > 0`) at the `q=0.95` quantile before averaging (safely falling back to the linear mean when fewer than `20` active tokens are present).
   - Prevents localized bright glare spikes from hijacking the global STCA threshold and starving dark-road regions, while retaining `stca_min_keep_ratio = 0.10`.
   - Offline iso-budget audits (`modified/audits/p0_spectral_rel/task1_rel_stca_2x2.py`) and real `exp2 @ 20k` frontend replay confirm `Winsorized p95` consistently reallocates token budget from bright scenes to glare-heavy Challenge frames.

4. **Reproducible Experiment Infrastructure**
   - **Self-contained paired YAMLs**: `config/experiment/peod/exp{0..3}_*.yaml` enforce strict single-variable progression.
   - **Unified launcher**: `modified/run_exp.sh` passes zero hidden algorithm overrides on the CLI and logs `git rev-parse HEAD`, `git diff --stat`, exact command, and `.hydra/config.yaml` into `$RUN_DIR/run_meta.txt`.
   - **Explicit controls**: `training.sync_batchnorm` (`"auto" | true | false`) in `train.py` and `model.backbone.stca_fix_p2_t10` in `SMamba.py`.
   - **Zero-leakage split**: Frozen 10-sequence train-only `config/splits/peod_dev_holdout.txt` (5 Challenge + 5 Normal, 0 overlap with the 24 official `val/test` sequences) used strictly for offline mechanism analysis.
   - **Fair 24-sequence offline evaluation**: `modified/eval_and_bench/v3_3/eval_24seq_v3_3.py` evaluates fixed-step checkpoints under PEOD 6 classes (`conf >= 0.10`), logs `overall / challenge / normal` (including all 24 `per_seq` breakdowns), performs an isolated single-buffer `BS=1` GPU VRAM/latency benchmark (`baseline_allocated_mib`, `warmup=20`, `measured=100`, `scope="model_forward_only_excl_dataloader"`), and supports optional `--save_preds <path>` COCO `dt` export.

---

## Paired Experiment Matrix (`config/experiment/peod/`)

All four configs share native `720p` (`downsample_by_factor_2=False`, padded to `736×1280`), `sequence_length=5`, `Global B=4`, `lr=0.000141`, `total_steps=120000`, `weight_decay=0.0`, `weighted_sampling=False`, `factor=1.2`, and `stca_log_compress=False`.

| Config | `hr_folding` | `stca_min_keep_ratio` | `anti_flicker_gate` (`tau=0.35`) | `stca_winsorize_q` | Single Variable Added |
|---|---|---:|:---:|:---:|---|
| `exp0_official_720p.yaml` | `False` | `0.00` | `False` | `null` | Pure Official 720p baseline |
| `exp1_v32_clean.yaml` | `STHaarFolding + hf_s8` | `0.10` | `False` | `null` | `STHaarFolding + hf_s8` + `min_keep=0.10` |
| `exp2_v33_polarity.yaml` | `STHaarFolding + hf_s8` | `0.10` | **`True`** | `null` | + Polarity-Flip `Anti-Flicker Gate` |
| `exp3_v33_full.yaml` | `STHaarFolding + hf_s8` | `0.10` | `True` | **`0.95`** | + `Winsorized p95 STCA` |

---

## Controlled `20k` Results on PEOD (24-seq Offline Fair Protocol)

Evaluated on fixed-step `final_step_020000.ckpt` across all 24 official `val/test` sequences (`001–012` Challenge, `013–024` Normal; PEOD 6 classes, `conf >= 0.10`, trained on 97 official `train` sequences).

> **Hardware / `SyncBN` Note**: `Official 720p` and `exp2_v33_polarity` ran on **`1× RTX 4090 (B=2, acc=2, SyncBN=False)`**, while `exp1_v32_clean` ran on **`2× RTX 4090 (B=2/GPU, acc=1, SyncBN=True)`**. Because `SyncBN` doubles the effective BN batch statistics (`4` vs `2`), `exp2` is directly matched to `Official 720p`; `exp3_v33_full` is queued on `1×4090 (SyncBN=False)` for a strictly matched single-variable test against `exp2`.

| Model | Hardware (`SyncBN`) | Params | Overall AP | `AP_50 / AP_75` | `AP_S / AP_M / AP_L` | Normal AP | Challenge AP | `Chal / Norm` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Official 720p` (`exp0`) | `1×4090` (`False`) | `24.05M` | `15.55%` | `30.63 / 13.70` | `2.23 / 12.08 / 21.54` | `19.39%` | `12.57%` | `0.648` |
| `exp1_v32_clean` | `2×4090` (`True`) | `24.15M` | **`17.35%`** | `34.38 / 14.46` | `2.14 / 15.10 / 22.58` | `21.25%` | **`15.53%`** | **`0.731`** |
| **`exp2_v33_polarity`** | `1×4090` (`False`) | `24.15M` | `17.31%` | `32.68 /` **`15.96`** | `1.44 / 14.29 /` **`22.86`** | **`22.33%`** | `14.27%` | `0.639` |
| `exp3_v33_full` | `1×4090` (`False`) | `24.15M` | _Pending GPU run_ | — | — | — | — | — |

**Key Observations at `20k`:**
- Compared to the **hardware-matched `Official 720p` baseline**, `exp2_v33_polarity` (`+1` scalar param, learned `flicker_strength = 0.9470`) improves **Overall AP `+1.76%`**, **Normal AP `+2.94%`**, **Challenge AP `+1.70%`**, and **Overall `AP_75` `+2.26%`** (Normal `AP_75 +4.47%`).
- Relative to `exp1_v32_clean`, `exp2` improves Normal AP (`+1.08%`) and Challenge `car / bus / truck` (`+1.32% / +2.51% / +3.14%`), and reduces `seq_012` glare predictions by `-46.6%` (`10,560 → 5,635`). Offline CPU replay confirms `Anti-Flicker` does not mis-suppress target classes (`w_clean` mean `0.98–1.00` on `person / 3-wheeler / small_gt` vs `0.2505` on `glare_bg`); the remaining gap is concentrated in tail-class variance (`3-wheeler`, 83.5% in `seq_001/002`) and global linear STCA threshold hijacking (`seq_005/012`), directly motivating `exp3_v33_full`.
- All static pre-training checks for `exp3_v33_full` (exact PyTorch consistency `max_diff=0.0`, FP16/FP32 boundary fallbacks, and YAML single-variable diff) have **PASS**ed.

---

## Repository Structure

```text
Smamba_x/
├── config/
│   ├── experiment/peod/       # Paired configs: exp0_official_720p .. exp3_v33_full
│   ├── model/smamba_yolox/    # Model defaults (backward-compatible flags)
│   └── splits/
│       └── peod_dev_holdout.txt  # Frozen 10-seq train-only analysis split
├── data/                      # Event representations & PEOD/GEN1/GEN4/eTraM loaders
├── models/
│   ├── detection/recurrent_backbone/
│   │   ├── hr_folding.py      # EventHaarFolding, STHaarFolding, Anti-Flicker Gate
│   │   └── SMamba.py          # Sparse Mamba backbone, Winsorized p95 STCA, hf_s8 fusion
│   └── kernels/selective_scan/   # CUDA selective scan extension
├── modified/
│   ├── README.md              # Detailed change map & directory taxonomy
│   ├── run_exp.sh             # Unified experiment launcher
│   ├── eval_and_bench/v3_3/
│   │   └── eval_24seq_v3_3.py # 24-seq fair eval, BS=1 VRAM/latency bench, --save_preds
│   ├── audits/
│   │   ├── p0_rigor_audit/    # Train-only dev_stat checks
│   │   ├── p0_rigor_v2/       # P0-1 dup audit, P0-2 dev_holdout, P0-3/4 controls
│   │   └── p0_spectral_rel/   # Reliability STCA 2x2 & spectral proxy comparisons
│   ├── archive_configs/       # Archived legacy PEOD YAMLs (v1 .. v3_3)
│   └── run_haar/              # Archived versioned launchers
├── train.py
└── validation.py
```

---

## Offline Scientific Audits (`modified/audits/`)

- **P0-1 (`p0_rigor_v2/p0_1_dup_audit.py`)**: Verified `0` cross-split duplicates between `train` (97) and `val/test` (24) across H5 size/shape, timestamps, and frame MD5 fingerprints.
- **P0-2 (`p0_rigor_v2/p0_2_build_dev_holdout.py`)**: Built frozen 10-sequence train-only `dev_holdout` (5 Challenge + 5 Normal) for leak-free mechanism analysis.
- **P0-3 / Task 2 (`p0_spectral_rel/task2_spectral_proxies.py`)**: Compared `g_s2` against 9 short-window spectral & literature proxies (`ShortWin_HF`, `PN_Spectral_Coupling`, `PFD_B_proxy`, `SPIF_Hot_proxy`, `S_s2`) at fixed 75% high-intensity glare-proxy (`S>15`) suppression.
- **P0-4 / Task 1 (`p0_spectral_rel/task1_rel_stca_2x2.py`)**: Compared `Winsorized p95 STCA` against `Linear ISO`, `Fixed Top-K`, and `2×2` reliability-guided STCA variants at iso-budget token retention.

---

## Conda Installation

Same base environment as [RVT](https://github.com/uzh-rpg/RVT) and [SMamba](https://github.com/Zizzzzzzz/SMamba_AAAI2025):

```bash
conda create -y -n smamba python=3.9 pip
conda activate smamba
conda config --set channel_priority flexible

CUDA_VERSION=11.8

conda install -y h5py=3.8.0 blosc-hdf5-plugin=1.0.0 \
  hydra-core=1.3.2 einops=0.6.0 torchdata=0.6.0 tqdm numba \
  pytorch=2.0.0 torchvision=0.15.0 pytorch-cuda=$CUDA_VERSION \
  -c pytorch -c nvidia -c conda-forge

python -m pip install pytorch-lightning==1.8.6 wandb==0.14.0 \
  pandas==1.5.3 plotly==5.13.1 opencv-python==4.6.0.66 tabulate==0.9.0 \
  pycocotools==2.0.6 bbox-visualizer==0.1.0 StrEnum==0.4.10
python -m pip install 'git+https://github.com/facebookresearch/detectron2.git'

cd models/kernels/selective_scan && pip install .
```

*(Detectron2 is optional but accelerates COCO evaluation.)*

---

## Quick Start (PEOD)

### 1. Training via Unified Launcher

```bash
# Single RTX 4090 (Global B=4 via B=2, acc=2, SyncBN=False):
bash modified/run_exp.sh exp3_v33_full "[0]" 20000 /path/to/runs/exp3_20k_1gpu ""

# Dual RTX 4090 DDP (Global B=4 via B=2/GPU, acc=1, SyncBN=True):
bash modified/run_exp.sh exp3_v33_full "[0,1]" 20000 /path/to/runs/exp3_20k_2gpu ""
```

Set `DATA=/path/to/peod_event_processed_u8_zstd` if your preprocessed PEOD dataset resides at a different path.

### 2. Fair 24-Sequence Offline Evaluation

```bash
python modified/eval_and_bench/v3_3/eval_24seq_v3_3.py \
  --repo . \
  --exp peod/exp3_v33_full \
  --ckpt /path/to/runs/exp3_20k_1gpu/final_step_020000.ckpt \
  --data /path/to/peod_event_processed_u8_zstd \
  --out /path/to/runs/exp3_20k_1gpu/eval_20k_breakdown.json \
  --save_preds /path/to/runs/exp3_20k_1gpu/preds_20k.json
```

`--save_preds` is optional (default `None`).

---

## Upstream SMamba Data & Pre-trained Checkpoints (1 Mpx / Gen1 / eTraM)

For reproducing the original AAAI 2025 **SMamba** benchmarks on `1 Mpx`, `Gen1`, and `eTraM`, please refer to the upstream repository [Zizzzzzzz/SMamba_AAAI2025](https://github.com/Zizzzzzzz/SMamba_AAAI2025) for preprocessed dataset downloads, checkpoints, and commands (`validation.py` / `train.py` with `+experiment/{etram,gen4,gen1}="base.yaml"`).

## Code Acknowledgments
This project builds on the following open-source repositories:
- [SMamba](https://github.com/Zizzzzzzz/SMamba_AAAI2025) for the Sparse Mamba event detection baseline
- [RVT](https://github.com/uzh-rpg/RVT) for the RVT architecture implementation in PyTorch
- [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) for the detection PAFPN/head
- [VMamba](https://github.com/MzeroMiko/VMamba) for the VSS block
