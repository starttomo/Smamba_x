import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp


class EventHaarFolding(nn.Module):
    """Event-aware asymmetric Haar wavelet lossless folding (stride=2).

    Folds native 720p (20, H, W) event histograms into (20, H/2, W/2) without
    discarding sub-pixel events, applying:
      1) Orthogonal 2D Haar DWT (LL, LH, HL, HH)
      2) Non-linear isolated single-pixel impulse suppression using |HH| / |LL|
      3) Sparsity-invariant non-zero normalization (zero empty-pixel dilution)
      4) Learnable sub-band residual fusion (activation-checkpointed during training)
      5) Layout-accurate temporal density map for STCA
    """

    def __init__(
        self,
        in_chans: int = 20,
        out_chans: int = 20,
        hidden_chans: int = 64,
        channel_layout: str = "p2_t10",
    ):
        super().__init__()
        assert in_chans % 2 == 0, f"Expected even in_chans, got {in_chans}"
        assert channel_layout in ("p2_t10", "t10_p2"), f"Unsupported layout: {channel_layout}"
        assert hidden_chans % 8 == 0, f"hidden_chans ({hidden_chans}) must be divisible by 8 for GroupNorm"

        self.in_chans = in_chans
        self.out_chans = out_chans
        self.channel_layout = channel_layout

        # Per-channel learnable noise suppression strength; sigmoid(0) = 0.5
        self.noise_alpha = nn.Parameter(torch.zeros(1, in_chans, 1, 1))

        # Residual sub-band fusion network
        self.fuse = nn.Sequential(
            nn.Conv2d(4 * in_chans, hidden_chans, kernel_size=1, bias=False),
            nn.GroupNorm(8, hidden_chans),
            nn.GELU(),
            nn.Conv2d(hidden_chans, hidden_chans, kernel_size=3, padding=1, groups=hidden_chans, bias=False),
            nn.GroupNorm(8, hidden_chans),
            nn.GELU(),
            nn.Conv2d(hidden_chans, out_chans, kernel_size=1, bias=True),
        )
        nn.init.normal_(self.fuse[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.fuse[-1].bias)

        # Temporal recency weights matching exact channel layout
        n_bins = in_chans // 2
        bins = torch.arange(1, n_bins + 1, dtype=torch.float32)
        if channel_layout == "p2_t10":
            w = torch.cat([bins, bins], dim=0)
        else:
            w = torch.stack([bins, bins], dim=1).reshape(-1)
        self.register_buffer("time_weights", w.view(1, in_chans, 1, 1), persistent=False)

    def _gate_and_fuse(
        self,
        ll_raw: torch.Tensor,
        lh: torch.Tensor,
        hl: torch.Tensor,
        hh: torch.Tensor,
        single_impulse: torch.Tensor,
        noise_alpha: torch.Tensor,
    ) -> torch.Tensor:
        denoise_gate = (1.0 - torch.sigmoid(noise_alpha) * single_impulse).clamp(min=0.0)
        ll_norm = ll_raw * denoise_gate
        subbands = torch.cat(
            [ll_norm, lh * denoise_gate, hl * denoise_gate, hh * denoise_gate],
            dim=1,
        )
        return ll_norm + self.fuse(subbands)

    def forward(self, x: torch.Tensor):
        assert x.shape[1] == self.in_chans, f"Expected {self.in_chans} channels, got {x.shape[1]}"
        assert x.shape[2] % 2 == 0 and x.shape[3] % 2 == 0, f"Input H,W must be even, got {x.shape[-2:]}"

        # 1 & 2. Parameter-free Haar DWT + sparsity/impulse stats outside autograd
        with torch.no_grad():
            x00 = x[:, :, 0::2, 0::2]
            x01 = x[:, :, 0::2, 1::2]
            x10 = x[:, :, 1::2, 0::2]
            x11 = x[:, :, 1::2, 1::2]

            s = x00 + x01 + x10 + x11
            ll = 0.5 * s
            lh = 0.5 * (x00 + x01 - x10 - x11)
            hl = 0.5 * (x00 - x01 + x10 - x11)
            hh = 0.5 * (x00 - x01 - x10 + x11)

            n_cell = (
                (x00 > 0).to(x.dtype)
                + (x01 > 0).to(x.dtype)
                + (x10 > 0).to(x.dtype)
                + (x11 > 0).to(x.dtype)
            )
            x_any = (x > 0).any(dim=1, keepdim=True).to(x.dtype)
            n_any = (
                x_any[:, :, 0::2, 0::2]
                + x_any[:, :, 0::2, 1::2]
                + x_any[:, :, 1::2, 0::2]
                + x_any[:, :, 1::2, 1::2]
            )
            single_px = (n_any <= 1.0).to(x.dtype)
            impulse_ratio = (hh.abs() / (ll.abs() + 1e-4)).clamp(0.0, 1.0)
            single_impulse = single_px * impulse_ratio
            ll_raw = s / n_cell.clamp(min=1.0)

        # 3. Learnable denoising & sub-band residual fusion (checkpointed across T steps)
        if self.training:
            feat_folded = cp.checkpoint(
                self._gate_and_fuse,
                ll_raw, lh, hl, hh, single_impulse, self.noise_alpha,
                use_reentrant=False,
            )
        else:
            feat_folded = self._gate_and_fuse(
                ll_raw, lh, hl, hh, single_impulse, self.noise_alpha
            )

        # 4. Denoised STCA temporal density map
        with torch.no_grad():
            denoise_gate = (1.0 - torch.sigmoid(self.noise_alpha) * single_impulse).clamp(min=0.0)
            ll_norm = ll_raw * denoise_gate
            w = self.time_weights.to(dtype=x.dtype, device=x.device)
            x_time_folded = torch.sum(F.relu(ll_norm) * w, dim=1, keepdim=True)

        return feat_folded, x_time_folded
