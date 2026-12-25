from typing import Optional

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
      6) Optional stride=8 high-frequency directional detail bypass for HRRestorePAFPN
    """

    def __init__(
        self,
        in_chans: int = 20,
        out_chans: int = 20,
        hidden_chans: int = 64,
        channel_layout: str = "p2_t10",
        return_hf_detail: bool = False,
        hf_out_chans: int = 64,
    ):
        super().__init__()
        assert in_chans % 2 == 0, f"Expected even in_chans, got {in_chans}"
        assert channel_layout in ("p2_t10", "t10_p2"), f"Unsupported layout: {channel_layout}"
        assert hidden_chans % 8 == 0, f"hidden_chans ({hidden_chans}) must be divisible by 8 for GroupNorm"
        assert hf_out_chans % 8 == 0, f"hf_out_chans ({hf_out_chans}) must be divisible by 8 for GroupNorm"

        self.in_chans = in_chans
        self.out_chans = out_chans
        self.channel_layout = channel_layout
        self.return_hf_detail = return_hf_detail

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

        if self.return_hf_detail:
            # Maps denoised [LH, HL, HH] at (H/2, W/2) -> stride=8 (H/8, W/8)
            self.hf_encoder = nn.Sequential(
                nn.Conv2d(3 * in_chans, 32, kernel_size=3, stride=2, padding=1, bias=False),
                nn.GroupNorm(8, 32),
                nn.GELU(),
                nn.Conv2d(32, hf_out_chans, kernel_size=3, stride=2, padding=1, bias=False),
                nn.GroupNorm(8, hf_out_chans),
                nn.GELU(),
            )
        else:
            self.hf_encoder = None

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

    def _encode_hf(
        self,
        lh: torch.Tensor,
        hl: torch.Tensor,
        hh: torch.Tensor,
        single_impulse: torch.Tensor,
        noise_alpha: torch.Tensor,
    ) -> torch.Tensor:
        denoise_gate = (1.0 - torch.sigmoid(noise_alpha) * single_impulse).clamp(min=0.0)
        hf_in = torch.cat(
            [lh * denoise_gate, hl * denoise_gate, hh * denoise_gate],
            dim=1,
        )
        return self.hf_encoder(hf_in)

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
            if torch.is_autocast_enabled():
                amp_dtype = torch.get_autocast_gpu_dtype()
                ll_raw = ll_raw.to(amp_dtype)
                lh = lh.to(amp_dtype)
                hl = hl.to(amp_dtype)
                hh = hh.to(amp_dtype)
                single_impulse = single_impulse.to(amp_dtype)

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
            w = self.time_weights.to(dtype=ll_norm.dtype, device=x.device)
            x_time_folded = torch.sum(F.relu(ll_norm) * w, dim=1, keepdim=True)

        if self.return_hf_detail:
            if self.training:
                hf_s8 = cp.checkpoint(
                    self._encode_hf,
                    lh, hl, hh, single_impulse, self.noise_alpha,
                    use_reentrant=False,
                )
            else:
                hf_s8 = self._encode_hf(lh, hl, hh, single_impulse, self.noise_alpha)
            return feat_folded, x_time_folded, hf_s8

        return feat_folded, x_time_folded


class STHaarFolding(nn.Module):
    """Spatio-temporal Haar lossless folding (stride=2) for full-scale event detection.

    Distinguishes true isolated noise from weak moving edges using cross-bin temporal
    continuity across adjacent time bins, while preserving sub-pixel resolution for
    both the stride=4 backbone stem and the stride=8 high-frequency detail branch.
    """

    def __init__(
        self,
        in_chans: int = 20,
        out_chans: int = 20,
        hidden_chans: int = 64,
        channel_layout: str = "p2_t10",
        return_hf_detail: bool = True,
        hf_out_chans: int = 128,
        ll_norm_mode: str = "mean_active",
        anti_flicker_gate: bool = False,
        anti_flicker_tau: float = 0.35,
    ):
        super().__init__()
        assert in_chans % 2 == 0, f"Expected even in_chans, got {in_chans}"
        assert channel_layout in ("p2_t10", "t10_p2"), f"Unsupported layout: {channel_layout}"
        assert hidden_chans % 8 == 0
        assert hf_out_chans % 8 == 0
        assert ll_norm_mode in ("mean_active", "sqrt_damped"), f"Unsupported ll_norm_mode: {ll_norm_mode}"

        self.in_chans = in_chans
        self.out_chans = out_chans
        self.channel_layout = channel_layout
        self.return_hf_detail = return_hf_detail
        self.ll_norm_mode = ll_norm_mode
        self.anti_flicker_gate = bool(anti_flicker_gate)
        self.anti_flicker_tau = float(anti_flicker_tau)
        assert self.anti_flicker_tau > 0.0, f"anti_flicker_tau must be > 0, got {self.anti_flicker_tau}"

        # Only suppress spatio-temporally isolated impulse noise; gently boost coherent HF edges
        self.noise_alpha = nn.Parameter(torch.zeros(1, in_chans, 1, 1))
        self.edge_beta = nn.Parameter(torch.full((1, in_chans, 1, 1), -2.0))
        if self.anti_flicker_gate:
            # strength = 0.25 + 2.25 * sigmoid(flicker_logit) in [0.25, 2.5]; init logit=-ln(2) => strength=1.0
            self.flicker_logit = nn.Parameter(torch.tensor(-0.69314718, dtype=torch.float32))
        else:
            self.flicker_logit = None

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

        if self.return_hf_detail:
            self.hf_encoder = nn.Sequential(
                nn.Conv2d(3 * in_chans, 32, kernel_size=3, stride=2, padding=1, bias=False),
                nn.GroupNorm(8, 32),
                nn.GELU(),
                nn.Conv2d(32, hf_out_chans, kernel_size=3, stride=2, padding=1, bias=False),
                nn.GroupNorm(8, hf_out_chans),
                nn.GELU(),
            )
        else:
            self.hf_encoder = None

        n_bins = in_chans // 2
        bins = torch.arange(1, n_bins + 1, dtype=torch.float32)
        if channel_layout == "p2_t10":
            w = torch.cat([bins, bins], dim=0)
        else:
            w = torch.stack([bins, bins], dim=1).reshape(-1)
        self.register_buffer("time_weights", w.view(1, in_chans, 1, 1), persistent=False)

    @torch.no_grad()
    def _compute_flicker_s2(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        n_bins = C // 2
        xf = x.float()
        if self.channel_layout == "p2_t10":
            a_t = xf[:, :n_bins, :, :]
            b_t = xf[:, n_bins:, :, :]
        else:
            a_t = xf[:, 0::2, :, :]
            b_t = xf[:, 1::2, :, :]
        diff_t = a_t - b_t
        flips = torch.zeros((B, 1, H, W), dtype=torch.float32, device=x.device)
        prev_sign = torch.zeros((B, 1, H, W), dtype=torch.int8, device=x.device)
        for t in range(n_bins):
            cur_sign = torch.sign(diff_t[:, t : t + 1, :, :]).to(torch.int8)
            flips += ((cur_sign != 0) & (prev_sign != 0) & (cur_sign != prev_sign)).to(torch.float32)
            nz = cur_sign != 0
            prev_sign = torch.where(nz, cur_sign, prev_sign)
        f_flip = flips / float(max(n_bins - 1, 1))
        px_sum = xf.sum(dim=1, keepdim=True)
        g_raw = (f_flip * f_flip) * torch.log1p(F.relu(px_sum))
        return F.avg_pool2d(g_raw, kernel_size=2, stride=2)

    def _compute_w_clean(self, g_s2: torch.Tensor, flicker_logit: torch.Tensor) -> torch.Tensor:
        strength = 0.25 + 2.25 * torch.sigmoid(flicker_logit.float())
        ratio = g_s2.float() / self.anti_flicker_tau
        return 1.0 / (1.0 + strength * (ratio * ratio))

    def _gate_and_fuse(
        self,
        ll_raw: torch.Tensor,
        lh: torch.Tensor,
        hl: torch.Tensor,
        hh: torch.Tensor,
        st_isolated: torch.Tensor,
        coherent_edge: torch.Tensor,
        noise_alpha: torch.Tensor,
        edge_beta: torch.Tensor,
        g_s2: Optional[torch.Tensor] = None,
        flicker_logit: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        denoise_gate = (1.0 - torch.sigmoid(noise_alpha) * st_isolated).clamp(min=0.0)
        if g_s2 is not None and flicker_logit is not None:
            w_clean = self._compute_w_clean(g_s2, flicker_logit).to(dtype=lh.dtype)
            coherent_edge_eff = coherent_edge * w_clean
        else:
            coherent_edge_eff = coherent_edge
        hf_scale = denoise_gate * (1.0 + torch.sigmoid(edge_beta) * coherent_edge_eff)
        # Main LL branch is strictly untouched by anti_flicker_gate
        ll_norm = ll_raw * denoise_gate
        subbands = torch.cat(
            [ll_norm, lh * hf_scale, hl * hf_scale, hh * hf_scale],
            dim=1,
        )
        return ll_norm + self.fuse(subbands)

    def _encode_hf(
        self,
        lh: torch.Tensor,
        hl: torch.Tensor,
        hh: torch.Tensor,
        st_isolated: torch.Tensor,
        coherent_edge: torch.Tensor,
        noise_alpha: torch.Tensor,
        edge_beta: torch.Tensor,
        g_s2: Optional[torch.Tensor] = None,
        flicker_logit: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        denoise_gate = (1.0 - torch.sigmoid(noise_alpha) * st_isolated).clamp(min=0.0)
        if g_s2 is not None and flicker_logit is not None:
            w_clean = self._compute_w_clean(g_s2, flicker_logit).to(dtype=lh.dtype)
            coherent_edge_eff = coherent_edge * w_clean
            hf_scale = denoise_gate * (1.0 + torch.sigmoid(edge_beta) * coherent_edge_eff) * w_clean
        else:
            hf_scale = denoise_gate * (1.0 + torch.sigmoid(edge_beta) * coherent_edge)
        hf_in = torch.cat([lh * hf_scale, hl * hf_scale, hh * hf_scale], dim=1)
        return self.hf_encoder(hf_in)

    def forward(self, x: torch.Tensor):
        assert x.shape[1] == self.in_chans, f"Expected {self.in_chans} channels, got {x.shape[1]}"
        assert x.shape[2] % 2 == 0 and x.shape[3] % 2 == 0, f"Input H,W must be even, got {x.shape[-2:]}"

        B, C, H, W = x.shape
        H2, W2 = H // 2, W // 2
        n_bins = C // 2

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
            impulse_ratio = (hh.abs() / (ll.abs() + 1e-3)).clamp(0.0, 1.0)
            if self.ll_norm_mode == "sqrt_damped":
                ll_raw = 0.5 * s / n_cell.clamp(min=1.0).sqrt()
            else:
                ll_raw = s / n_cell.clamp(min=1.0)

            # Cross-bin temporal continuity (allow 3x3 spatial tolerance between adjacent bins)
            s_act = (s > 0).to(x.dtype)
            if self.channel_layout == "p2_t10":
                s_bin = s_act.view(B, 2, n_bins, H2, W2)
            else:
                s_bin = s_act.view(B, n_bins, 2, H2, W2).transpose(1, 2).contiguous()
            s_dil = F.max_pool2d(s_bin.view(B * 2, n_bins, H2, W2), kernel_size=3, stride=1, padding=1)
            s_dil = s_dil.view(B, 2, n_bins, H2, W2)

            adj = torch.zeros_like(s_dil)
            if n_bins > 1:
                adj[:, :, 1:, :, :] += s_dil[:, :, :-1, :, :]
                adj[:, :, :-1, :, :] += s_dil[:, :, 1:, :, :]
            adj_cont_bin = (adj > 0).to(x.dtype)
            if self.channel_layout == "p2_t10":
                adj_cont = adj_cont_bin.view(B, C, H2, W2)
            else:
                adj_cont = adj_cont_bin.transpose(1, 2).contiguous().view(B, C, H2, W2)

            st_isolated = single_px * impulse_ratio * (1.0 - adj_cont)
            coherent_edge = (1.0 - st_isolated) * adj_cont

            if torch.is_autocast_enabled():
                amp_dtype = torch.get_autocast_gpu_dtype()
                ll_raw = ll_raw.to(amp_dtype)
                lh = lh.to(amp_dtype)
                hl = hl.to(amp_dtype)
                hh = hh.to(amp_dtype)
                st_isolated = st_isolated.to(amp_dtype)
                coherent_edge = coherent_edge.to(amp_dtype)

        g_s2 = self._compute_flicker_s2(x) if self.anti_flicker_gate else None

        if self.training:
            if self.anti_flicker_gate:
                feat_folded = cp.checkpoint(
                    self._gate_and_fuse,
                    ll_raw, lh, hl, hh, st_isolated, coherent_edge,
                    self.noise_alpha, self.edge_beta, g_s2, self.flicker_logit,
                    use_reentrant=False,
                )
            else:
                feat_folded = cp.checkpoint(
                    self._gate_and_fuse,
                    ll_raw, lh, hl, hh, st_isolated, coherent_edge,
                    self.noise_alpha, self.edge_beta,
                    use_reentrant=False,
                )
        else:
            if self.anti_flicker_gate:
                feat_folded = self._gate_and_fuse(
                    ll_raw, lh, hl, hh, st_isolated, coherent_edge,
                    self.noise_alpha, self.edge_beta, g_s2, self.flicker_logit,
                )
            else:
                feat_folded = self._gate_and_fuse(
                    ll_raw, lh, hl, hh, st_isolated, coherent_edge,
                    self.noise_alpha, self.edge_beta,
                )

        with torch.no_grad():
            denoise_gate = (1.0 - torch.sigmoid(self.noise_alpha) * st_isolated).clamp(min=0.0)
            ll_density = (0.25 * s).to(dtype=denoise_gate.dtype) * denoise_gate
            w = self.time_weights.to(dtype=ll_density.dtype, device=x.device)
            x_time_folded = torch.sum(F.relu(ll_density) * w, dim=1, keepdim=True)

        if self.return_hf_detail:
            if self.training:
                if self.anti_flicker_gate:
                    hf_s8 = cp.checkpoint(
                        self._encode_hf,
                        lh, hl, hh, st_isolated, coherent_edge,
                        self.noise_alpha, self.edge_beta, g_s2, self.flicker_logit,
                        use_reentrant=False,
                    )
                else:
                    hf_s8 = cp.checkpoint(
                        self._encode_hf,
                        lh, hl, hh, st_isolated, coherent_edge,
                        self.noise_alpha, self.edge_beta,
                        use_reentrant=False,
                    )
            else:
                if self.anti_flicker_gate:
                    hf_s8 = self._encode_hf(
                        lh, hl, hh, st_isolated, coherent_edge,
                        self.noise_alpha, self.edge_beta, g_s2, self.flicker_logit,
                    )
                else:
                    hf_s8 = self._encode_hf(
                        lh, hl, hh, st_isolated, coherent_edge,
                        self.noise_alpha, self.edge_beta,
                    )
            return feat_folded, x_time_folded, hf_s8

        return feat_folded, x_time_folded
