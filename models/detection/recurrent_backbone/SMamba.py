from typing import Dict, Optional, Tuple
import torch as th
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
try:
    from torch import compile as th_compile
except ImportError:
    th_compile = None
from data.utils.types import FeatureMap, BackboneFeatures, LstmState, LstmStates
from models.layers.rnn import DWSConvLSTM2d
from models.layers.maxvit.maxvit import (
    PartitionAttentionCl,
    nhwC_2_nChw,
    get_downsample_layer_Cf2Cl,
    PartitionType)
from .base import BaseDetector
from .hr_folding import EventHaarFolding, STHaarFolding
import copy
from typing import Optional, Callable, Any
from collections import OrderedDict
import torch
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from einops import rearrange, repeat
from timm.models.layers import DropPath, trunc_normal_
from models.detection.recurrent_backbone.utils import *

DropPath.__repr__ = lambda self: f"timm.DropPath({self.drop_prob})"

class RNNDetector(BaseDetector):
    def __init__(self, mdl_config: DictConfig):
        super().__init__()
        ######## VSS config ########
        ssm_act_layer="silu"
        mlp_act_layer="gelu"
        # ===========================
        drop_path_rate=0.2
        patch_norm=True
        norm_layer="LN2D"
        downsample_version= "v3"
        patchembed_version = "v2"
        use_checkpoint=False  
        # =========================
        posembed=False
        self.channel_first = (norm_layer.lower() in ["bn", "ln2d"])

        ###### Config ######
        # k in Sparse SS2D
        self.gaussian_kernel = mdl_config.gaussian_kernel
        _g_blur = get_gaussian_kernel(kernel_size=self.gaussian_kernel)
        self.register_buffer("gaussian_weight", _g_blur.weight.data.clone(), persistent=False)
        # beta in STCA
        self.factor = mdl_config.factor
        self.hw = mdl_config.resolution_hw
        ###### Compile if requested ######
        compile_cfg = mdl_config.get('compile', None)
        if compile_cfg is not None:
            compile_mdl = compile_cfg.enable
            if compile_mdl and th_compile is not None:
                compile_args = OmegaConf.to_container(compile_cfg.args, resolve=True, throw_on_missing=True)
                self.forward = th_compile(self.forward, **compile_args)
            elif compile_mdl:
                print('Could not compile backbone because torch.compile is not available')
        ##################################

        patch_size=4
        in_chans=20
        depths=[2, 2, 2, 2]
        num_stages = len(depths)
        assert num_stages == 4
        dims=[64, 128, 256, 512]
        if isinstance(dims, int):
            dims = [int(dims * 2 ** i_layer) for i_layer in range(self.num_layers)]
        self.num_layers = len(depths)
        self.num_features = dims[-1]
        self.dims = dims
        self.stage_dims = dims
        self.stca_log_compress = bool(mdl_config.get('stca_log_compress', False))
        self.stca_min_keep_ratio = float(mdl_config.get('stca_min_keep_ratio', 0.0))
        _wq = mdl_config.get('stca_winsorize_q', None)
        self.stca_winsorize_q = float(_wq) if _wq is not None else None
        self.stca_fix_p2_t10 = bool(mdl_config.get('stca_fix_p2_t10', False))
        scmm_pool_hw = mdl_config.get('scmm_pool_hw', None)

        hr_folding_cfg = mdl_config.get('hr_folding', None)
        self.use_hr_folding = bool(hr_folding_cfg is not None and hr_folding_cfg.get('enable', False))
        self.stem_stride_4 = bool(self.use_hr_folding and hr_folding_cfg.get('stem_stride_4', False))
        if self.use_hr_folding:
            hr_mode = str(hr_folding_cfg.get('mode', 'haar'))
            fold_cls = STHaarFolding if hr_mode == 'st_haar' else EventHaarFolding
            default_hf_ch = 128 if self.stem_stride_4 else 64
            hf_out_chans = int(hr_folding_cfg.get('hf_out_chans', default_hf_ch))
            fold_kwargs = dict(
                in_chans=in_chans,
                out_chans=in_chans,
                hidden_chans=int(hr_folding_cfg.get('hidden_chans', 64)),
                channel_layout=str(hr_folding_cfg.get('channel_layout', 'p2_t10')),
                return_hf_detail=bool(hr_folding_cfg.get('return_hf_detail', False)),
                hf_out_chans=hf_out_chans,
            )
            if hr_mode == 'st_haar':
                fold_kwargs['ll_norm_mode'] = str(hr_folding_cfg.get('ll_norm_mode', 'mean_active'))
                fold_kwargs['anti_flicker_gate'] = bool(hr_folding_cfg.get('anti_flicker_gate', False))
                fold_kwargs['anti_flicker_tau'] = float(hr_folding_cfg.get('anti_flicker_tau', 0.35))
            self.hr_folding = fold_cls(**fold_kwargs)
            self.strides = [4, 8, 16, 32] if self.stem_stride_4 else [8, 16, 32, 64]
        else:
            self.hr_folding = None
            self.strides = [4,8,16,32]

        # AvgPool in STCA: match post-folding stride (2 if stem_stride_4 else 4)
        self.time_embed = self._make_time_embed(2 if self.stem_stride_4 else patch_size)

        ######## VSS config ########
        self.dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth decay rule
        _NORMLAYERS = dict(
            ln=nn.LayerNorm,
            ln2d=LayerNorm2d,
            bn=nn.BatchNorm2d,
        )
        norm_layer: nn.Module = _NORMLAYERS.get(norm_layer.lower(), None)
        self.pos_embed = self._pos_embed(dims[0], patch_size, self.hw[0], self.hw[1]) if posembed else None
        if self.stem_stride_4:
            self.patch_embed = self._make_patch_embed_s2(in_chans, dims[0], patch_norm, norm_layer, channel_first=self.channel_first)
            if self.hr_folding.return_hf_detail:
                s2_ch = dims[1]
                hf_s8_init_scale = float(hr_folding_cfg.get('hf_s8_init_scale', 0.1))
                hf_s8_gate_bias = float(hr_folding_cfg.get('hf_s8_gate_bias', -2.0))
                self.hf_s8_activity_mask = bool(hr_folding_cfg.get('hf_s8_activity_mask', False))
                self.hf_proj = nn.Conv2d(hf_out_chans, s2_ch, kernel_size=1, bias=False) if hf_out_chans != s2_ch else nn.Identity()
                self.hf_norm = LayerNorm2d(s2_ch)
                self.hf_s8_scale = nn.Parameter(torch.full((1, s2_ch, 1, 1), hf_s8_init_scale))
                self.hf_s8_gate = nn.Sequential(
                    nn.Conv2d(s2_ch * 2, s2_ch, kernel_size=1, bias=False),
                    nn.GroupNorm(8, s2_ch),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(s2_ch, s2_ch, kernel_size=1),
                )
                nn.init.normal_(self.hf_s8_gate[-1].weight, mean=0.0, std=0.01)
                nn.init.constant_(self.hf_s8_gate[-1].bias, hf_s8_gate_bias)
            else:
                self.hf_s8_activity_mask = False
                self.hf_proj = None
                self.hf_norm = None
                self.hf_s8_scale = None
                self.hf_s8_gate = None
        else:
            _make_patch_embed = dict(
                v1=self._make_patch_embed,
                v2=self._make_patch_embed_v2,
            ).get(patchembed_version, None)
            self.patch_embed = _make_patch_embed(in_chans, dims[0], patch_size, patch_norm, norm_layer, channel_first=self.channel_first)
            self.hf_s8_activity_mask = False
            self.hf_proj = None
            self.hf_norm = None
            self.hf_s8_scale = None
            self.hf_s8_gate = None

        checkpoint_stages = set(mdl_config.get('checkpoint_stages', []))
        self.stages = nn.ModuleList()
        for stage_idx in range(self.num_layers):
            stage = RNNDetectorStage(i_layer=stage_idx,
                                     hw = self.hw,
                                     norm_layer=norm_layer,
                                     channel_first=self.channel_first,
                                     depths=depths,
                                     use_checkpoint=bool(use_checkpoint or (stage_idx in checkpoint_stages)),
                                     dims = self.dims,
                                     dpr= self.dpr,
                                     stage_cfg=mdl_config.stage,
                                     scmm_pool_hw=scmm_pool_hw)
            self.stages.append(stage)

        self.num_stages = num_stages
        self.apply(self._init_weights)

        self.index_down = nn.AvgPool2d(kernel_size=2, stride=2)
        self.maxpl = nn.MaxPool2d(kernel_size=4, stride=4)
        self.unspamle= nn.UpsamplingNearest2d(scale_factor=4)
    
    def get_stage_dims(self, stages: Tuple[int, ...]) -> Tuple[int, ...]:
        stage_indices = [x - 1 for x in stages]
        assert min(stage_indices) >= 0, stage_indices
        assert max(stage_indices) < len(self.stages), stage_indices
        return tuple(self.stage_dims[stage_idx] for stage_idx in stage_indices)

    def get_strides(self, stages: Tuple[int, ...]) -> Tuple[int, ...]:
        stage_indices = [x - 1 for x in stages]
        assert min(stage_indices) >= 0, stage_indices
        assert max(stage_indices) < len(self.stages), stage_indices
        return tuple(self.strides[stage_idx] for stage_idx in stage_indices)
    
    @staticmethod
    def _make_time_embed(patch_size=4):
        return nn.AvgPool2d(kernel_size=patch_size, stride=patch_size)
    
    @staticmethod
    def _pos_embed(embed_dims, patch_size, h, w):
        patch_height, patch_width = (h // patch_size, w // patch_size)
        pos_embed = nn.Parameter(torch.zeros(1, embed_dims, patch_height, patch_width))
        trunc_normal_(pos_embed, std=0.02)
        return pos_embed

    def _init_weights(self, m: nn.Module):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    # used in building optimizer
    @torch.jit.ignore
    def no_weight_decay(self):
        return {"pos_embed"}

    # used in building optimizer
    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {}

    @staticmethod
    def _make_patch_embed(in_chans=3, embed_dim=96, patch_size=4, patch_norm=True, norm_layer=nn.LayerNorm, channel_first=False):
        # if channel first, then Norm and Output are both channel_first
        return nn.Sequential(
            nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size, bias=True),
            (nn.Identity() if channel_first else Permute(0, 2, 3, 1)),
            (norm_layer(embed_dim) if patch_norm else nn.Identity()),
        )

    @staticmethod
    def _make_patch_embed_v2(in_chans=3, embed_dim=96, patch_size=4, patch_norm=True, norm_layer=nn.LayerNorm, channel_first=False):
        # if channel first, then Norm and Output are both channel_first
        stride = patch_size // 2
        kernel_size = stride + 1
        padding = 1
        return nn.Sequential(
            nn.Conv2d(in_chans, embed_dim // 2, kernel_size=kernel_size, stride=stride, padding=padding),
            (nn.Identity() if (channel_first or (not patch_norm)) else Permute(0, 2, 3, 1)),
            (norm_layer(embed_dim // 2) if patch_norm else nn.Identity()),
            (nn.Identity() if (channel_first or (not patch_norm)) else Permute(0, 3, 1, 2)),
            nn.GELU(),
            nn.Conv2d(embed_dim // 2, embed_dim, kernel_size=kernel_size, stride=stride, padding=padding),
            (nn.Identity() if channel_first else Permute(0, 2, 3, 1)),
            (norm_layer(embed_dim) if patch_norm else nn.Identity()),
        )

    @staticmethod
    def _make_patch_embed_s2(in_chans=20, embed_dim=64, patch_norm=True, norm_layer=nn.LayerNorm, channel_first=False):
        return nn.Sequential(
            nn.Conv2d(in_chans, embed_dim, kernel_size=3, stride=2, padding=1),
            (nn.Identity() if channel_first else Permute(0, 2, 3, 1)),
            (norm_layer(embed_dim) if patch_norm else nn.Identity()),
        )

    def _compute_stca_threshold(self, x_time_s: th.Tensor, H: int, W: int) -> th.Tensor:
        if self.stca_winsorize_q is None:
            return torch.sum(x_time_s, dim=1) / (H * W * self.factor)
        with torch.no_grad():
            xt_f32 = x_time_s.float()
            cc_list = []
            for batch_id in range(xt_f32.shape[0]):
                row = xt_f32[batch_id]
                active = row[row > 0]
                if active.numel() >= 20:
                    q_val = torch.quantile(active, self.stca_winsorize_q)
                    cc_b = row.clamp(max=q_val).mean() / self.factor
                else:
                    cc_b = row.mean() / self.factor
                cc_list.append(cc_b)
            return torch.stack(cc_list, dim=0).to(dtype=x_time_s.dtype)

    def forward(self, x: th.Tensor, prev_states: Optional[LstmStates] = None, token_mask: Optional[th.Tensor] = None) \
            -> Tuple[BackboneFeatures, LstmStates]:
        # Temporal Continuity Assessment
        # B,C,H,W
        hf_s8 = None
        if self.hr_folding is not None:
            if self.hr_folding.return_hf_detail:
                x, x_time, hf_s8 = self.hr_folding(x)
            else:
                x, x_time = self.hr_folding(x)
        else:
            if self.stca_fix_p2_t10:
                n_bins = x.shape[1] // 2
                bins = torch.arange(1, n_bins + 1, dtype=x.dtype, device=x.device)
                w = torch.cat([bins, bins], dim=0).view(1, -1, 1, 1)
                x_time = torch.sum(x * w, dim=1, keepdim=True)
            else:
                x_time = x.clone()
                for i in range(x_time.shape[1]//2):
                    x_time[:,2*i,:,:] = x_time[:,2*i,:,:] * (i+1)
                    x_time[:,2*i+1,:,:] = x_time[:,2*i+1,:,:] * (i+1)
                x_time = torch.sum(x_time, dim=1, keepdim=True)
        # Average pooling
        # B,1,H,W
        x_time = self.time_embed(x_time)
        B, C, H, W = x_time.shape

        x = self.patch_embed(x)
        if self.pos_embed is not None:
            pos_embed = self.pos_embed.permute(0, 2, 3, 1) if not self.channel_first else self.pos_embed
            x = x + pos_embed

        if prev_states is None:
            prev_states = [None] * self.num_stages
        assert len(prev_states) == self.num_stages
        states: LstmStates = list()
        output: Dict[int, FeatureMap] = {}
        x_time_s8 = None
        for stage_idx, stage in enumerate(self.stages):
            if stage_idx == 0:
                # Spatial Continuity Assessment
                x_time = F.conv2d(
                    x_time,
                    self.gaussian_weight.to(dtype=x_time.dtype, device=x.device),
                    padding=self.gaussian_kernel // 2,
                )
            if stage_idx in [0, 1]:
                # Local Window Sorting for stage 1 and 2
                x_time2 = self.maxpl(x_time)
                x_time2 = self.unspamle(x_time2)
                x_time2 = x_time2.flatten(2, 3)
            else:
                x_time2 = x_time.flatten(2, 3)

            if stage_idx == 1:
                x_time_s8 = x_time
            x_time = x_time.flatten(2, 3).squeeze(1)
            x_time_s = torch.log1p(F.relu(x_time)) if self.stca_log_compress else x_time
            # Sparsification threshold
            cc = self._compute_stca_threshold(x_time_s, H, W)
            gts = []
            for batch_id in range(x_time_s.shape[0]):
                gt = x_time_s[batch_id] >= cc[batch_id]
                gts.append(gt)
            gts = torch.stack(gts, dim=0)
            K = torch.sum(gts, dim=1)

            # Index of kept tokens (with minimum retention floor for sparse challenge scenes)
            min_k = max(1, int(x_time_s.shape[1] * self.stca_min_keep_ratio))
            k_keep = max(min_k, min(int(K.max().item()), x_time_s.shape[1]))
            index_token = torch.topk(x_time_s, k=k_keep, dim=1, largest=True, sorted=False)[1]
            index_token.requires_grad_(False)
            # Information-Prioritized Local Sorting
            indices = torch.argsort(x_time2.squeeze(1).gather(dim=1, index=index_token), dim=1)
            indices.requires_grad_(False)
            index_token = index_token.unsqueeze(1)
            indices = indices.unsqueeze(1)
            
            x, state, x_fpn = stage(x, index_token, indices, prev_states[stage_idx])

            states.append(state)
            stage_number = stage_idx + 1
            output[stage_number] = x_fpn

            x_time = x_time.unsqueeze(1).view(B, C, H, W)
            x_time = self.index_down(x_time)
            B, C, H, W = x_time.shape
        if hf_s8 is not None:
            if self.stem_stride_4 and self.hf_s8_gate is not None:
                hf_feat = self.hf_norm(self.hf_proj(hf_s8))
                if self.hf_s8_activity_mask and x_time_s8 is not None:
                    x_act = F.relu(x_time_s8.to(dtype=hf_feat.dtype))
                    hf_act = (x_act / (x_act + 0.15)).detach()
                    hf_feat = hf_feat * hf_act
                s2_feat = output[2]
                gate = torch.sigmoid(self.hf_s8_gate(torch.cat([s2_feat, hf_feat], dim=1)))
                output[2] = s2_feat + hf_feat * gate * self.hf_s8_scale
            else:
                output[0] = hf_s8
        return output, states

class RNNDetectorStage(nn.Module):
    """Operates with NCHW [channel-first] format as input and output.
    """
    def __init__(self,
                 i_layer=None, 
                 hw=None,
                 norm_layer=None,
                 channel_first=None,
                 depths=None,
                 use_checkpoint=None,
                 dims = None,
                 dpr = None,
                 stage_cfg=None,
                 scmm_pool_hw=None): #: DictConfig):
        super().__init__()
        self.num_layers = len(depths)
        self.dims = dims
        self.channel_first = channel_first
        self.dpr = dpr
        ######## VSS config ########
        downsample_version= "v3"
        ssm_d_state=1
        ssm_ratio=2.0
        ssm_dt_rank="auto"
        ssm_act_layer="silu"       
        ssm_conv=3
        ssm_conv_bias=False
        ssm_drop_rate=0.0
        ssm_init="v0"
        forward_type="v05_noz"
        # =========================
        mlp_ratio=4.0
        mlp_act_layer="gelu"
        mlp_drop_rate=0.0
        gmlp=False
        # =========================
        _ACTLAYERS = dict(
            silu=nn.SiLU, 
            gelu=nn.GELU, 
            relu=nn.ReLU, 
            sigmoid=nn.Sigmoid,
        )
        ssm_act_layer: nn.Module = _ACTLAYERS.get(ssm_act_layer.lower(), None)
        mlp_act_layer: nn.Module = _ACTLAYERS.get(mlp_act_layer.lower(), None)
        
        _make_downsample = dict(
            v1=PatchMerging2D, 
            v2=self._make_downsample, 
            v3=self._make_downsample_v3, 
            none=(lambda *_, **_k: None),
        ).get(downsample_version, None)

        self.downsample = _make_downsample(
            self.dims[i_layer], 
            self.dims[i_layer+1], 
            norm_layer=norm_layer,
            channel_first=self.channel_first,
        ) if (i_layer < self.num_layers - 1) else nn.Identity()

        self.smambalayer = self._make_layer(
                    i_layer = i_layer,
                    hw = hw,
                    drop_path = self.dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                    use_checkpoint=use_checkpoint,
                    norm_layer=norm_layer,
                    downsample=self.downsample,
                    channel_first=self.channel_first,
                    # =================
                    ssm_d_state=ssm_d_state,
                    ssm_ratio=ssm_ratio,
                    ssm_dt_rank=ssm_dt_rank,
                    ssm_act_layer=ssm_act_layer,
                    ssm_conv=ssm_conv,
                    ssm_conv_bias=ssm_conv_bias,
                    ssm_drop_rate=ssm_drop_rate,
                    ssm_init=ssm_init,
                    forward_type=forward_type,
                    # =================
                    mlp_ratio=mlp_ratio,
                    mlp_act_layer=mlp_act_layer,
                    mlp_drop_rate=mlp_drop_rate,
                    gmlp=gmlp,
                    scmm_pool_hw=scmm_pool_hw,
                    )

        ##### LSTM config #####
        lstm_cfg = stage_cfg.lstm
        self.lstm = DWSConvLSTM2d(dim=self.dims[i_layer],
                                  dws_conv=lstm_cfg.dws_conv,
                                  dws_conv_only_hidden=lstm_cfg.dws_conv_only_hidden,
                                  dws_conv_kernel_size=lstm_cfg.dws_conv_kernel_size,
                                  cell_update_dropout=lstm_cfg.get('drop_cell_update', 0))

    def forward(self, x: th.Tensor, index_token: th.Tensor, indices: th.Tensor,
                h_and_c_previous: Optional[LstmState] = None) \
            -> Tuple[FeatureMap, FeatureMap, LstmState]:
        x, index_token, indices = self.smambalayer((x, index_token, indices))
        h_c_tuple = self.lstm(x, h_and_c_previous)
        x_fpn = h_c_tuple[0]
        x = self.downsample(x_fpn)
        return x, h_c_tuple, x_fpn
    @staticmethod
    def _make_downsample(dim=96, out_dim=192, norm_layer=nn.LayerNorm, channel_first=False):
        # if channel first, then Norm and Output are both channel_first
        return nn.Sequential(
            (nn.Identity() if channel_first else Permute(0, 3, 1, 2)),
            nn.Conv2d(dim, out_dim, kernel_size=2, stride=2),
            (nn.Identity() if channel_first else Permute(0, 2, 3, 1)),
            norm_layer(out_dim),
        )

    @staticmethod
    def _make_downsample_v3(dim=96, out_dim=192, norm_layer=nn.LayerNorm, channel_first=False):
        # if channel first, then Norm and Output are both channel_first
        return nn.Sequential(
            (nn.Identity() if channel_first else Permute(0, 3, 1, 2)),
            nn.Conv2d(dim, out_dim, kernel_size=3, stride=2, padding=1),
            (nn.Identity() if channel_first else Permute(0, 2, 3, 1)),
            norm_layer(out_dim),
        )

    @staticmethod
    def _make_layer(
        i_layer=96, 
        hw = None,
        drop_path=[0.1, 0.1], 
        use_checkpoint=False, 
        norm_layer=nn.LayerNorm,
        downsample=nn.Identity(),
        channel_first=False,
        # ===========================
        ssm_d_state=16,
        ssm_ratio=2.0,
        ssm_dt_rank="auto",       
        ssm_act_layer=nn.SiLU,
        ssm_conv=3,
        ssm_conv_bias=True,
        ssm_drop_rate=0.0, 
        ssm_init="v0",
        forward_type="v2",
        # ===========================
        mlp_ratio=4.0,
        mlp_act_layer=nn.GELU,
        mlp_drop_rate=0.0,
        gmlp=False,
        scmm_pool_hw=None,
        **kwargs,
    ):
        # if channel first, then Norm and Output are both channel_first
        depth = len(drop_path)
        blocks = []
        for d in range(depth):
            if i_layer in [0, 1]:
                blocks.append(SSM(
                    idx=i_layer, 
                    drop_path=drop_path[d],
                    norm_layer=norm_layer,
                    channel_first=channel_first,
                    ssm_d_state=ssm_d_state,
                    ssm_ratio=ssm_ratio,
                    ssm_dt_rank=ssm_dt_rank,
                    ssm_act_layer=ssm_act_layer,
                    ssm_conv=ssm_conv,
                    ssm_conv_bias=ssm_conv_bias,
                    ssm_drop_rate=ssm_drop_rate,
                    ssm_init=ssm_init,
                    forward_type=forward_type,
                    mlp_ratio=mlp_ratio,
                    mlp_act_layer=mlp_act_layer,
                    mlp_drop_rate=mlp_drop_rate,
                    gmlp=gmlp,
                    use_checkpoint=use_checkpoint,
                ))
            else:
                blocks.append(SCMM(
                    idx=i_layer,
                    hw = hw, 
                    drop_path=drop_path[d],
                    norm_layer=norm_layer,
                    channel_first=channel_first,
                    ssm_d_state=ssm_d_state,
                    ssm_ratio=ssm_ratio,
                    ssm_dt_rank=ssm_dt_rank,
                    ssm_act_layer=ssm_act_layer,
                    ssm_conv=ssm_conv,
                    ssm_conv_bias=ssm_conv_bias,
                    ssm_drop_rate=ssm_drop_rate,
                    ssm_init=ssm_init,
                    forward_type=forward_type,
                    mlp_ratio=mlp_ratio,
                    mlp_act_layer=mlp_act_layer,
                    mlp_drop_rate=mlp_drop_rate,
                    gmlp=gmlp,
                    use_checkpoint=use_checkpoint,
                    scmm_pool_hw=scmm_pool_hw,
                ))
        
        return nn.Sequential(OrderedDict(
            blocks=nn.Sequential(*blocks,),
        ))

    # used to load ckpt from previous training code
    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):

        def check_name(src, state_dict: dict = state_dict, strict=False):
            if strict:
                if prefix + src in list(state_dict.keys()):
                    return True
            else:
                key = prefix + src
                for k in list(state_dict.keys()):
                    if k.startswith(key):
                        return True
            return False

        def change_name(src, dst, state_dict: dict = state_dict, strict=False):
            if strict:
                if prefix + src in list(state_dict.keys()):
                    state_dict[prefix + dst] = state_dict[prefix + src]
                    state_dict.pop(prefix + src)
            else:
                key = prefix + src
                for k in list(state_dict.keys()):
                    if k.startswith(key):
                        new_k = prefix + dst + k[len(key):]
                        state_dict[new_k] = state_dict[k]
                        state_dict.pop(k)

        if check_name("pos_embed", strict=True):
            srcEmb: torch.Tensor = state_dict[prefix + "pos_embed"]
            state_dict[prefix + "pos_embed"] = F.interpolate(srcEmb.float(), size=self.pos_embed.shape[2:4], align_corners=False, mode="bicubic").to(srcEmb.device)

        change_name("patch_embed.proj", "patch_embed.0")
        change_name("patch_embed.norm", "patch_embed.2")
        for i in range(100):
            for j in range(100):
                change_name(f"layers.{i}.blocks.{j}.ln_1", f"layers.{i}.blocks.{j}.norm")
                change_name(f"layers.{i}.blocks.{j}.self_attention", f"layers.{i}.blocks.{j}.op")
        change_name("norm", "classifier.norm")
        change_name("head", "classifier.head")

        return super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
