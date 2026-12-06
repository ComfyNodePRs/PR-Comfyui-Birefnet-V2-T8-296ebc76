"""Building blocks of BiRefNet-V2 (inference path), ported from models/modules/ and models/outward_ref/gradient.py
of https://github.com/ZhengPeng7/BiRefNet-V2. Module and attribute names are kept so the released state dicts load.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ---------- models/modules/utils.py ----------

def parse_overlap(overlap, ks_h, ks_w):
    """Parse overlap config into (overlap_h, overlap_w). Values < 1 are treated as ratios."""
    def parse_single(val, ks):
        return int(val * ks) if val < 1 else int(val)

    if isinstance(overlap, (list, tuple)):
        return parse_single(overlap[0], ks_h), parse_single(overlap[1], ks_w)
    return parse_single(overlap, ks_h), parse_single(overlap, ks_w)


def image2patches(image, ks_h=2, ks_w=2, patch_ref=None, transformation='b c (h hg) (w wg) -> b (c hg wg) h w', overlap=0):
    """Split image into patches and merge into channel dimension."""
    if patch_ref is not None:
        ks_h, ks_w = image.shape[-2] // patch_ref.shape[-2], image.shape[-1] // patch_ref.shape[-1]

    overlap_h, overlap_w = parse_overlap(overlap, ks_h, ks_w)

    if overlap_h == 0 and overlap_w == 0:
        return rearrange(image, transformation, hg=ks_h, wg=ks_w)

    B, C, H, W = image.shape
    patch_h = ks_h + 2 * overlap_h
    patch_w = ks_w + 2 * overlap_w

    padded = F.pad(image, (overlap_w, overlap_w, overlap_h, overlap_h), mode='reflect')
    patches = padded.unfold(2, patch_h, ks_h).unfold(3, patch_w, ks_w)
    patches = patches.permute(0, 1, 4, 5, 2, 3).contiguous()
    out_h, out_w = H // ks_h, W // ks_w
    return patches.view(B, C * patch_h * patch_w, out_h, out_w)


def get_patch_channels(in_channels, ks_h, ks_w, overlap=0):
    """Calculate output channels after image2patches."""
    overlap_h, overlap_w = parse_overlap(overlap, ks_h, ks_w)
    return in_channels * (ks_h + 2 * overlap_h) * (ks_w + 2 * overlap_w)


def build_act_layer(act_layer):
    activations = {
        'GELU': nn.GELU,
        'ReLU': nn.ReLU,
    }
    if act_layer not in activations:
        raise NotImplementedError(f'build_act_layer does not support {act_layer}')
    return activations[act_layer]()


def build_norm_layer(dim, norm_layer, in_format='channels_first', out_format='channels_first', eps=1e-6):
    layers = []
    if norm_layer == 'LN':
        if in_format == 'channels_first':
            layers.append(to_channels_last())
        layers.append(nn.LayerNorm(dim, eps=eps))
        if out_format == 'channels_first':
            layers.append(to_channels_first())
    elif norm_layer == 'BN':
        layers.append(nn.BatchNorm2d(dim, eps=eps))
    else:
        raise NotImplementedError(f'build_norm_layer does not support {norm_layer}')
    return nn.Sequential(*layers)


class to_channels_first(nn.Module):
    def forward(self, x):
        return x.permute(0, 3, 1, 2)


class to_channels_last(nn.Module):
    def forward(self, x):
        return x.permute(0, 2, 3, 1)


# ---------- models/modules/aspp.py ----------

class _ASPPModule(nn.Module):
    def __init__(self, in_channels, planes, kernel_size, padding, dilation, *, config):
        super().__init__()
        self.atrous_conv = nn.Conv2d(in_channels, planes, kernel_size=kernel_size,
                                     stride=1, padding=padding, dilation=dilation, bias=False)
        self.norm = build_norm_layer(planes, config.norm)
        self.act = build_act_layer(config.act)

    def forward(self, x):
        x = self.atrous_conv(x)
        x = self.norm(x)

        return self.act(x)


class ASPP(nn.Module):
    def __init__(self, in_channels=64, out_channels=None, output_stride=16, *, config):
        super().__init__()
        if out_channels is None:
            out_channels = in_channels
        mid_channels = 256
        if output_stride == 16:
            dilations = [1, 6, 12, 18]
        elif output_stride == 8:
            dilations = [1, 12, 24, 36]
        else:
            raise NotImplementedError

        self.aspp1 = _ASPPModule(in_channels, mid_channels, 1, padding=0, dilation=dilations[0], config=config)
        self.aspp2 = _ASPPModule(in_channels, mid_channels, 3, padding=dilations[1], dilation=dilations[1], config=config)
        self.aspp3 = _ASPPModule(in_channels, mid_channels, 3, padding=dilations[2], dilation=dilations[2], config=config)
        self.aspp4 = _ASPPModule(in_channels, mid_channels, 3, padding=dilations[3], dilation=dilations[3], config=config)

        self.global_avg_pool = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)),
                                             nn.Conv2d(in_channels, mid_channels, 1, stride=1, bias=False),
                                             build_norm_layer(mid_channels, config.norm),
                                             build_act_layer(config.act))
        self.conv1 = nn.Conv2d(mid_channels * 5, out_channels, 1, bias=False)
        self.norm1 = build_norm_layer(out_channels, config.norm)
        self.act = build_act_layer(config.act)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x1 = self.aspp1(x)
        x2 = self.aspp2(x)
        x3 = self.aspp3(x)
        x4 = self.aspp4(x)
        x5 = self.global_avg_pool(x)
        x5 = F.interpolate(x5, size=x1.size()[2:], mode='bilinear', align_corners=True)
        x = torch.cat((x1, x2, x3, x4, x5), dim=1)

        x = self.conv1(x)
        x = self.norm1(x)
        x = self.act(x)

        return self.dropout(x)


# ---------- models/modules/attention.py ----------

class FFN(nn.Module):
    """Token-input FFN: expects and returns (B, N, C)."""
    def __init__(self, dim, hidden_dim=None, drop=0.):
        super().__init__()
        hidden_dim = hidden_dim or dim * 4
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x_token):
        x = self.fc1(x_token)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class BoundaryDetector(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.edge_conv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=False)
        self.compress = nn.Sequential(
            nn.Conv2d(dim, dim // 4, 1, 1, 0),
            nn.GELU(),
            nn.Conv2d(dim // 4, 1, 1, 1, 0),
            nn.Sigmoid(),
        )

    def forward(self, x):
        edge_feat = self.edge_conv(x).abs()
        boundary_map = self.compress(edge_feat)
        return boundary_map


class BoundaryAwareAttention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=True,
        attn_drop=0.,
        proj_drop=0.,
        boundary_enhance=2.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.attn_drop_p = attn_drop
        self.boundary_enhance = boundary_enhance

        self.boundary_detector = BoundaryDetector(dim)
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.q_boundary_proj = nn.Linear(dim, dim, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.hf_residual = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=False),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1, 1, 0, bias=False),
        )

    def forward(self, x):
        B, C, H, W = x.shape
        N = H * W

        boundary_map = self.boundary_detector(x)
        boundary_flat = boundary_map.flatten(2).transpose(1, 2)
        x_flat = x.flatten(2).transpose(1, 2)

        q_base = self.q(x_flat)
        q_boundary = self.q_boundary_proj(x_flat)
        boundary_weight = boundary_flat * self.boundary_enhance
        q = q_base + boundary_weight * q_boundary
        q = q.reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        kv = self.kv(x_flat).reshape(B, N, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)

        dropout_p = self.attn_drop_p if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=dropout_p,
            is_causal=False,
            scale=self.scale,
        )

        out = out.transpose(1, 2).reshape(B, N, C)
        out = self.proj(out)
        out = self.proj_drop(out)
        out = out.transpose(1, 2).reshape(B, C, H, W)

        hf = self.hf_residual(x)
        return out + boundary_map * hf


class BoundaryAwareTransformerBlock(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        mlp_ratio=2.,
        qkv_bias=True,
        drop=0.,
        attn_drop=0.,
        **kwargs,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = BoundaryAwareAttention(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = FFN(dim=dim, hidden_dim=int(dim * mlp_ratio), drop=drop)

        self.gate = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Sigmoid(),
        )

    def forward(self, x):
        B, C, H, W = x.shape

        x_norm = x.flatten(2).transpose(1, 2)
        x_norm = self.norm1(x_norm)
        x_norm = x_norm.transpose(1, 2).reshape(B, C, H, W)
        x = x + self.attn(x_norm)

        x_token = x.flatten(2).transpose(1, 2)
        x_norm_token = self.norm2(x_token)
        gate = self.gate(x_norm_token)
        ffn_out = self.ffn(x_norm_token)
        combined = (gate * ffn_out).transpose(1, 2).reshape(B, C, H, W)
        return x + combined


class LargeKernelAttention(nn.Module):
    """VAN-style LKA: DW 5x5 + DW 7x7 (dilation 3) + PW 1x1 -> multiplicative attention."""
    def __init__(self, dim):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, 5, 1, 2, groups=dim)
        self.dw_dilated = nn.Conv2d(dim, dim, 7, 1, 9, groups=dim, dilation=3)
        self.pw = nn.Conv2d(dim, dim, 1, 1, 0)

    def forward(self, x):
        return x * self.pw(self.dw_dilated(self.dw(x)))


class LKABlock(nn.Module):
    """Context branch via large-kernel depthwise attention."""
    def __init__(self, dim, num_heads=8, mlp_ratio=2., *, config, **kwargs):
        super().__init__()
        self.norm1 = build_norm_layer(dim, config.norm)
        self.proj_in = nn.Conv2d(dim, dim, 1, 1, 0)
        self.act = build_act_layer(config.act)
        self.lka = LargeKernelAttention(dim)
        self.proj_out = nn.Conv2d(dim, dim, 1, 1, 0)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = FFN(dim=dim, hidden_dim=int(dim * mlp_ratio))

    def forward(self, x):
        B, C, H, W = x.shape
        x = x + self.proj_out(self.lka(self.act(self.proj_in(self.norm1(x)))))
        x_token = x.flatten(2).transpose(1, 2)
        ffn_out = self.ffn(self.norm2(x_token))
        return x + ffn_out.transpose(1, 2).reshape(B, C, H, W)


class DualBranchDISBlock(nn.Module):
    def __init__(self, dim, num_heads=8, mlp_ratio=2., *, config):
        super().__init__()
        self.use_boundary = config.dual_branch_use_boundary
        self.use_context = config.dual_branch_use_context

        if self.use_boundary:
            self.boundary_branch = nn.Sequential(
                nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=False),
                build_norm_layer(dim, config.norm),
                build_act_layer(config.act),
                nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=False),
                build_norm_layer(dim, config.norm),
            )

        if self.use_context:
            TransformerBlockClass = TRANSFORMER_BLOCK_REGISTRY[config.transformer_block]
            self.context_branch = TransformerBlockClass(dim=dim, num_heads=num_heads, mlp_ratio=mlp_ratio, config=config)

        if self.use_boundary and self.use_context:
            self.fusion_gate = nn.Sequential(
                nn.Conv2d(dim * 2, dim, 1, 1, 0),
                nn.Sigmoid(),
            )
            self.fusion_proj = nn.Conv2d(dim * 2, dim, 1, 1, 0)

    def forward(self, x):
        if self.use_boundary and self.use_context:
            boundary_feat = self.boundary_branch(x)
            context_feat = self.context_branch(x)
            concat = torch.cat([boundary_feat, context_feat], dim=1)
            gate = self.fusion_gate(concat)
            fused = self.fusion_proj(concat)
            return gate * boundary_feat + (1 - gate) * context_feat + fused * 0.1
        if self.use_boundary:
            return self.boundary_branch(x)
        return self.context_branch(x)


TRANSFORMER_BLOCK_REGISTRY = {
    'LKABlock': LKABlock,
    'BoundaryAwareTransformerBlock': BoundaryAwareTransformerBlock,
}


# ---------- models/modules/decoder_blocks.py ----------

class BasicDecBlk(nn.Module):
    def __init__(self, in_channels=64, out_channels=64, inter_channels=64, aspp=False, *, config):
        super().__init__()
        inter_channels = config.dec_channels_inter
        self.conv_in = nn.Conv2d(in_channels, inter_channels, 3, 1, padding=1)
        self.act_in = build_act_layer(config.act)
        self.aspp = ASPP(in_channels=inter_channels, config=config) if aspp else None
        self.conv_out = nn.Conv2d(inter_channels, out_channels, 3, 1, padding=1)
        self.norm_in = build_norm_layer(inter_channels, config.norm)
        self.norm_out = build_norm_layer(out_channels, config.norm)

        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=False),
                build_norm_layer(out_channels, config.norm)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)

        out = self.conv_in(x)
        out = self.norm_in(out)
        out = self.act_in(out)
        if self.aspp is not None:
            out = self.aspp(out)
        out = self.conv_out(out)
        out = self.norm_out(out)

        return out + identity


class BasicDecBlkDualBranch(nn.Module):
    def __init__(self, in_channels=64, out_channels=64, inter_channels=64, *, config):
        super().__init__()
        inter_channels = config.dec_channels_inter

        self.conv_in = nn.Conv2d(in_channels, inter_channels, 1, 1, 0)
        self.norm_in = build_norm_layer(inter_channels, config.norm)
        self.act_in = build_act_layer(config.act)

        num_heads = max(1, inter_channels // 16)
        self.dual_branch = DualBranchDISBlock(
            dim=inter_channels,
            num_heads=num_heads,
            mlp_ratio=2.,
            config=config,
        )

        self.conv_out = nn.Conv2d(inter_channels, out_channels, 3, 1, padding=1)
        self.norm_out = build_norm_layer(out_channels, config.norm)

        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=False),
                build_norm_layer(out_channels, config.norm)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)

        out = self.conv_in(x)
        out = self.norm_in(out)
        out = self.act_in(out)

        out = self.dual_branch(out)

        out = self.conv_out(out)
        out = self.norm_out(out)

        return out + identity


DEC_BLK_REGISTRY = {
    'BasicDecBlk': BasicDecBlk,
    'BasicDecBlkDualBranch': BasicDecBlkDualBranch,
}


# ---------- models/modules/layers.py ----------

class SemanticallyGuidedGateConv(nn.Module):
    """Convolutional SGG: fuses semantic + detail via 1x1 + 3x3 depthwise-separable convs into a sigmoid gate."""
    def __init__(self, semantic_channels, high_freq_channels, *, config):
        super().__init__()

        mid_channels = max(16, high_freq_channels // 4)

        self.conv_sem_align = nn.Conv2d(semantic_channels, mid_channels, 1, bias=False)
        self.conv_det_align = nn.Conv2d(high_freq_channels, mid_channels, 1, bias=False)

        self.branch_1x1 = nn.Conv2d(mid_channels * 2, mid_channels, 1, bias=False)
        self.branch_3x3 = nn.Sequential(
            nn.Conv2d(mid_channels * 2, mid_channels * 2, 3, padding=1, groups=mid_channels * 2, bias=False),
            nn.Conv2d(mid_channels * 2, mid_channels, 1, bias=False)
        )

        self.norm = build_norm_layer(mid_channels, config.norm)
        self.act = build_act_layer(config.act)
        self.conv_out = nn.Conv2d(mid_channels, high_freq_channels, kernel_size=1, bias=True)

    def forward(self, x_semantic, x_high_freq):
        if x_semantic.shape[-2:] != x_high_freq.shape[-2:]:
            x_semantic = F.interpolate(x_semantic, size=x_high_freq.shape[-2:], mode='bilinear', align_corners=True)

        feat_sem = self.conv_sem_align(x_semantic)
        feat_det = self.conv_det_align(x_high_freq)
        x_fused = torch.cat([feat_sem, feat_det], dim=1)

        g = self.branch_1x1(x_fused) + self.branch_3x3(x_fused)
        g = self.norm(g)
        g = self.act(g)
        gate = torch.sigmoid(self.conv_out(g))

        return x_high_freq * gate


class PatchEmbedding(nn.Module):
    def __init__(self, in_channels, embed_dim, use_norm=True, use_act=True, *, config):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=1, bias=not use_norm)
        self.norm = build_norm_layer(embed_dim, config.norm) if use_norm else nn.Identity()
        self.act = build_act_layer(config.act) if use_act else nn.Identity()

    def forward(self, x):
        return self.act(self.norm(self.proj(x)))


class SimpleConvs(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        inter_channels: int = 64,
        compress_dim: int = None,
        use_norm: bool = True,
        use_act: bool = True,
        *,
        config,
    ) -> None:
        super().__init__()

        if inter_channels is None:
            inter_channels = min(in_channels, 64)

        if compress_dim and in_channels > compress_dim:
            self.compress = PatchEmbedding(in_channels, compress_dim, use_norm, use_act, config=config)
            in_channels = compress_dim
        else:
            self.compress = None

        layers = []

        layers.append(nn.Conv2d(in_channels, inter_channels, 3, 1, 1, bias=not use_norm))
        if use_norm:
            layers.append(build_norm_layer(inter_channels, config.norm))
        if use_act:
            layers.append(build_act_layer(config.act))

        layers.append(nn.Conv2d(inter_channels, out_channels, 3, 1, 1, bias=not use_norm))
        if use_norm:
            layers.append(build_norm_layer(out_channels, config.norm))
        if use_act:
            layers.append(build_act_layer(config.act))

        self.blocks = nn.Sequential(*layers)

    def forward(self, x):
        if self.compress is not None:
            x = self.compress(x)
        return self.blocks(x)


class SemanticallyGuidedGateWindowAttn(nn.Module):
    """Window cross-attention SGG: detail queries semantic (key/value) per window."""
    def __init__(self, semantic_channels, high_freq_channels, *, config):
        super().__init__()
        self.window_size = config.sgg_window_size

        attn_dim = max(32, high_freq_channels)
        num_heads = max(1, attn_dim // 16)
        self.num_heads = num_heads
        self.head_dim = attn_dim // num_heads
        self.attn_dim = attn_dim

        self.q_proj = nn.Sequential(
            nn.Conv2d(high_freq_channels, attn_dim, 1, bias=False),
            build_norm_layer(attn_dim, config.norm),
        )
        self.kv_proj = nn.Sequential(
            nn.Conv2d(semantic_channels, attn_dim * 2, 1, bias=False),
            build_norm_layer(attn_dim * 2, config.norm),
        )
        self.out_proj = nn.Conv2d(attn_dim, high_freq_channels, 1, bias=False)
        self.gate_proj = nn.Conv2d(high_freq_channels, high_freq_channels, 1, bias=True)

    def _sdpa(self, q, k, v):
        # q/k/v arrive fp32 under autocast (LayerNorm is promoted); cast them so flash / mem-efficient SDPA can run.
        if torch.is_autocast_enabled('cuda'):
            dt = torch.get_autocast_dtype('cuda')
            q, k, v = q.to(dt), k.to(dt), v.to(dt)
        q = q.contiguous() if q.stride(-1) != 1 else q
        k = k.contiguous() if k.stride(-1) != 1 else k
        v = v.contiguous() if v.stride(-1) != 1 else v
        return F.scaled_dot_product_attention(q, k, v)

    def _attention(self, q, kv, B, H, W):
        N = H * W
        q = q.flatten(2).reshape(B, self.num_heads, self.head_dim, N).transpose(2, 3)
        kv = kv.flatten(2).reshape(B, 2, self.num_heads, self.head_dim, N).permute(1, 0, 2, 4, 3)
        k, v = kv.unbind(0)
        attn_out = self._sdpa(q, k, v)
        return attn_out.transpose(2, 3).reshape(B, self.attn_dim, H, W)

    def _window_attention(self, q, kv, B, H, W):
        ws = self.window_size
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h > 0 or pad_w > 0:
            q = F.pad(q, (0, pad_w, 0, pad_h))
            kv = F.pad(kv, (0, pad_w, 0, pad_h))
        Hp, Wp = H + pad_h, W + pad_w
        nH, nW = Hp // ws, Wp // ws
        Bw = B * nH * nW
        N_win = ws * ws

        q = q.reshape(B, self.attn_dim, nH, ws, nW, ws).permute(0, 2, 4, 1, 3, 5).contiguous().view(Bw, self.attn_dim, N_win)
        kv = kv.reshape(B, self.attn_dim * 2, nH, ws, nW, ws).permute(0, 2, 4, 1, 3, 5).contiguous().view(Bw, self.attn_dim * 2, N_win)

        q = q.reshape(Bw, self.num_heads, self.head_dim, N_win).transpose(2, 3)
        kv = kv.reshape(Bw, 2, self.num_heads, self.head_dim, N_win).permute(1, 0, 2, 4, 3)
        k, v = kv.unbind(0)
        attn_out = self._sdpa(q, k, v)

        attn_out = attn_out.transpose(2, 3).reshape(Bw, self.attn_dim, ws, ws)
        attn_out = attn_out.view(B, nH, nW, self.attn_dim, ws, ws).permute(0, 3, 1, 4, 2, 5).contiguous().view(B, self.attn_dim, Hp, Wp)

        if pad_h > 0 or pad_w > 0:
            attn_out = attn_out[:, :, :H, :W]
        return attn_out

    def forward(self, x_semantic, x_high_freq):
        if x_semantic.shape[-2:] != x_high_freq.shape[-2:]:
            x_semantic = F.interpolate(x_semantic, size=x_high_freq.shape[-2:], mode='bilinear', align_corners=True)

        B, _, H, W = x_high_freq.shape
        q = self.q_proj(x_high_freq)
        kv = self.kv_proj(x_semantic)

        ws = self.window_size
        if H <= ws and W <= ws:
            attn_out = self._attention(q, kv, B, H, W)
        else:
            attn_out = self._window_attention(q, kv, B, H, W)

        attn_feat = self.out_proj(attn_out)
        gate = torch.sigmoid(self.gate_proj(attn_feat))
        return x_high_freq * gate


class BasicLatBlk(nn.Module):
    def __init__(self, in_channels=64, out_channels=64, ks=1, s=1, p=0):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, ks, s, p)

    def forward(self, x):
        return self.conv(x)


SGG_REGISTRY = {
    'SemanticallyGuidedGateConv': SemanticallyGuidedGateConv,
    'SemanticallyGuidedGateWindowAttn': SemanticallyGuidedGateWindowAttn,
}

LAT_BLK_REGISTRY = {
    'BasicLatBlk': BasicLatBlk,
}


# ---------- models/outward_ref/gradient.py (inference part) ----------

def _build_or_feature_block(name, in_ch, hid, norm, act):
    if name == 'sepconv':  # depthwise-separable conv: DW 3x3 -> PW 1x1
        return nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, 1, 1, groups=in_ch, bias=False), build_norm_layer(in_ch, norm), build_act_layer(act),
            nn.Conv2d(in_ch, hid, 1, 1, 0, bias=False), build_norm_layer(hid, norm), build_act_layer(act))
    raise ValueError(f"Unknown OR feature_block: {name!r}")


class _GradientStage(nn.Module):
    """Per-stage OR submodule: feature extractor -> optional multiplicative (SE) feature injection."""
    def __init__(self, in_channels, hidden_channels, norm, act, inject, feature_block='sepconv'):
        super().__init__()
        self.feature_block = feature_block
        if feature_block == 'twobranch':
            self._build_twobranch(in_channels, hidden_channels, norm, act)
        else:
            self.feat = _build_or_feature_block(feature_block, in_channels, hidden_channels, norm, act)
        # Training-only edge-map head, kept so that the released state dicts load without unexpected keys.
        self.gdt_convs_pred = nn.Sequential(nn.Conv2d(hidden_channels, 1, 1, 1, 0))
        self.inject = inject
        if inject:
            self.gdt_convs_attn = nn.Sequential(nn.Conv2d(hidden_channels, in_channels, 1, 1, 0))

    def _build_twobranch(self, in_channels, hidden_channels, norm, act):
        self.gdt_convs = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, 1, 1, bias=False),
            build_norm_layer(hidden_channels, norm),
            build_act_layer(act),
        )
        self.boundary_conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels // 2, 3, 1, 1, bias=False),
            build_norm_layer(hidden_channels // 2, norm),
            build_act_layer(act),
            nn.Conv2d(hidden_channels // 2, hidden_channels // 2, 3, 1, 1, groups=hidden_channels // 2),
            build_norm_layer(hidden_channels // 2, norm),
        )
        self.fusion = nn.Conv2d(hidden_channels + hidden_channels // 2, hidden_channels, 1)

    def forward(self, features):
        if self.feature_block == 'twobranch':
            gdt_features = self.gdt_convs(features)
            boundary_features = self.boundary_conv(features)
            features_for_pred = self.fusion(torch.cat([gdt_features, boundary_features], dim=1))
        else:
            features_for_pred = self.feat(features)

        if self.inject:
            attn = self.gdt_convs_attn(features_for_pred)
            return features * (1 + attn.sigmoid())
        return features


class GradientOR(nn.Module):
    """Outward reference 'gradient': per decoder stage, gates the features with an edge-aware signal."""
    def __init__(self, stage_channels, *, config):
        super().__init__()
        cfg = config.or_gradient
        self.stages = nn.ModuleList([
            _GradientStage(
                in_channels=c,
                hidden_channels=cfg['hidden_channels'],
                norm=config.norm,
                act=config.act,
                inject=cfg['inject'],
                feature_block=cfg.get('feature_block', 'sepconv'),
            )
            for c in stage_channels
        ])

    def forward_stage(self, stage_idx, feat):
        return self.stages[stage_idx](feat)


# Only the 'gradient' strategy has released weights; the others of the BiRefNet-V2 code are not shipped here.
OR_REGISTRY = {
    'gradient': GradientOR,
}


def build_or(name, **kwargs):
    if name is None:
        return None
    if name not in OR_REGISTRY:
        raise ValueError(f"Unknown OR strategy: {name!r}. Available here: {list(OR_REGISTRY)}")
    return OR_REGISTRY[name](**kwargs)
