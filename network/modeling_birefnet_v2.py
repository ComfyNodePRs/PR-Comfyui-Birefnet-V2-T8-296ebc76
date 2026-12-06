"""BiRefNet-V2 for Hugging Face `transformers` (remote code, inference only).

Ported from models/birefnet_v2/ of https://github.com/ZhengPeng7/BiRefNet-V2. Module names match the original,
so the released checkpoints load key for key. Usage:

    model = AutoModelForImageSegmentation.from_pretrained(repo_id, trust_remote_code=True)
    pred = model(x)[-1].sigmoid()   # x: B x 3 x H x W, ImageNet-normalized; pred: B x 1 x ir_size, float32
"""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from .configuration_birefnet_v2 import BiRefNetV2Config
from .blocks_birefnet_v2 import (
    DEC_BLK_REGISTRY, LAT_BLK_REGISTRY, SGG_REGISTRY, SimpleConvs, build_or, get_patch_channels, image2patches,
)


# Backbone key -> (timm model name, indices of the blocks whose outputs feed the decoder).
DINO_V3_TIMM_MODELS = {
    'dino_v3_s': ('vit_small_patch16_dinov3.lvd1689m', (3, 5, 7, 11)),
    'dino_v3_s_plus': ('vit_small_plus_patch16_dinov3.lvd1689m', (3, 5, 7, 11)),
    'dino_v3_b': ('vit_base_patch16_dinov3.lvd1689m', (3, 5, 7, 11)),
    'dino_v3_l': ('vit_large_patch16_dinov3.lvd1689m', (5, 11, 17, 23)),
    'dino_v3_h_plus': ('vit_huge_plus_patch16_dinov3.lvd1689m', (7, 15, 23, 31)),
    'dino_v3_7b': ('vit_7b_patch16_dinov3.lvd1689m', (9, 19, 29, 39)),
}


def build_backbone(bb_name):
    model_name, out_indices = DINO_V3_TIMM_MODELS[bb_name]
    # pretrained=False: the backbone weights come with this model's own weights, nothing is downloaded.
    bb = timm.create_model(
        model_name=model_name,
        pretrained=False,
        features_only=True,
        dynamic_img_size=True,
        out_indices=out_indices,
    )
    # timm<1.0.23 lacks this hook: from_pretrained of transformers>=5 then leaves the RoPE buffers uninitialized.
    if not hasattr(bb.model.rope, 'init_non_persistent_buffers'):
        raise ImportError(f'BiRefNet-V2 needs timm>=1.0.23 (found {timm.__version__}): older versions give NaN outputs')
    return bb


class InwardReferenceModule(nn.Module):
    def __init__(self, ipt_blk, gate=None, use_gate=False):
        super().__init__()
        self.ipt_blk = ipt_blk
        self.gate = gate
        self.use_gate = use_gate

    def forward(self, patches_or_features, target_size, semantic_features=None):
        if patches_or_features.shape[-2:] != tuple(target_size):
            patches_or_features = F.interpolate(patches_or_features, size=target_size, mode='bilinear', align_corners=True)
        inward_ref = self.ipt_blk(patches_or_features)
        if self.use_gate and self.gate is not None:
            inward_ref = self.gate(semantic_features, inward_ref)
        return inward_ref


class Decoder(nn.Module):
    def __init__(self, channels, config):
        super().__init__()
        self.config = config
        DecoderBlock = DEC_BLK_REGISTRY[config.dec_blk]
        LateralBlock = LAT_BLK_REGISTRY[config.lat_blk]

        # DINOv3 features are single-scale: the pyramid necks map them to these decoder input channels.
        self.manually_controlled_decoder_in_channels = [1536, 768, 384, 192]
        self.pyramid_necks = nn.ModuleList([
            LateralBlock(channels[i], self.manually_controlled_decoder_in_channels[i])
            for i in range(4)
        ])

        if config.dec_ipt:
            self.split = config.dec_ipt_split
            self.overlap = config.dec_ipt_overlap
            self.ipt_transformation = {
                's2d': 'b c (h hg) (w wg) -> b (c hg wg) h w',
                'grid_split': 'b c (hg h) (wg w) -> b (c hg wg) h w',
            }[config.ir_patch_layout]
            ic = 64
            if self.split:
                ks_values = [32, 16, 8, 4, 1]  # patch sizes for each stage
                ipt_blk_in_channels = [get_patch_channels(3, ks, ks, self.overlap) for ks in ks_values]
            else:
                ipt_blk_in_channels = [3] * 5
            _ipt_ref = self.manually_controlled_decoder_in_channels
            ipt_blk_out_channels = [
                (round(_ipt_ref[min(i, 3)] * v) if isinstance(v, float) else v)
                for i, v in enumerate(config.inward_ref_channels)
            ]
        else:
            self.split = None
            self.overlap = 0
            ipt_blk_out_channels = None

        bb_neck_out_channels = list(self.manually_controlled_decoder_in_channels)
        dec_blk_out_channels = bb_neck_out_channels[1:] + [bb_neck_out_channels[-1] // 2]

        if config.dec_ipt:
            dec_blk_in_channels = [bb_neck_out_channels[i] + ipt_blk_out_channels[i] for i in range(len(bb_neck_out_channels))]

            ipt_blks = [
                SimpleConvs(
                    ipt_blk_in_channels[i], ipt_blk_out_channels[i],
                    inter_channels=ic, compress_dim=config.dec_ipt_compress, config=config)
                if ipt_blk_out_channels[i] > 0 else None
                for i in range(5)
            ]

            if config.use_SGG:
                SGG_cls = SGG_REGISTRY[config.sgg_blk]
                SGG_stage4 = SGG_REGISTRY[config.sgg_blk_stage4]
                gates_semantic_channels = bb_neck_out_channels + [dec_blk_out_channels[3]]
                gates = [
                    (SGG_cls if i < 4 else SGG_stage4)(
                        semantic_channels=gates_semantic_channels[i], high_freq_channels=ipt_blk_out_channels[i],
                        config=config)
                    if ipt_blk_out_channels[i] > 0 else None
                    for i in range(5)
                ]
            else:
                gates = [None] * 5

            self.inward_refs = nn.ModuleDict({
                str(i): InwardReferenceModule(ipt_blks[i], gates[i], config.use_SGG)
                for i in range(5) if ipt_blk_out_channels[i] > 0
            })
        else:
            dec_blk_in_channels = bb_neck_out_channels.copy()

        self.decoder_blocks = nn.ModuleList([
            DecoderBlock(dec_blk_in_channels[i], dec_blk_out_channels[i], config=config)
            for i in range(4)
        ])

        in_ch_out = dec_blk_out_channels[3] + (ipt_blk_out_channels[4] if config.dec_ipt else 0)
        self.conv_out1 = nn.Sequential(nn.Conv2d(in_ch_out, 1, 1, 1, 0))

        if config.ms_supervision:
            # Training-only multi-scale heads, kept so that the released state dicts load without unexpected keys.
            self.conv_ms_spvns = nn.ModuleList([
                nn.Conv2d(dec_blk_out_channels[i], 1, 1, 1, 0)
                for i in range(3)
            ])

        self.or_module = build_or(
            config.out_ref if config.ms_supervision else None,
            stage_channels=dec_blk_out_channels[:3],
            config=config,
        )

    def forward(self, features):
        x, x1, x2, x3, x4 = features

        feature_list = [x4, x3, x2, x1]
        size_templates = [(x.shape[2] // (2 ** i), x.shape[3] // (2 ** i)) for i in (5, 4, 3, 2)]

        for i in range(4):
            feature_list[i] = F.interpolate(feature_list[i], size=size_templates[i], mode='bilinear', align_corners=True)
            feature_list[i] = self.pyramid_necks[i](feature_list[i])

        prev_output = None

        for stage_idx in range(3):
            curr_feat = feature_list[stage_idx]

            if prev_output is not None:
                upsampled = F.interpolate(prev_output, size=curr_feat.shape[2:], mode='bilinear', align_corners=True)
                curr_feat = upsampled + curr_feat

            if self.config.dec_ipt and str(stage_idx) in self.inward_refs:
                patches_batch = image2patches(x, patch_ref=curr_feat, transformation=self.ipt_transformation, overlap=self.overlap) if self.split else x
                inward_ref = self.inward_refs[str(stage_idx)](patches_batch, curr_feat.shape[2:], curr_feat)
                curr_feat = torch.cat((curr_feat, inward_ref), 1)

            curr_output = self.decoder_blocks[stage_idx](curr_feat)

            if self.or_module is not None:
                curr_output = self.or_module.forward_stage(stage_idx, curr_output)

            prev_output = curr_output

        # Stage 3 (x1 resolution)
        curr_feat = feature_list[3]
        upsampled = F.interpolate(prev_output, size=curr_feat.shape[2:], mode='bilinear', align_corners=True)
        curr_feat = upsampled + curr_feat

        if self.config.dec_ipt and '3' in self.inward_refs:
            patches_batch = image2patches(x, patch_ref=curr_feat, transformation=self.ipt_transformation, overlap=self.overlap) if self.split else x
            inward_ref = self.inward_refs['3'](patches_batch, curr_feat.shape[2:], curr_feat)
            curr_feat = torch.cat((curr_feat, inward_ref), 1)

        curr_output = self.decoder_blocks[3](curr_feat)

        curr_output = F.interpolate(curr_output, size=x.shape[2:], mode='bilinear', align_corners=True)

        if self.config.dec_ipt and '4' in self.inward_refs:
            patches_batch = image2patches(x, patch_ref=curr_output, transformation=self.ipt_transformation, overlap=self.overlap) if self.split else x
            inward_ref = self.inward_refs['4'](patches_batch, x.shape[2:], curr_output)
            curr_output = torch.cat((curr_output, inward_ref), 1)

        p1_out = self.conv_out1(curr_output)
        return [p1_out]


class BiRefNetV2(nn.Module):
    config_class = BiRefNetV2Config

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.bb = build_backbone(config.bb)

        channels = config.lateral_channels_in_collection

        if config.squeeze_block:
            squeeze_cls_name = config.squeeze_block.split('_x')[0]
            squeeze_cls = DEC_BLK_REGISTRY[squeeze_cls_name]
            squeeze_num = int(config.squeeze_block.split('_x')[1])
            kwargs = {'aspp': True} if squeeze_cls_name == 'BasicDecBlk' else {}
            self.squeeze_module = nn.Sequential(*[
                squeeze_cls(channels[0], channels[0], config=config, **kwargs)
                for _ in range(squeeze_num)
            ])

        self.decoder = Decoder(channels, config)

    @staticmethod
    def _resize_to(t, size_wh):
        # config sizes are (W, H); tensor / F.interpolate use (H, W).
        target_hw = (size_wh[1], size_wh[0])
        if tuple(t.shape[-2:]) == target_hw:
            return t
        return F.interpolate(t, size=target_hw, mode='bilinear', align_corners=True)

    def forward(self, x, size=None, ir_size=None):
        """x: B x 3 x H x W, ImageNet-normalized; resized internally to config.size (backbone) and config.ir_size
        (decoder). Returns a list whose last item is the float32 B x 1 x ir_size[1] x ir_size[0] logit map.
        The caller controls autocast for the selected device."""
        if x.dtype == torch.float16 or self.decoder.conv_out1[0].weight.dtype == torch.float16:
            raise TypeError('BiRefNet-V2 gives NaN outputs in float16: select FP32 or BF16.')
        x_bb = self._resize_to(x, size or self.config.size)
        x_ir = self._resize_to(x, ir_size or self.config.ir_size)
        x1, x2, x3, x4 = self.bb(x_bb)
        if self.config.squeeze_block:
            x4 = self.squeeze_module(x4)
        preds = self.decoder([x_ir, x1, x2, x3, x4])
        return [pred.float() for pred in preds]
