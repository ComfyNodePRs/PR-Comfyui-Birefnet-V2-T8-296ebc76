"""Configuration of BiRefNet-V2 for Hugging Face `transformers` (remote code).

Holds every setting that building the network and running its inference forward read; the defaults are those
of the BiRefNet-V2 code (https://github.com/ZhengPeng7/BiRefNet-V2). Training-only settings are not included.
"""


# Channels of the four DINOv3 feature maps that enter the decoder, per backbone key.
DINO_V3_LATERAL_CHANNELS = {
    'dino_v3_7b': [4096] * 4, 'dino_v3_h_plus': [1280] * 4, 'dino_v3_l': [1024] * 4,
    'dino_v3_b': [768] * 4, 'dino_v3_s_plus': [384] * 4, 'dino_v3_s': [384] * 4,
}


class BiRefNetV2Config:
    model_type = 'birefnet_v2'

    def __init__(
        self,
        bb='dino_v3_l',
        size=(1024, 1024),
        ir_size=None,
        ms_supervision=True,
        out_ref='gradient',
        or_gradient=None,
        dec_ipt=True,
        dec_ipt_split=True,
        dec_ipt_overlap=0.2,
        ir_patch_layout='s2d',
        dec_ipt_compress=64,
        inward_ref_channels=(96, 96, 96, 96, 96),
        use_SGG=True,
        sgg_blk='SemanticallyGuidedGateWindowAttn',
        sgg_window_size=16,
        sgg_blk_stage4='SemanticallyGuidedGateConv',
        dec_blk='BasicDecBlkDualBranch',
        squeeze_block='BasicDecBlk_x1',
        transformer_block='LKABlock',
        dual_branch_use_boundary=True,
        dual_branch_use_context=True,
        norm='LN',
        act='GELU',
        lat_blk='BasicLatBlk',
        dec_channels_inter=64,
    ):
        """size / ir_size are (W, H), multiples of 32: the backbone input and the decoder / output resolution
        (ir_size follows size unless set); the model resizes its input to them internally."""
        if bb not in DINO_V3_LATERAL_CHANNELS:
            raise ValueError(f'bb must be one of {list(DINO_V3_LATERAL_CHANNELS)}, got {bb!r}')
        if ir_patch_layout == 'grid_split' and dec_ipt_overlap != 0:
            raise ValueError('grid_split IR layout requires dec_ipt_overlap=0')
        self.bb = bb
        self.size = list(size)
        self.ir_size = list(size if ir_size is None else ir_size)
        for name, value in (('size', self.size), ('ir_size', self.ir_size)):
            if len(value) != 2 or any(side < 32 or side % 32 for side in value):
                raise ValueError(f'{name}={value} must be (W, H) with both divisible by 32')
        self.ms_supervision = ms_supervision
        self.out_ref = out_ref
        self.or_gradient = dict(or_gradient) if or_gradient is not None else {
            'feature_block': 'sepconv', 'inject': True, 'hidden_channels': 16}
        self.dec_ipt = dec_ipt
        self.dec_ipt_split = dec_ipt_split
        self.dec_ipt_overlap = dec_ipt_overlap
        self.ir_patch_layout = ir_patch_layout
        self.dec_ipt_compress = dec_ipt_compress
        # Per-stage channels of the inward reference (decoder stages 0-3 + final output):
        # int > 0 -> channel count; float -> ratio of the pyramid-neck channels; 0 -> stage disabled.
        self.inward_ref_channels = list(inward_ref_channels) if inward_ref_channels is not None else None
        self.use_SGG = use_SGG
        self.sgg_blk = sgg_blk
        self.sgg_window_size = sgg_window_size
        self.sgg_blk_stage4 = sgg_blk_stage4
        self.dec_blk = dec_blk
        self.squeeze_block = squeeze_block
        self.transformer_block = transformer_block
        self.dual_branch_use_boundary = dual_branch_use_boundary
        self.dual_branch_use_context = dual_branch_use_context
        self.norm = norm
        self.act = act
        self.lat_blk = lat_blk
        self.dec_channels_inter = dec_channels_inter

    @property
    def lateral_channels_in_collection(self):
        return DINO_V3_LATERAL_CHANNELS[self.bb]
