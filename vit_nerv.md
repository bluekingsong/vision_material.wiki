vit_decoder_config = dict(type='ViT4-XL/2', dynamic_channels=nerv_dt_channel, in_channels=nerv_st_channel + nerv_dt_channel, 
                        out_channels=16, qk_norm=True, enable_flash_attn=True, enable_layernorm_kernel=False,
                        kernel_size_list=(4, 4), stride_list=(2, 4), padding_list=(1, 0),
                        from_pretrained='nerv_outputs/001-STViT3-XL-2/epoch173-global_step500000/ema.pt', param_key_prefix='decoder.')             

import os
from copy import deepcopy
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from rotary_embedding_torch import RotaryEmbedding
from timm.models.layers import DropPath
from timm.models.vision_transformer import Mlp
from transformers import PretrainedConfig, PreTrainedModel
from diffusers import AutoencoderKL

from opensora.acceleration.checkpoint import auto_grad_checkpoint
from opensora.acceleration.communications import gather_forward_split_backward, split_forward_gather_backward
from opensora.acceleration.parallel_states import get_sequence_parallel_group
from opensora.models.layers.blocks import (
    Attention,
    CaptionEmbedder,
    MultiHeadCrossAttention,
    PatchEmbed3D,
    PositionEmbedding2D,
    SeqParallelAttention,
    SeqParallelMultiHeadCrossAttention,
    SizeEmbedder,
    T2IFinalLayer,
    TimestepEmbedder,
    approx_gelu,
    get_layernorm,
    t2i_modulate,
)
from opensora.registry import MODELS, build_module
from opensora.utils.ckpt_utils import load_checkpoint
from opensora.models.nerv import Generator3
from opensora.utils.misc import to_torch_dtype

class STViT3Block(nn.Module):
    def __init__(
        self,
        hidden_size,
        num_heads,
        mlp_ratio=4.0,
        drop_path=0.0,
        rope=None,
        qk_norm=False,
        temporal=False,
        enable_flash_attn=False,
        enable_layernorm_kernel=False,
    ):
        super().__init__()
        self.temporal = temporal
        self.hidden_size = hidden_size
        self.enable_flash_attn = enable_flash_attn
        attn_cls = Attention

        self.norm1 = get_layernorm(hidden_size, eps=1e-6, affine=False, use_kernel=enable_layernorm_kernel)
        self.attn = attn_cls(
            hidden_size,
            num_heads=num_heads,
            qkv_bias=True,
            qk_norm=qk_norm,
            rope=rope,
            enable_flash_attn=enable_flash_attn,
        )
        self.norm2 = get_layernorm(hidden_size, eps=1e-6, affine=False, use_kernel=enable_layernorm_kernel)
        self.mlp = Mlp(
            in_features=hidden_size, hidden_features=int(hidden_size * mlp_ratio), act_layer=approx_gelu, drop=0
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.scale_shift_table = nn.Parameter(torch.randn(6, hidden_size) / hidden_size**0.5)

    def forward(
        self,
        x,
        T=None,  # number of frames
        S=None,  # number of pixel patches
    ):
        # prepare modulate parameters
        B, N, C = x.shape
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.scale_shift_table[None].chunk(6, dim=1)

        # modulate (attention)
        x_m = t2i_modulate(self.norm1(x), shift_msa, scale_msa)

        # attention
        if self.temporal:
            x_m = rearrange(x_m, "B (T S) C -> (B S) T C", T=T, S=S)
            x_m = self.attn(x_m)
            x_m = rearrange(x_m, "(B S) T C -> B (T S) C", T=T, S=S)
        else:
            x_m = rearrange(x_m, "B (T S) C -> (B T) S C", T=T, S=S)
            x_m = self.attn(x_m)
            x_m = rearrange(x_m, "(B T) S C -> B (T S) C", T=T, S=S)

        # modulate (attention)
        x_m_s = gate_msa * x_m

        # residual
        x = x + self.drop_path(x_m_s)

        # cross attention

        # modulate (MLP)
        x_m = t2i_modulate(self.norm2(x), shift_mlp, scale_mlp)

        # MLP
        x_m = self.mlp(x_m)

        # modulate (MLP)
        x_m_s = gate_mlp * x_m

        # residual
        x = x + self.drop_path(x_m_s)

        return x


class STViT3Config(PretrainedConfig):
    model_type = "STViT3"

    def __init__(
        self,
        in_channels=4,
        out_channels=240,
        kernel_size_list=((3, 3, 3), (3, 5, 5)),
        stride_list=((2, 2, 2), (2, 5, 5)),
        hidden_size=1152,
        depth=28,
        num_heads=16,
        mlp_ratio=4.0,
        class_dropout_prob=0.1,
        pred_sigma=True,
        drop_path=0.0,
        nerv_st_channel=80,
        qk_norm=True,
        enable_flash_attn=False,
        enable_layernorm_kernel=False,
        only_train_temporal=False,
        decoder_config=None,
        freeze_decoder=False,
        vae_pretrain_path=None,
        freeze_vae=False,
        dtype='fp16',
        **kwargs,
    ):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size_list = kernel_size_list
        self.stride_list = stride_list
        self.hidden_size = hidden_size
        self.depth = depth
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.class_dropout_prob = class_dropout_prob
        self.pred_sigma = pred_sigma
        self.drop_path = drop_path
        self.nerv_st_channel = nerv_st_channel
        self.qk_norm = qk_norm
        self.enable_flash_attn = enable_flash_attn
        self.enable_layernorm_kernel = enable_layernorm_kernel
        self.only_train_temporal = only_train_temporal
        self.decoder_config = decoder_config
        self.freeze_decoder = freeze_decoder
        self.vae_pretrain_path = vae_pretrain_path
        self.freeze_vae = freeze_vae
        self.dtype = dtype
        self.kwargs = kwargs
        super().__init__(**kwargs)

class STViT3(PreTrainedModel):
    config_class = STViT3Config

    def __init__(self, config):
        super().__init__(config)
        if config.decoder_config is not None:
            if config.decoder_config.get('type') is None:
                self.decoder = Generator3(**config.decoder_config)
            else:
                self.decoder = build_module(config.decoder_config, MODELS)
            if config.freeze_decoder:
                for param in self.decoder.parameters():   param.requires_grad = False
        if config.vae_pretrain_path is not None:
            self.vae = AutoencoderKL.from_pretrained(config.vae_pretrain_path, torch_dtype=to_torch_dtype(config.dtype))
            print('[INFO] stvit3.py load vae pretrained, param sign=', sum(torch.sum(x).item() for (name, x) in self.vae.named_parameters()))
            if config.freeze_vae:
                for param in self.vae.parameters():   param.requires_grad = False
        self.pred_sigma = config.pred_sigma
        self.in_channels = config.in_channels
        self.out_channels = config.in_channels * 2 if config.pred_sigma else config.in_channels

        # model size related
        self.depth = config.depth
        self.mlp_ratio = config.mlp_ratio
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads

        # computation related
        self.drop_path = config.drop_path
        self.enable_flash_attn = config.enable_flash_attn
        self.enable_layernorm_kernel = config.enable_layernorm_kernel

        # input size related
        self.pos_embed = PositionEmbedding2D(config.hidden_size)
        self.rope = RotaryEmbedding(dim=self.hidden_size // self.num_heads)

        # embedding
        self.x_embedder = nn.Sequential(nn.Conv3d(config.in_channels, 8*config.in_channels, config.kernel_size_list[0], stride=config.stride_list[0], padding=1), nn.SiLU(), 
                                        nn.Conv3d(8*config.in_channels, config.hidden_size, config.kernel_size_list[1], stride=config.stride_list[1], padding=1), nn.SiLU())

        # spatial blocks
        drop_path = [x.item() for x in torch.linspace(0, self.drop_path, config.depth)]
        self.spatial_blocks = nn.ModuleList(
            [
                STViT3Block(
                    hidden_size=config.hidden_size,
                    num_heads=config.num_heads,
                    mlp_ratio=config.mlp_ratio,
                    drop_path=drop_path[i],
                    qk_norm=config.qk_norm,
                    enable_flash_attn=config.enable_flash_attn,
                    enable_layernorm_kernel=config.enable_layernorm_kernel,
                )
                for i in range(config.depth)
            ]
        )

        # temporal blocks
        drop_path = [x.item() for x in torch.linspace(0, self.drop_path, config.depth)]
        self.temporal_blocks = nn.ModuleList(
            [
                STViT3Block(
                    hidden_size=config.hidden_size,
                    num_heads=config.num_heads,
                    mlp_ratio=config.mlp_ratio,
                    drop_path=drop_path[i],
                    qk_norm=config.qk_norm,
                    enable_flash_attn=config.enable_flash_attn,
                    enable_layernorm_kernel=config.enable_layernorm_kernel,
                    # temporal
                    temporal=True,
                    rope=self.rope.rotate_queries_or_keys,
                )
                for i in range(config.depth)
            ]
        )
        self.final_layer = nn.Conv3d(config.hidden_size, config.out_channels, 1, 1)

        if config.only_train_temporal:
            for param in self.parameters():
                param.requires_grad = False
            for block in self.temporal_blocks:
                for param in block.parameters():
                    param.requires_grad = True

    def forward(self, x, time_indices=None, decoder_bs_multiplier=None, num_frame=None, num_pixel_frame=None, **kwargs):
        B, _, Tx, Hx, Wx = x.size()
        T = Tx//(self.config.stride_list[0][0] * self.config.stride_list[1][0])
        H = Hx//(self.config.stride_list[0][1] * self.config.stride_list[1][1])
        W = Wx//(self.config.stride_list[0][2] * self.config.stride_list[1][2])
        S = H * W
        pos_emb = self.pos_embed(x, H, W)
        # === get x embed ===
        x = self.x_embedder(x)
        
        x = rearrange(x, "B C T H W -> B T (H W) C", H=H, W=W)
        x = x + pos_emb

        x = rearrange(x, "B T S C -> B (T S) C", T=T, S=S)

        # === blocks ===
        for spatial_block, temporal_block in zip(self.spatial_blocks, self.temporal_blocks):
            x = auto_grad_checkpoint(spatial_block, x, T, S)
            x = auto_grad_checkpoint(temporal_block, x, T, S)
        x = rearrange(x, "B (T S) C -> B T C S", T=T, S=S)
        x = rearrange(x, "B T C (H W) -> B C T H W", H=H, W=W)
        x = self.final_layer(x)
        mean = x.mean(dim=[1, 2, 3, 4], keepdim=True)
        std = x.std(dim=[1, 2, 3, 4], keepdim=True)
        nerv_code = rearrange((x - mean)/std, "B C T H W -> B T C H W")
        
        if time_indices is None:    return nerv_code
        nerv_st_code = nerv_code[:, :, 0:self.config.nerv_st_channel, :, :].repeat(decoder_bs_multiplier, 1, 1, 1, 1)
        nerv_dt_code = nerv_code[:, :, self.config.nerv_st_channel:, :, :].repeat(decoder_bs_multiplier, 1, 1, 1, 1)
        pred = self.decoder(time_indices, nerv_st_code, nerv_dt_code, num_frame)[0]
        result_h, result_w = pred.shape[2:4]
        if result_h != Hx or result_w != Wx:
            pred = torch.nn.functional.interpolate(pred, size=(Hx, Wx), mode='bilinear', align_corners=True)
        if self.config.vae_pretrain_path is not None:
            decoder_input = pred 
            if num_pixel_frame is not None:
                decoder_input = rearrange(pred, "(B T) C H W -> B T C H W", B=nerv_code.size(0), T=decoder_bs_multiplier)[:, 0:num_pixel_frame, :, :, :]
                decoder_input = rearrange(decoder_input,  "B T C H W -> (B T) C H W") 
            pixel = self.vae.decode(decoder_input).sample
            pred = (pred, pixel)
        return pred

@MODELS.register_module("STViT3-XL/2")
def STViT3_XL_2(from_pretrained=None, **kwargs):
    force_huggingface = kwargs.pop("force_huggingface", False)
    ignore_shape_mismatch_para = kwargs.pop("ignore_shape_mismatch_para", False)
    freeze_vae = kwargs.get("freeze_vae", True)
    if force_huggingface or from_pretrained is not None and not os.path.exists(from_pretrained):
        model = STViT3.from_pretrained(from_pretrained, **kwargs)
    else:
        config = STViT3Config(depth=28, hidden_size=1152, num_heads=16, **kwargs)
        model = STViT3(config)
        vae_state_dict = deepcopy({ k : model.state_dict()[k] for k in model.state_dict() if k.startswith('vae.') })
        if from_pretrained is not None:
            load_checkpoint(model, from_pretrained, model_name="pytorch_model.bin.index.json", ignore_shape_mismatch_para=ignore_shape_mismatch_para)
        if freeze_vae:   model.load_state_dict(vae_state_dict, strict=False)
    return model
