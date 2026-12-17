# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.
#
# References:
#   https://github.com/facebookresearch/dinov3/blob/main/dinov3/models/vision_transformer.py
#   https://github.com/facebookresearch/dinov3/blob/main/dinov3/utils/utils.py
#   https://github.com/facebookresearch/dinov3/blob/main/dinov3/layers/attention.py
#   https://github.com/facebookresearch/dinov3/blob/main/dinov3/layers/block.py
#   https://github.com/facebookresearch/dinov3/blob/main/dinov3/layers/ffn_layers.py
#   https://github.com/facebookresearch/dinov3/blob/main/dinov3/layers/fp8_linear.py
#   https://github.com/facebookresearch/dinov3/blob/main/dinov3/layers/layer_scale.py
#   https://github.com/facebookresearch/dinov3/blob/main/dinov3/layers/patch_embed.py
#   https://github.com/facebookresearch/dinov3/blob/main/dinov3/layers/rms_norm.py
#   https://github.com/facebookresearch/dinov3/blob/main/dinov3/layers/rope_position_encoding.py

import math
from functools import partial
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union, Callable
from pathlib import Path

import re
import torch
import torch.nn.init
import torch.nn.functional as F
from torch import Tensor, nn
from torch.distributed.fsdp import register_fsdp_forward_method
from torch.distributed.fsdp._fully_shard._fsdp_state import FSDPState
from torch.distributed._composable.fsdp import fully_shard
import numpy as np

from minerva.models.nets.image.dino import (
    get_activation_checkpoint_wrapper,
    wrap_compile_block,
)


def init_weights_vit(module: nn.Module, name: str = ""):
    """
    Initialize ViT layer parameters (Linear, LayerNorm, LayerScale, PatchEmbed, RMSNorm).

    Parameters
    ----------
    module : nn.Module
        Module to initialize.
    name : str, default ""
        Submodule name.
    """
    if isinstance(module, nn.Linear):
        torch.nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
        if hasattr(module, "bias_mask") and module.bias_mask is not None:
            o = module.out_features
            module.bias_mask.fill_(1)
            module.bias_mask[o // 3 : 2 * o // 3].fill_(0)
    if isinstance(module, nn.LayerNorm):
        module.reset_parameters()
    if isinstance(module, LayerScale):
        module.reset_parameters()
    if isinstance(module, PatchEmbed):
        module.reset_parameters()
    if isinstance(module, RMSNorm):
        module.reset_parameters()


class DinoVisionTransformer(nn.Module):
    """
    DINOv3 Vision Transformer (ViT) architecture featuring Rotary Position Embeddings (RoPE),
    optional storage tokens, untied normalization layers, and FP8 support.

    Parameters
    ----------
    img_size : int, default 224
        Input image resolution.
    patch_size : int, default 16
        Patch token resolution.
    in_chans : int, default 3
        Number of input channels.
    pos_embed_rope_base : float, default 100.0
        RoPE base frequency.
    pos_embed_rope_min_period : float, optional
        RoPE minimum period for wavelength parameterization.
    pos_embed_rope_max_period : float, optional
        RoPE maximum period for wavelength parameterization.
    pos_embed_rope_normalize_coords : {"min", "max", "separate"}, default "separate"
        Coordinate normalization method for RoPE.
    pos_embed_rope_shift_coords : float, optional
        Random shift coordinate range during training.
    pos_embed_rope_jitter_coords : float, optional
        Random jitter coordinate factor during training.
    pos_embed_rope_rescale_coords : float, optional
        Random rescale coordinate factor during training.
    pos_embed_rope_dtype : str, default "bf16"
        Data type for RoPE trigonometric computation ("fp32", "fp16", "bf16").
    embed_dim : int, default 768
        Embedding feature dimension.
    depth : int, default 12
        Number of transformer blocks.
    num_heads : int, default 12
        Number of attention heads.
    ffn_ratio : float, default 4.0
        Hidden feature expansion ratio in FFN layers.
    qkv_bias : bool, default True
        Whether QKV projections include bias.
    drop_path_rate : float, default 0.0
        Stochastic depth drop rate.
    layerscale_init : float, optional
        LayerScale initial diagonal value.
    norm_layer : str, default "layernorm"
        Normalization layer type ("layernorm", "layernormbf16", "rmsnorm").
    ffn_layer : str, default "mlp"
        Feed-forward layer type ("mlp", "swiglu", "swiglu32", "swiglu64", "swiglu128").
    ffn_bias : bool, default True
        Whether FFN linear layers include bias.
    proj_bias : bool, default True
        Whether attention projection includes bias.
    n_storage_tokens : int, default 0
        Number of extra storage tokens (registers).
    mask_k_bias : bool, default False
        Whether to mask out key projection bias in self-attention.
    untie_cls_and_patch_norms : bool, default False
        Whether to apply separate normalization layers to CLS/storage tokens vs patch tokens.
    untie_global_and_local_cls_norm : bool, default False
        Whether to apply separate normalization to local crop CLS tokens.
    device : torch.device, optional
        Target device for tensor allocation.
    start_from : Path, optional
        Path to checkpoint to initialize model weights.
    """

    def __init__(
        self,
        *,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        pos_embed_rope_base: float = 100.0,
        pos_embed_rope_min_period: float | None = None,
        pos_embed_rope_max_period: float | None = None,
        pos_embed_rope_normalize_coords: Literal["min", "max", "separate"] = "separate",
        pos_embed_rope_shift_coords: float | None = None,
        pos_embed_rope_jitter_coords: float | None = None,
        pos_embed_rope_rescale_coords: float | None = None,
        pos_embed_rope_dtype: str = "bf16",
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        ffn_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_path_rate: float = 0.0,
        layerscale_init: float | None = None,
        norm_layer: str = "layernorm",
        ffn_layer: str = "mlp",
        ffn_bias: bool = True,
        proj_bias: bool = True,
        n_storage_tokens: int = 0,
        mask_k_bias: bool = False,
        untie_cls_and_patch_norms: bool = False,
        untie_global_and_local_cls_norm: bool = False,
        device: Any | None = None,
        start_from: Path = None,
        **ignored_kwargs,
    ):
        super().__init__()
        # if len(ignored_kwargs) > 0:
        #    logger.warning(f"Ignored kwargs: {ignored_kwargs}")
        del ignored_kwargs

        norm_layer_cls = norm_layer_dict[norm_layer]

        self.num_features = self.embed_dim = (
            embed_dim  # num_features for consistency with other models
        )
        self.n_blocks = depth
        self.num_heads = num_heads
        self.patch_size = patch_size

        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            flatten_embedding=False,
        )

        self.cls_token = nn.Parameter(torch.empty(1, 1, embed_dim, device=device))
        self.n_storage_tokens = n_storage_tokens
        if self.n_storage_tokens > 0:
            self.storage_tokens = nn.Parameter(
                torch.empty(1, n_storage_tokens, embed_dim, device=device)
            )
        # logger.info(f"using base={pos_embed_rope_base} for rope new")
        # logger.info(f"using min_period={pos_embed_rope_min_period} for rope new")
        # logger.info(f"using max_period={pos_embed_rope_max_period} for rope new")
        # logger.info(f"using normalize_coords={pos_embed_rope_normalize_coords} for rope new")
        # logger.info(f"using shift_coords={pos_embed_rope_shift_coords} for rope new")
        # logger.info(f"using rescale_coords={pos_embed_rope_rescale_coords} for rope new")
        # logger.info(f"using jitter_coords={pos_embed_rope_jitter_coords} for rope new")
        # logger.info(f"using dtype={pos_embed_rope_dtype} for rope new")
        self.rope_embed = RopePositionEmbedding(
            embed_dim=embed_dim,
            num_heads=num_heads,
            base=pos_embed_rope_base,
            min_period=pos_embed_rope_min_period,
            max_period=pos_embed_rope_max_period,
            normalize_coords=pos_embed_rope_normalize_coords,
            shift_coords=pos_embed_rope_shift_coords,
            jitter_coords=pos_embed_rope_jitter_coords,
            rescale_coords=pos_embed_rope_rescale_coords,
            dtype=dtype_dict[pos_embed_rope_dtype],
            device=device,
        )
        # logger.info(f"using {ffn_layer} layer as FFN")
        ffn_layer_cls = ffn_layer_dict[ffn_layer]
        ffn_ratio_sequence = [ffn_ratio] * depth
        blocks_list = [
            SelfAttentionBlock(
                dim=embed_dim,
                num_heads=num_heads,
                ffn_ratio=ffn_ratio_sequence[i],
                qkv_bias=qkv_bias,
                proj_bias=proj_bias,
                ffn_bias=ffn_bias,
                drop_path=drop_path_rate,
                norm_layer=norm_layer_cls,
                act_layer=nn.GELU,
                ffn_layer=ffn_layer_cls,
                init_values=layerscale_init,
                mask_k_bias=mask_k_bias,
                device=device,
            )
            for i in range(depth)
        ]

        self.chunked_blocks = False
        self.blocks = nn.ModuleList(blocks_list)

        # This norm is applied to everything, or when untying, to patch and mask tokens.
        self.norm = norm_layer_cls(embed_dim)

        self.untie_cls_and_patch_norms = untie_cls_and_patch_norms
        if untie_cls_and_patch_norms:
            # When untying, this norm is applied to CLS tokens and registers.
            self.cls_norm = norm_layer_cls(embed_dim)
        else:
            self.cls_norm = None

        self.untie_global_and_local_cls_norm = untie_global_and_local_cls_norm
        if untie_global_and_local_cls_norm:
            # When untying, this norm is applied to local CLS tokens and registers.
            # This norm is never used during eval.
            self.local_cls_norm = norm_layer_cls(embed_dim)
        else:
            self.local_cls_norm = None
        self.head = nn.Identity()
        self.mask_token = nn.Parameter(torch.empty(1, embed_dim, device=device))
        self.start_from = start_from

    def init_weights(self):
        """Initialize RoPE embeddings, CLS/storage/mask tokens, and model submodules."""
        self.rope_embed._init_weights()
        nn.init.normal_(self.cls_token, std=0.02)
        if self.n_storage_tokens > 0:
            nn.init.normal_(self.storage_tokens, std=0.02)
        nn.init.zeros_(self.mask_token)
        named_apply(init_weights_vit, self)
        if self.start_from is not None:
            ckpt = torch.load(self.start_from, map_location="cpu", weights_only=True)
            self.load_state_dict(ckpt, assign=True)

    def prepare_tokens_with_masks(
        self, x: Tensor, masks: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tuple[int, int]]:
        """
        Prepare input tokens by applying patch embedding, mask tokens, and prefixing CLS/storage tokens.

        Parameters
        ----------
        x : torch.Tensor
            Input image tensor of shape `(B, C, H, W)`.
        masks : torch.Tensor, optional
            Boolean mask tensor of shape `(B, num_patches)`.

        Returns
        -------
        tuple of (torch.Tensor, tuple of (int, int))
            Prepared token sequence and spatial grid dimensions `(H_patches, W_patches)`.
        """
        x = self.patch_embed(x)
        B, H, W, _ = x.shape
        x = x.flatten(1, 2)

        if masks is not None:
            x = torch.where(
                masks.unsqueeze(-1), self.mask_token.to(x.dtype).unsqueeze(0), x
            )
            cls_token = self.cls_token
        else:
            cls_token = self.cls_token + 0 * self.mask_token
        if self.n_storage_tokens > 0:
            storage_tokens = self.storage_tokens
        else:
            storage_tokens = torch.empty(
                1,
                0,
                cls_token.shape[-1],
                dtype=cls_token.dtype,
                device=cls_token.device,
            )

        x = torch.cat(
            [
                cls_token.expand(B, -1, -1),
                storage_tokens.expand(B, -1, -1),
                x,
            ],
            dim=1,
        )

        return x, (H, W)

    def forward_features_list(
        self, x_list: List[Tensor], masks_list: List[Tensor]
    ) -> List[Dict[str, Tensor]]:
        """
        Execute transformer forward pass on list of crops with RoPE and optional untied normalization.

        Parameters
        ----------
        x_list : list of torch.Tensor
            List of image crops.
        masks_list : list of torch.Tensor
            List of mask tensors.

        Returns
        -------
        list of dict
            List of feature dictionaries per crop.
        """
        x = []
        rope = []
        for t_x, t_masks in zip(x_list, masks_list):
            t2_x, hw_tuple = self.prepare_tokens_with_masks(t_x, t_masks)
            x.append(t2_x)
            rope.append(hw_tuple)
        for _, blk in enumerate(self.blocks):
            if self.rope_embed is not None:
                rope_sincos = [self.rope_embed(H=H, W=W) for H, W in rope]
            else:
                rope_sincos = [None for r in rope]
            x = blk(x, rope_sincos)
        all_x = x
        output = []
        for idx, (x, masks) in enumerate(zip(all_x, masks_list)):
            if self.untie_cls_and_patch_norms or self.untie_global_and_local_cls_norm:
                if self.untie_global_and_local_cls_norm and self.training and idx == 1:
                    # Assume second entry of list corresponds to local crops.
                    # We only ever apply this during training.
                    x_norm_cls_reg = self.local_cls_norm(
                        x[:, : self.n_storage_tokens + 1]
                    )
                elif self.untie_cls_and_patch_norms:
                    x_norm_cls_reg = self.cls_norm(x[:, : self.n_storage_tokens + 1])
                else:
                    x_norm_cls_reg = self.norm(x[:, : self.n_storage_tokens + 1])
                x_norm_patch = self.norm(x[:, self.n_storage_tokens + 1 :])
            else:
                x_norm = self.norm(x)
                x_norm_cls_reg = x_norm[:, : self.n_storage_tokens + 1]
                x_norm_patch = x_norm[:, self.n_storage_tokens + 1 :]
            output.append(
                {
                    "x_norm_clstoken": x_norm_cls_reg[:, 0],
                    "x_storage_tokens": x_norm_cls_reg[:, 1:],
                    "x_norm_patchtokens": x_norm_patch,
                    "x_prenorm": x,
                    "masks": masks,
                }
            )
        return output

    def forward_features(
        self, x: Tensor | List[Tensor], masks: Optional[Tensor] = None
    ) -> List[Dict[str, Tensor]]:
        """
        Extract token features from a single image tensor or list of crops.

        Parameters
        ----------
        x : torch.Tensor or list of torch.Tensor
            Input images.
        masks : torch.Tensor, optional
            Boolean mask tensor.

        Returns
        -------
        dict or list of dict
            Token representations.
        """
        if isinstance(x, torch.Tensor):
            return self.forward_features_list([x], [masks])[0]
        else:
            return self.forward_features_list(x, masks)

    def _get_intermediate_layers_not_chunked(
        self, x: Tensor, n: int = 1
    ) -> List[Tensor]:
        x, (H, W) = self.prepare_tokens_with_masks(x)
        # If n is an int, take the n last blocks. If it's a list, take them
        output, total_block_len = [], len(self.blocks)
        blocks_to_take = (
            range(total_block_len - n, total_block_len) if isinstance(n, int) else n
        )
        for i, blk in enumerate(self.blocks):
            if self.rope_embed is not None:
                rope_sincos = self.rope_embed(H=H, W=W)
            else:
                rope_sincos = None
            x = blk(x, rope_sincos)
            if i in blocks_to_take:
                output.append(x)
        assert len(output) == len(
            blocks_to_take
        ), f"only {len(output)} / {len(blocks_to_take)} blocks found"
        return output

    def get_intermediate_layers(
        self,
        x: torch.Tensor,
        *,
        n: Union[int, Sequence] = 1,  # Layers or n last layers to take
        reshape: bool = False,
        return_class_token: bool = False,
        return_extra_tokens: bool = False,
        norm: bool = True,
    ) -> Tuple[Union[torch.Tensor, Tuple[torch.Tensor, ...]]]:
        """
        Extract intermediate transformer block representations.

        Parameters
        ----------
        x : torch.Tensor
            Input image tensor.
        n : int or sequence of int, default 1
            Block layers to return.
        reshape : bool, default False
            Whether to reshape patch tokens to `(B, H_p, W_p, D)`.
        return_class_token : bool, default False
            Whether to return CLS tokens.
        return_extra_tokens : bool, default False
            Whether to return extra storage tokens.
        norm : bool, default True
            Whether to normalize intermediate representations.

        Returns
        -------
        tuple
            Intermediate features.
        """
        outputs = self._get_intermediate_layers_not_chunked(x, n)
        if norm:
            outputs_normed = []
            for out in outputs:
                if self.untie_cls_and_patch_norms:
                    x_norm_cls_reg = self.cls_norm(out[:, : self.n_storage_tokens + 1])
                    x_norm_patch = self.norm(out[:, self.n_storage_tokens + 1 :])
                    outputs_normed.append(
                        torch.cat((x_norm_cls_reg, x_norm_patch), dim=1)
                    )
                else:
                    outputs_normed.append(self.norm(out))
            outputs = outputs_normed
        class_tokens = [out[:, 0] for out in outputs]
        extra_tokens = [out[:, 1 : self.n_storage_tokens + 1] for out in outputs]
        outputs = [out[:, self.n_storage_tokens + 1 :] for out in outputs]
        if reshape:
            B, _, h, w = x.shape
            outputs = [
                out.reshape(B, h // self.patch_size, w // self.patch_size, -1)
                .permute(0, 3, 1, 2)
                .contiguous()
                for out in outputs
            ]
        if not return_class_token and not return_extra_tokens:
            return tuple(outputs)
        elif return_class_token and not return_extra_tokens:
            return tuple(zip(outputs, class_tokens))
        elif not return_class_token and return_extra_tokens:
            return tuple(zip(outputs, extra_tokens))
        elif return_class_token and return_extra_tokens:
            return tuple(zip(outputs, class_tokens, extra_tokens))

    def forward(
        self, *args, is_training: bool = False, **kwargs
    ) -> List[Dict[str, Tensor]] | Tensor:
        """Forward pass returning training feature dictionary or evaluated CLS token."""
        ret = self.forward_features(*args, **kwargs)
        if is_training:
            return ret
        else:
            return self.head(ret["x_norm_clstoken"])

    def activation_checkpoint(self, checkpointing_full: bool = False):
        """Apply activation checkpointing to transformer blocks."""
        _checkpointing_wrapper = get_activation_checkpoint_wrapper(checkpointing_full)
        for block_id, b in enumerate(self.blocks):
            self.blocks[block_id] = _checkpointing_wrapper(b)

    def compile(self, use_cuda_graphs: bool = False):
        """Compile transformer blocks with torch.compile."""
        assert isinstance(self.blocks, nn.ModuleList)
        for block_id, block in enumerate(self.blocks):
            self.blocks[block_id] = wrap_compile_block(
                block, use_cuda_graphs, is_backbone_block=True
            )

    def fsdp(self, fsdp_config: Dict[str, Any]):
        """Wrap transformer blocks with FSDP."""
        # Backbone - FSDP every block
        blocks = self.blocks
        assert isinstance(blocks, nn.ModuleList)
        for block_id, block in enumerate(blocks):
            block_reshard: int | bool = True
            blocks[block_id] = fully_shard(
                block, **fsdp_config, reshard_after_forward=block_reshard
            )
        prev_block: FSDPState
        next_block: FSDPState
        for prev_block, next_block in zip(blocks, blocks[1:]):
            prev_block.set_modules_to_forward_prefetch([next_block])
            next_block.set_modules_to_backward_prefetch([prev_block])
        fully_shard(self, **fsdp_config, reshard_after_forward=True)
        register_fsdp_forward_method(self, "get_intermediate_layers")


def vit_small(patch_size=16, **kwargs):
    """Construct DINOv3 ViT-Small model (embed_dim=384, depth=12, num_heads=6)."""
    depth = kwargs.pop("depth", 12)
    model = DinoVisionTransformer(
        patch_size=patch_size,
        embed_dim=384,
        depth=depth,
        num_heads=6,
        ffn_ratio=4,
        **kwargs,
    )
    return model


def vit_base(patch_size=16, **kwargs):
    """Construct DINOv3 ViT-Base model (embed_dim=768, depth=12, num_heads=12)."""
    depth = kwargs.pop("depth", 12)
    model = DinoVisionTransformer(
        patch_size=patch_size,
        embed_dim=768,
        depth=depth,
        num_heads=12,
        ffn_ratio=4,
        **kwargs,
    )
    return model


def vit_large(patch_size=16, **kwargs):
    """Construct DINOv3 ViT-Large model (embed_dim=1024, depth=24, num_heads=16)."""
    depth = kwargs.pop("depth", 24)
    model = DinoVisionTransformer(
        patch_size=patch_size,
        embed_dim=1024,
        depth=depth,
        num_heads=16,
        ffn_ratio=4,
        **kwargs,
    )
    return model


def vit_so400m(patch_size=16, **kwargs):
    """Construct DINOv3 ViT-SO400M model (embed_dim=1152, depth=27, num_heads=18)."""
    depth = kwargs.pop("depth", 27)
    model = DinoVisionTransformer(
        patch_size=patch_size,
        embed_dim=1152,
        depth=depth,
        num_heads=18,
        ffn_ratio=3.777777778,
        **kwargs,
    )
    return model


def vit_huge2(patch_size=16, **kwargs):
    """Construct DINOv3 ViT-Huge model (embed_dim=1280, depth=32, num_heads=20)."""
    depth = kwargs.pop("depth", 32)
    model = DinoVisionTransformer(
        patch_size=patch_size,
        embed_dim=1280,
        depth=depth,
        num_heads=20,
        ffn_ratio=4,
        **kwargs,
    )
    return model


def vit_giant2(patch_size=16, **kwargs):
    """Construct DINOv3 ViT-Giant model (embed_dim=1536, depth=40, num_heads=24)."""
    depth = kwargs.pop("depth", 40)
    model = DinoVisionTransformer(
        patch_size=patch_size,
        embed_dim=1536,
        depth=depth,
        num_heads=24,
        ffn_ratio=4,
        **kwargs,
    )
    return model


def vit_7b(patch_size=16, **kwargs):
    """Construct DINOv3 ViT-7B model (embed_dim=4096, depth=40, num_heads=32)."""
    depth = kwargs.pop("depth", 40)
    model = DinoVisionTransformer(
        patch_size=patch_size,
        embed_dim=4096,
        depth=depth,
        num_heads=32,
        ffn_ratio=3,
        **kwargs,
    )
    return model


# Layers utils
def cat_keep_shapes(x_list: List[Tensor]) -> Tuple[Tensor, List[Tuple[int]], List[int]]:
    """
    Concatenate a list of multi-dimensional tensors along token dimensions while tracking original shapes.

    Parameters
    ----------
    x_list : list of torch.Tensor
        List of tensors to flatten and concatenate.

    Returns
    -------
    tuple of (torch.Tensor, list of tuple, list of int)
        Flattened combined tensor, list of original tensor shapes, and list of token counts.
    """
    shapes = [x.shape for x in x_list]
    num_tokens = [x.select(dim=-1, index=0).numel() for x in x_list]
    flattened = torch.cat([x.flatten(0, -2) for x in x_list])
    return flattened, shapes, num_tokens


def uncat_with_shapes(
    flattened: Tensor, shapes: List[Tuple[int]], num_tokens: List[int]
) -> List[Tensor]:
    """
    Split and unflatten a concatenated tensor back into original list structure and shapes.

    Parameters
    ----------
    flattened : torch.Tensor
        Combined flattened tensor.
    shapes : list of tuple
        Original tensor shapes.
    num_tokens : list of int
        Number of tokens per tensor chunk.

    Returns
    -------
    list of torch.Tensor
        List of reshaped tensors.
    """
    outputs_splitted = torch.split_with_sizes(flattened, num_tokens, dim=0)
    shapes_adjusted = [
        shape[:-1] + torch.Size([flattened.shape[-1]]) for shape in shapes
    ]
    outputs_reshaped = [
        o.reshape(shape) for o, shape in zip(outputs_splitted, shapes_adjusted)
    ]
    return outputs_reshaped


def named_apply(
    fn: Callable,
    module: nn.Module,
    name: str = "",
    depth_first: bool = True,
    include_root: bool = False,
) -> nn.Module:
    """
    Apply function recursively to named submodules.

    Parameters
    ----------
    fn : callable
        Function to execute on each module.
    module : nn.Module
        Root module.
    name : str, default ""
        Prefix name for submodules.
    depth_first : bool, default True
        Whether to recurse depth-first.
    include_root : bool, default False
        Whether to apply to root module.

    Returns
    -------
    nn.Module
        Modified root module.
    """
    if not depth_first and include_root:
        fn(module=module, name=name)
    for child_name, child_module in module.named_children():
        child_name = ".".join((name, child_name)) if name else child_name
        named_apply(
            fn=fn,
            module=child_module,
            name=child_name,
            depth_first=depth_first,
            include_root=True,
        )
    if depth_first and include_root:
        fn(module=module, name=name)
    return module


def named_replace(
    fn: Callable,
    module: nn.Module,
    name: str = "",
    depth_first: bool = True,
    include_root: bool = False,
) -> nn.Module:
    """
    Recursively replace submodules by executing transformation function `fn`.

    Parameters
    ----------
    fn : callable
        Replacement function returning new module.
    module : nn.Module
        Root module.
    name : str, default ""
        Module name prefix.
    depth_first : bool, default True
        Whether to recurse depth-first.
    include_root : bool, default False
        Whether to apply transformation to root module.

    Returns
    -------
    nn.Module
        Root module with transformed submodules.
    """
    if not depth_first and include_root:
        module = fn(module=module, name=name)
    for child_name_o, child_module in list(module.named_children()):
        child_name = ".".join((name, child_name_o)) if name else child_name_o
        new_child = named_replace(
            fn=fn,
            module=child_module,
            name=child_name,
            depth_first=depth_first,
            include_root=True,
        )
        setattr(module, child_name_o, new_child)

    if depth_first and include_root:
        module = fn(module=module, name=name)
    return module


# layers.ffn_layers
class ListForwardMixin(object):
    """Mixin class providing efficient list-of-tensors batched forward execution."""

    def forward(self, x: Tensor):
        """Standard tensor forward pass."""
        raise NotImplementedError

    def forward_list(self, x_list: List[Tensor]) -> List[Tensor]:
        """Flatten list of tensors, execute forward pass, and reconstruct shapes."""
        x_flat, shapes, num_tokens = cat_keep_shapes(x_list)
        x_flat = self.forward(x_flat)
        return uncat_with_shapes(x_flat, shapes, num_tokens)


class Mlp(nn.Module, ListForwardMixin):
    """
    Multi-Layer Perceptron (MLP) block supporting standard and list-based forward passes.

    Parameters
    ----------
    in_features : int
        Input feature dimension.
    hidden_features : int, optional
        Hidden feature dimension.
    out_features : int, optional
        Output feature dimension.
    act_layer : callable, default nn.GELU
        Activation constructor.
    drop : float, default 0.0
        Dropout probability.
    bias : bool, default True
        Whether linear projections include bias.
    device : torch.device, optional
        Target device for tensor allocation.
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        drop: float = 0.0,
        bias: bool = True,
        device=None,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias, device=device)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias, device=device)
        self.drop = nn.Dropout(drop)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass through MLP."""
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class SwiGLUFFN(nn.Module, ListForwardMixin):
    """
    SwiGLU feed-forward network with channel dimension alignment for FP8 efficiency.

    Parameters
    ----------
    in_features : int
        Input feature dimension.
    hidden_features : int, optional
        Target hidden feature dimension.
    out_features : int, optional
        Output feature dimension.
    act_layer : callable, optional
        Activation function.
    drop : float, default 0.0
        Dropout rate.
    bias : bool, default True
        Whether linear projections include bias.
    align_to : int, default 8
        Alignment factor for hidden dimension rounding.
    device : torch.device, optional
        Target allocation device.
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: Optional[Callable[..., nn.Module]] = None,
        drop: float = 0.0,
        bias: bool = True,
        align_to: int = 8,
        device=None,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        d = int(hidden_features * 2 / 3)
        swiglu_hidden_features = d + (-d % align_to)
        self.w1 = nn.Linear(
            in_features, swiglu_hidden_features, bias=bias, device=device
        )
        self.w2 = nn.Linear(
            in_features, swiglu_hidden_features, bias=bias, device=device
        )
        self.w3 = nn.Linear(
            swiglu_hidden_features, out_features, bias=bias, device=device
        )

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass through SwiGLU FFN."""
        x1 = self.w1(x)
        x2 = self.w2(x)
        hidden = F.silu(x1) * x2
        return self.w3(hidden)


# layers.attentions
# RoPE-related functions:
def rope_rotate_half(x: Tensor) -> Tensor:
    """
    Rotate the halves of the last dimension for Rotary Position Embedding (RoPE).

    Parameters
    ----------
    x : torch.Tensor
        Input feature tensor.

    Returns
    -------
    torch.Tensor
        Tensor with rotated half-channels `[-x2, x1]`.
    """
    # x:   [ x0  x1  x2  x3  x4  x5]
    # out: [-x3 -x4 -x5  x0  x1  x2]
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def rope_apply(x: Tensor, sin: Tensor, cos: Tensor) -> Tensor:
    """
    Apply Rotary Position Embedding (RoPE) rotation to input tensor.

    Parameters
    ----------
    x : torch.Tensor
        Input query or key tensor.
    sin : torch.Tensor
        Sine trigonometric components.
    cos : torch.Tensor
        Cosine trigonometric components.

    Returns
    -------
    torch.Tensor
        Position-embedded tensor.
    """
    # x:   [..., D], eg [x0,     x1,   x2,   x3,   x4,   x5]
    # sin: [..., D], eg [sin0, sin1, sin2, sin0, sin1, sin2]
    # cos: [..., D], eg [cos0, cos1, cos2, cos0, cos1, cos2]
    return (x * cos) + (rope_rotate_half(x) * sin)


class LinearKMaskedBias(nn.Linear):
    """Linear layer with masked key projection bias for selective attention bias."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        o = self.out_features
        assert o % 3 == 0
        if self.bias is not None:
            self.register_buffer(
                "bias_mask", torch.full_like(self.bias, fill_value=math.nan)
            )

    def forward(self, input: Tensor) -> Tensor:
        """Forward pass with masked key bias applied."""
        masked_bias = (
            self.bias * self.bias_mask.to(self.bias.dtype)
            if self.bias is not None
            else None
        )
        return F.linear(input, self.weight, masked_bias)


class SelfAttention(nn.Module):
    """
    Multi-Head Self-Attention with Rotary Position Embedding (RoPE) and list forward support.

    Parameters
    ----------
    dim : int
        Input and output feature dimension.
    num_heads : int, default 8
        Number of attention heads.
    qkv_bias : bool, default False
        Whether QKV linear projections include bias.
    proj_bias : bool, default True
        Whether output projection includes bias.
    attn_drop : float, default 0.0
        Attention dropout rate.
    proj_drop : float, default 0.0
        Output projection dropout rate.
    mask_k_bias : bool, default False
        Whether to mask key projection bias.
    device : torch.device, optional
        Target allocation device.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        mask_k_bias: bool = False,
        device=None,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        linear_class = LinearKMaskedBias if mask_k_bias else nn.Linear
        self.qkv = linear_class(dim, dim * 3, bias=qkv_bias, device=device)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias, device=device)
        self.proj_drop = nn.Dropout(proj_drop)

    def apply_rope(
        self, q: Tensor, k: Tensor, rope: Tensor | Tuple[Tensor, Tensor]
    ) -> Tuple[Tensor, Tensor]:
        """Apply RoPE rotation to query and key tensors."""
        # All operations will use the dtype of rope, the output is cast back to the dtype of q and k
        q_dtype = q.dtype
        k_dtype = k.dtype
        sin, cos = rope
        rope_dtype = sin.dtype
        q = q.to(dtype=rope_dtype)
        k = k.to(dtype=rope_dtype)
        N = q.shape[-2]
        prefix = N - sin.shape[-2]
        assert prefix >= 0
        q_prefix = q[:, :, :prefix, :]
        q = rope_apply(q[:, :, prefix:, :], sin, cos)  # [B, head, hw, D//head]
        q = torch.cat((q_prefix, q), dim=-2)  # [B, head, N, D//head]
        k_prefix = k[:, :, :prefix, :]
        k = rope_apply(k[:, :, prefix:, :], sin, cos)  # [B, head, hw, D//head]
        k = torch.cat((k_prefix, k), dim=-2)  # [B, head, N, D//head]
        q = q.to(dtype=q_dtype)
        k = k.to(dtype=k_dtype)
        return q, k

    def forward(self, x: Tensor, attn_bias=None, rope: Tensor = None) -> Tensor:
        """Execute self-attention on a single tensor."""
        qkv = self.qkv(x)
        attn_v = self.compute_attention(qkv=qkv, attn_bias=attn_bias, rope=rope)
        x = self.proj(attn_v)
        x = self.proj_drop(x)
        return x

    def forward_list(
        self, x_list: List[Tensor], attn_bias=None, rope_list=None
    ) -> List[Tensor]:
        """Execute self-attention on a list of crop tensors with fused linear layers."""
        assert len(x_list) == len(rope_list)  # should be enforced by the Block
        x_flat, shapes, num_tokens = cat_keep_shapes(x_list)
        qkv_flat = self.qkv(x_flat)
        qkv_list = uncat_with_shapes(qkv_flat, shapes, num_tokens)
        att_out = []
        for _, (qkv, _, rope) in enumerate(zip(qkv_list, shapes, rope_list)):
            att_out.append(self.compute_attention(qkv, attn_bias=attn_bias, rope=rope))
        x_flat, shapes, num_tokens = cat_keep_shapes(att_out)
        x_flat = self.proj(x_flat)
        return uncat_with_shapes(x_flat, shapes, num_tokens)

    def compute_attention(self, qkv: Tensor, attn_bias=None, rope=None) -> Tensor:
        """Compute scaled dot product attention with optional RoPE."""
        assert attn_bias is None
        B, N, _ = qkv.shape
        C = self.qkv.in_features

        qkv = qkv.reshape(B, N, 3, self.num_heads, C // self.num_heads)
        q, k, v = torch.unbind(qkv, 2)
        q, k, v = [t.transpose(1, 2) for t in [q, k, v]]
        if rope is not None:
            q, k = self.apply_rope(q, k, rope)
        x = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        x = x.transpose(1, 2)
        return x.reshape([B, N, C])


class CausalSelfAttention(nn.Module):
    """
    Causal multi-head self-attention module.

    Parameters
    ----------
    dim : int
        Feature dimension.
    num_heads : int, default 8
        Number of attention heads.
    qkv_bias : bool, default False
        Whether QKV projections include bias.
    proj_bias : bool, default True
        Whether output projection includes bias.
    attn_drop : float, default 0.0
        Attention dropout rate.
    proj_drop : float, default 0.0
        Output projection dropout rate.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)

    def init_weights(
        self,
        init_attn_std: float | None = None,
        init_proj_std: float | None = None,
        factor: float = 1.0,
    ) -> None:
        """Initialize attention weights with normal distributions."""
        init_attn_std = init_attn_std or (self.dim**-0.5)
        init_proj_std = init_proj_std or init_attn_std * factor
        nn.init.normal_(self.qkv.weight, std=init_attn_std)
        nn.init.normal_(self.proj.weight, std=init_proj_std)
        if self.qkv.bias is not None:
            nn.init.zeros_(self.qkv.bias)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

    def forward(self, x: Tensor, is_causal: bool = True) -> Tensor:
        """Forward pass with causal mask."""
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        q, k, v = torch.unbind(qkv, 2)
        q, k, v = [t.transpose(1, 2) for t in [q, k, v]]
        x = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.attn_drop if self.training else 0,
            is_causal=is_causal,
        )
        x = x.transpose(1, 2).contiguous().view(B, N, C)
        x = self.proj_drop(self.proj(x))
        return x


# layers.block

torch._dynamo.config.automatic_dynamic_shapes = False
torch._dynamo.config.accumulated_cache_size_limit = 1024


class SelfAttentionBlock(nn.Module):
    """
    Self-Attention transformer block supporting RoPE, LayerScale, stochastic depth, and list forward operations.

    Parameters
    ----------
    dim : int
        Feature dimension.
    num_heads : int
        Number of attention heads.
    ffn_ratio : float, default 4.0
        FFN expansion ratio.
    qkv_bias : bool, default False
        Whether QKV projections include bias.
    proj_bias : bool, default True
        Whether attention projection includes bias.
    ffn_bias : bool, default True
        Whether FFN projections include bias.
    drop : float, default 0.0
        Dropout probability.
    attn_drop : float, default 0.0
        Attention dropout rate.
    init_values : float, optional
        LayerScale initialization value.
    drop_path : float, default 0.0
        Stochastic depth drop rate.
    act_layer : callable, default nn.GELU
        Activation constructor.
    norm_layer : callable, default nn.LayerNorm
        Normalization constructor.
    attn_class : callable, default SelfAttention
        Self-attention constructor.
    ffn_layer : callable, default Mlp
        FFN constructor.
    mask_k_bias : bool, default False
        Whether to mask key projection bias.
    device : torch.device, optional
        Target allocation device.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_ratio: float = 4.0,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        ffn_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        init_values=None,
        drop_path: float = 0.0,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        norm_layer: Callable[..., nn.Module] = nn.LayerNorm,
        attn_class: Callable[..., nn.Module] = SelfAttention,
        ffn_layer: Callable[..., nn.Module] = Mlp,
        mask_k_bias: bool = False,
        device=None,
    ) -> None:
        super().__init__()
        # print(f"biases: qkv: {qkv_bias}, proj: {proj_bias}, ffn: {ffn_bias}")
        self.norm1 = norm_layer(dim)
        self.attn = attn_class(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
            mask_k_bias=mask_k_bias,
            device=device,
        )
        self.ls1 = (
            LayerScale(dim, init_values=init_values, device=device)
            if init_values
            else nn.Identity()
        )

        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * ffn_ratio)
        self.mlp = ffn_layer(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
            bias=ffn_bias,
            device=device,
        )
        self.ls2 = (
            LayerScale(dim, init_values=init_values, device=device)
            if init_values
            else nn.Identity()
        )

        self.sample_drop_ratio = drop_path

    @staticmethod
    def _maybe_index_rope(
        rope: tuple[Tensor, Tensor] | None, indices: Tensor
    ) -> tuple[Tensor, Tensor] | None:
        if rope is None:
            return None

        sin, cos = rope
        assert sin.ndim == cos.ndim
        if sin.ndim == 4:
            # If the rope embedding has a batch dimension (is different for each batch element), index into it
            return sin[indices], cos[indices]  # [batch, heads, patches, embed_dim]
        else:
            # No batch dimension, do not index
            return sin, cos  # [heads, patches, embed_dim] or [patches, embed_dim]

    def _forward(self, x: Tensor, rope=None) -> Tensor:
        """
        This is the reference implementation for a single tensor, matching what is done below for a list.
        We call the list op on [x] instead of this function.
        """
        b, _, _ = x.shape
        sample_subset_size = max(int(b * (1 - self.sample_drop_ratio)), 1)
        residual_scale_factor = b / sample_subset_size

        if self.training and self.sample_drop_ratio > 0.0:
            indices_1 = (torch.randperm(b, device=x.device))[:sample_subset_size]

            x_subset_1 = x[indices_1]
            rope_subset = self._maybe_index_rope(rope, indices_1)
            residual_1 = self.attn(self.norm1(x_subset_1), rope=rope_subset)

            x_attn = torch.index_add(
                x,
                dim=0,
                source=self.ls1(residual_1),
                index=indices_1,
                alpha=residual_scale_factor,
            )

            indices_2 = (torch.randperm(b, device=x.device))[:sample_subset_size]

            x_subset_2 = x_attn[indices_2]
            residual_2 = self.mlp(self.norm2(x_subset_2))

            x_ffn = torch.index_add(
                x_attn,
                dim=0,
                source=self.ls2(residual_2),
                index=indices_2,
                alpha=residual_scale_factor,
            )
        else:
            x_attn = x + self.ls1(self.attn(self.norm1(x), rope=rope))
            x_ffn = x_attn + self.ls2(self.mlp(self.norm2(x_attn)))

        return x_ffn

    def _forward_list(self, x_list: List[Tensor], rope_list=None) -> List[Tensor]:
        """
        This list operator concatenates the tokens from the list of inputs together to save
        on the elementwise operations. Torch-compile memory-planning allows hiding the overhead
        related to concat ops.
        """
        b_list = [x.shape[0] for x in x_list]
        sample_subset_sizes = [
            max(int(b * (1 - self.sample_drop_ratio)), 1) for b in b_list
        ]
        residual_scale_factors = [
            b / sample_subset_size
            for b, sample_subset_size in zip(b_list, sample_subset_sizes)
        ]

        if self.training and self.sample_drop_ratio > 0.0:
            indices_1_list = [
                (torch.randperm(b, device=x.device))[:sample_subset_size]
                for x, b, sample_subset_size in zip(x_list, b_list, sample_subset_sizes)
            ]
            x_subset_1_list = [
                x[indices_1] for x, indices_1 in zip(x_list, indices_1_list)
            ]

            if rope_list is not None:
                rope_subset_list = [
                    self._maybe_index_rope(rope, indices_1)
                    for rope, indices_1 in zip(rope_list, indices_1_list)
                ]
            else:
                rope_subset_list = rope_list

            flattened, shapes, num_tokens = cat_keep_shapes(x_subset_1_list)
            norm1 = uncat_with_shapes(self.norm1(flattened), shapes, num_tokens)
            residual_1_list = self.attn.forward_list(norm1, rope_list=rope_subset_list)

            x_attn_list = [
                torch.index_add(
                    x,
                    dim=0,
                    source=self.ls1(residual_1),
                    index=indices_1,
                    alpha=residual_scale_factor,
                )
                for x, residual_1, indices_1, residual_scale_factor in zip(
                    x_list, residual_1_list, indices_1_list, residual_scale_factors
                )
            ]

            indices_2_list = [
                (torch.randperm(b, device=x.device))[:sample_subset_size]
                for x, b, sample_subset_size in zip(x_list, b_list, sample_subset_sizes)
            ]
            x_subset_2_list = [
                x[indices_2] for x, indices_2 in zip(x_attn_list, indices_2_list)
            ]
            flattened, shapes, num_tokens = cat_keep_shapes(x_subset_2_list)
            norm2_flat = self.norm2(flattened)
            norm2_list = uncat_with_shapes(norm2_flat, shapes, num_tokens)

            residual_2_list = self.mlp.forward_list(norm2_list)

            x_ffn = [
                torch.index_add(
                    x_attn,
                    dim=0,
                    source=self.ls2(residual_2),
                    index=indices_2,
                    alpha=residual_scale_factor,
                )
                for x_attn, residual_2, indices_2, residual_scale_factor in zip(
                    x_attn_list, residual_2_list, indices_2_list, residual_scale_factors
                )
            ]
        else:
            x_out = []
            for x, rope in zip(x_list, rope_list):
                x_attn = x + self.ls1(self.attn(self.norm1(x), rope=rope))
                x_ffn = x_attn + self.ls2(self.mlp(self.norm2(x_attn)))
                x_out.append(x_ffn)
            x_ffn = x_out

        return x_ffn

    def forward(
        self, x_or_x_list: Union[Tensor, List[Tensor]], rope_or_rope_list=None
    ) -> Union[Tensor, List[Tensor]]:
        """Forward pass supporting a single tensor or list of crop tensors with RoPE."""
        if isinstance(x_or_x_list, Tensor):
            # for reference:
            # return self._forward(x_or_x_list, rope=rope_or_rope_list)
            # in order to match implementations we call the list op:
            return self._forward_list([x_or_x_list], rope_list=[rope_or_rope_list])[0]
        elif isinstance(x_or_x_list, list):
            if rope_or_rope_list is None:
                rope_or_rope_list = [None for x in x_or_x_list]
            # return [self._forward(x, rope=rope) for x, rope in zip(x_or_x_list, rope_or_rope_list)]
            return self._forward_list(x_or_x_list, rope_list=rope_or_rope_list)
        else:
            raise AssertionError


class CausalSelfAttentionBlock(nn.Module):
    """
    Causal self-attention transformer block with LayerScale and MLP feed-forward network.

    Parameters
    ----------
    dim : int
        Embedding dimension.
    num_heads : int
        Number of attention heads.
    ffn_ratio : float, default 4.0
        FFN hidden dimension multiplier.
    ls_init_value : float, optional
        LayerScale initial scaling value.
    is_causal : bool, default True
        Whether to enforce causal attention masking.
    act_layer : callable, default nn.GELU
        Activation constructor.
    norm_layer : callable, default nn.LayerNorm
        Normalization constructor.
    dropout_prob : float, default 0.0
        Dropout probability.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_ratio: float = 4.0,
        ls_init_value: Optional[float] = None,
        is_causal: bool = True,
        act_layer: Callable = nn.GELU,
        norm_layer: Callable = nn.LayerNorm,
        dropout_prob: float = 0.0,
    ):
        super().__init__()

        self.dim = dim
        self.is_causal = is_causal
        self.ls1 = (
            LayerScale(dim, init_values=ls_init_value)
            if ls_init_value
            else nn.Identity()
        )
        self.attention_norm = norm_layer(dim)
        self.attention = CausalSelfAttention(
            dim, num_heads, attn_drop=dropout_prob, proj_drop=dropout_prob
        )

        self.ffn_norm = norm_layer(dim)
        ffn_hidden_dim = int(dim * ffn_ratio)
        self.feed_forward = Mlp(
            in_features=dim,
            hidden_features=ffn_hidden_dim,
            drop=dropout_prob,
            act_layer=act_layer,
        )

        self.ls2 = (
            LayerScale(dim, init_values=ls_init_value)
            if ls_init_value
            else nn.Identity()
        )

    def init_weights(
        self,
        init_attn_std: float | None = None,
        init_proj_std: float | None = None,
        init_fc_std: float | None = None,
        factor: float = 1.0,
    ) -> None:
        """Initialize attention and feed-forward parameters."""
        init_attn_std = init_attn_std or (self.dim**-0.5)
        init_proj_std = init_proj_std or init_attn_std * factor
        init_fc_std = init_fc_std or (2 * self.dim) ** -0.5
        self.attention.init_weights(init_attn_std, init_proj_std)
        self.attention_norm.reset_parameters()
        nn.init.normal_(self.feed_forward.fc1.weight, std=init_fc_std)
        nn.init.normal_(self.feed_forward.fc2.weight, std=init_proj_std)
        self.ffn_norm.reset_parameters()

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass through causal block."""
        x_attn = x + self.ls1(self.attention(self.attention_norm(x), self.is_causal))
        x_ffn = x_attn + self.ls2(self.feed_forward(self.ffn_norm(x_attn)))
        return x_ffn


# layers.fp8_linear
EPS = 1e-12


def scale(t: Tensor, amax_t: Tensor) -> Tuple[Tensor, Tensor]:
    """
    Scale a floating-point tensor to FP8 (float8_e4m3fn) with dynamic range clamping.

    Parameters
    ----------
    t : torch.Tensor
        Input tensor to scale.
    amax_t : torch.Tensor
        Maximum absolute value of `t`.

    Returns
    -------
    tuple of (torch.Tensor, torch.Tensor)
        FP8 tensor and scaling factor tensor.
    """
    max_v = torch.finfo(torch.float8_e4m3fn).max
    scale_t = torch.clamp(amax_t.float(), min=EPS) / max_v
    t_fp8 = (t / scale_t).to(torch.float8_e4m3fn)
    return t_fp8, scale_t


def matmul(
    first: Tensor,
    amax_first: Tensor,
    second_t: Tensor,
    amax_second_t: Tensor,
    bias: Optional[Tensor],
) -> Tensor:
    """
    Execute FP8 scaled matrix multiplication using PyTorch `_scaled_mm` kernel.

    Parameters
    ----------
    first : torch.Tensor
        First input matrix.
    amax_first : torch.Tensor
        Maximum absolute value of first input.
    second_t : torch.Tensor
        Transposed second input matrix.
    amax_second_t : torch.Tensor
        Maximum absolute value of second input.
    bias : torch.Tensor, optional
        Bias tensor to add.

    Returns
    -------
    torch.Tensor
        Resulting matrix in bfloat16.
    """
    first_fp8, scale_first = scale(first, amax_first)
    second_t_fp8, scale_second_t = scale(second_t, amax_second_t)
    # PyTorch's row-wise scaled matmul kernel is based on CUTLASS and is quite
    # slow. Hence we fall back to an "unscaled" matmul, which uses cuBLAS, and
    # apply the scale manually afterwards.
    output = torch._scaled_mm(
        first_fp8,
        second_t_fp8.t(),
        scale_a=scale_first.new_ones((1, 1)),
        scale_b=scale_second_t.t().new_ones((1, 1)),
        bias=None,
        out_dtype=torch.bfloat16,
        use_fast_accum=False,
    )
    output = (output * scale_first * scale_second_t.t()).to(torch.bfloat16)
    if bias is not None:
        output = output + bias
    return output


@torch.compiler.allow_in_graph
class Fp8LinearFn(torch.autograd.Function):
    """Autograd function executing FP8 linear transformation with dynamic scale calculation."""

    @staticmethod
    def forward(ctx, a: Tensor, b_t: Tensor, bias: Optional[Tensor]) -> Tensor:
        """Forward pass in FP8."""
        amax_a = a.abs().amax(dim=-1, keepdim=True)
        amax_b_t = b_t.abs().amax(dim=-1, keepdim=True)
        out = matmul(a, amax_a, b_t, amax_b_t, bias)

        ctx.a_requires_grad = a.requires_grad
        ctx.b_requires_grad = b_t.requires_grad
        ctx.bias_requires_grad = bias.requires_grad if bias is not None else False

        ctx.save_for_backward(a, b_t, amax_b_t.max())

        return out

    @staticmethod
    def backward(
        ctx, grad_out: Tensor
    ) -> Tuple[Optional[Tensor], Optional[Tensor], Optional[Tensor]]:
        """Backward pass computing gradients for inputs, weights, and biases."""
        a, b_t, amax_b = ctx.saved_tensors

        if ctx.a_requires_grad:
            b = b_t.t().contiguous()
            amax_grad_out = grad_out.abs().amax(dim=-1, keepdim=True)
            amax_b = amax_b.repeat(b.shape[0], 1)
            grad_a = matmul(grad_out, amax_grad_out, b, amax_b, None)
        else:
            grad_a = None
        if ctx.b_requires_grad:
            grad_b = grad_out.t() @ a
        else:
            grad_b = None
        if ctx.bias_requires_grad:
            grad_bias = grad_out.sum(dim=0)
        else:
            grad_bias = None

        return grad_a, grad_b, grad_bias


class Fp8Linear(torch.nn.Linear):
    """Linear layer using FP8 matrix multiplication with dynamic row-wise scaling."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Forward pass through FP8 linear layer."""
        out = Fp8LinearFn.apply(input.flatten(end_dim=-2), self.weight, self.bias)
        out = out.unflatten(0, input.shape[:-1])
        return out


class Fp8LinearKMaskedBias(LinearKMaskedBias):
    """FP8 Linear layer with masked key projection bias."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Forward pass through FP8 linear layer with key bias mask."""
        masked_bias = self.bias * self.bias_mask if self.bias is not None else None
        out = Fp8LinearFn.apply(input.flatten(end_dim=-2), self.weight, masked_bias)
        out = out.unflatten(0, input.shape[:-1])
        return out


def convert_linears_to_fp8(
    root_module: torch.nn.Module, *, filter: str
) -> torch.nn.Module:
    """
    Convert matching linear layers in a module hierarchy to FP8 linear layers.

    Parameters
    ----------
    root_module : torch.nn.Module
        Root module to search and convert.
    filter : str
        Regex pattern matching module names to convert.

    Returns
    -------
    torch.nn.Module
        Module with converted FP8 layers.
    """
    filter_re = re.compile(filter)
    total_count = 0

    def replace(module: torch.nn.Module, name: str) -> torch.nn.Module:
        nonlocal total_count
        if not isinstance(module, torch.nn.Linear) or not filter_re.search(name):
            return module
        if type(module) is torch.nn.Linear:
            new_cls = Fp8Linear
        elif type(module) is LinearKMaskedBias:
            new_cls = Fp8LinearKMaskedBias
        else:
            assert False, str(type(module))
        if module.in_features % 64 != 0 or module.out_features % 64 != 0:
            # This is not a strict requirement, but H100 TensorCores for fp8
            # operate on tiles of 64 elements anyways, and Inductor sometimes
            # pads inner dims to become multiples of 64. Also, if one day we
            # switch back to cuBLAS, it artificially requires dims to be
            # multiples of 16.
            raise RuntimeError(
                "fp8 requires all dimensions to be multiples of 64 "
                "(consider using ffn_layer=swiglu64 or higher)"
            )
        new_module = new_cls(
            in_features=module.in_features,
            out_features=module.out_features,
            bias=module.bias is not None,
            dtype=module.weight.dtype,
            device=module.weight.device,
        )
        new_module.weight = module.weight
        new_module.bias = module.bias
        total_count += 1
        return new_module

    out = named_replace(replace, root_module)
    assert total_count > 0, "fp8: no layer found to convert"
    # Force re-compile everything
    torch._dynamo.reset_code_caches()
    from torch._inductor.cudagraph_trees import reset_cudagraph_trees

    reset_cudagraph_trees()
    return out


# layers.layer_scale
class LayerScale(nn.Module):
    """
    LayerScale module with learnable diagonal parameters.

    Parameters
    ----------
    dim : int
        Channel dimensionality.
    init_values : float or torch.Tensor, default 1e-5
        Initial scaling value.
    inplace : bool, default False
        Whether to perform multiplication in-place.
    device : torch.device, optional
        Target device.
    """

    def __init__(
        self,
        dim: int,
        init_values: Union[float, Tensor] = 1e-5,
        inplace: bool = False,
        device=None,
    ) -> None:
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(torch.empty(dim, device=device))
        self.init_values = init_values

    def reset_parameters(self):
        """Reset gamma values to init_values."""
        nn.init.constant_(self.gamma, self.init_values)

    def forward(self, x: Tensor) -> Tensor:
        """Scale input tensor."""
        return x.mul_(self.gamma) if self.inplace else x * self.gamma


# layers.patch_embed


def make_2tuple(x: Union[int, Tuple[int, int]]) -> Tuple[int, int]:
    """Convert integer or tuple to a 2-element tuple."""
    if isinstance(x, tuple):
        assert len(x) == 2
        return x

    assert isinstance(x, int)
    return (x, x)


class PatchEmbed(nn.Module):
    """
    2D image to patch embedding: (B,C,H,W) -> (B,N,D) or (B,H_p,W_p,D)

    Parameters
    ----------
    img_size : int or tuple of int, default 224
        Input image resolution.
    patch_size : int or tuple of int, default 16
        Patch token resolution.
    in_chans : int, default 3
        Number of input channels.
    embed_dim : int, default 768
        Linear projection output dimension.
    norm_layer : callable, optional
        Normalization layer constructor.
    flatten_embedding : bool, default True
        Whether to flatten spatial dimensions.
    """

    def __init__(
        self,
        img_size: Union[int, Tuple[int, int]] = 224,
        patch_size: Union[int, Tuple[int, int]] = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
        norm_layer: Callable | None = None,
        flatten_embedding: bool = True,
    ) -> None:
        super().__init__()

        image_HW = make_2tuple(img_size)
        patch_HW = make_2tuple(patch_size)
        patch_grid_size = (
            image_HW[0] // patch_HW[0],
            image_HW[1] // patch_HW[1],
        )

        self.img_size = image_HW
        self.patch_size = patch_HW
        self.patches_resolution = patch_grid_size
        self.num_patches = patch_grid_size[0] * patch_grid_size[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.flatten_embedding = flatten_embedding

        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_HW, stride=patch_HW
        )
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        """Convert input images to patch representations."""
        _, _, H, W = x.shape
        # patch_H, patch_W = self.patch_size
        # assert H % patch_H == 0, f"Input image height {H} is not a multiple of patch height {patch_H}"
        # assert W % patch_W == 0, f"Input image width {W} is not a multiple of patch width: {patch_W}"

        x = self.proj(x)  # B C H W
        H, W = x.size(2), x.size(3)
        x = x.flatten(2).transpose(1, 2)  # B HW C
        x = self.norm(x)
        if not self.flatten_embedding:
            x = x.reshape(-1, H, W, self.embed_dim)  # B H W C
        return x

    def flops(self) -> float:
        """Calculate FLOP count for patch projection."""
        Ho, Wo = self.patches_resolution
        flops = (
            Ho
            * Wo
            * self.embed_dim
            * self.in_chans
            * (self.patch_size[0] * self.patch_size[1])
        )
        if self.norm is not None:
            flops += Ho * Wo * self.embed_dim
        return flops

    def reset_parameters(self):
        """Reinitialize patch projection convolution weights."""
        k = 1 / (self.in_chans * (self.patch_size[0] ** 2))
        nn.init.uniform_(self.proj.weight, -math.sqrt(k), math.sqrt(k))
        if self.proj.bias is not None:
            nn.init.uniform_(self.proj.bias, -math.sqrt(k), math.sqrt(k))


# layers.rms_norm


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (RMSNorm).

    Parameters
    ----------
    dim : int
        Feature dimension.
    eps : float, default 1e-5
        Epsilon for numerical stability.
    """

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def reset_parameters(self) -> None:
        """Reset weight parameters to ones."""
        nn.init.constant_(self.weight, 1)

    def _norm(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: Tensor) -> Tensor:
        """Apply RMSNorm to input tensor."""
        output = self._norm(x.float()).type_as(x)
        return output * self.weight


# layers.rope_position_encoding


# RoPE positional embedding with no mixing of coordinates (axial) and no learnable weights
# Supports two parametrizations of the rope parameters: either using `base` or `min_period` and `max_period`.
class RopePositionEmbedding(nn.Module):
    """
    2D Axial Rotary Position Embedding (RoPE) with optional coordinate normalization, shifting, and jittering.

    Parameters
    ----------
    embed_dim : int
        Model embedding dimension.
    num_heads : int
        Number of attention heads.
    base : float, optional, default 100.0
        RoPE base frequency.
    min_period : float, optional
        Minimum period when specifying period range.
    max_period : float, optional
        Maximum period when specifying period range.
    normalize_coords : {"min", "max", "separate"}, default "separate"
        Spatial coordinate normalization strategy.
    shift_coords : float, optional
        Random shift applied to coordinates during training.
    jitter_coords : float, optional
        Random multiplicative jitter applied to coordinates during training.
    rescale_coords : float, optional
        Random scaling factor applied to coordinates during training.
    dtype : torch.dtype, optional
        Computation data type for trigonometric buffers.
    device : torch.device, optional
        Target device for buffer allocation.
    """

    def __init__(
        self,
        embed_dim: int,
        *,
        num_heads: int,
        base: float | None = 100.0,
        min_period: float | None = None,
        max_period: float | None = None,
        normalize_coords: Literal["min", "max", "separate"] = "separate",
        shift_coords: float | None = None,
        jitter_coords: float | None = None,
        rescale_coords: float | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ):
        super().__init__()
        assert embed_dim % (4 * num_heads) == 0
        both_periods = min_period is not None and max_period is not None
        if (base is None and not both_periods) or (base is not None and both_periods):
            raise ValueError(
                "Either `base` or `min_period`+`max_period` must be provided."
            )

        D_head = embed_dim // num_heads
        self.base = base
        self.min_period = min_period
        self.max_period = max_period
        self.D_head = D_head
        self.normalize_coords = normalize_coords
        self.shift_coords = shift_coords
        self.jitter_coords = jitter_coords
        self.rescale_coords = rescale_coords

        # Needs persistent=True because we do teacher.load_state_dict(student.state_dict()) to initialize the teacher
        self.dtype = dtype  # Don't rely on self.periods.dtype
        self.register_buffer(
            "periods",
            torch.empty(D_head // 4, device=device, dtype=dtype),
            persistent=True,
        )
        self._init_weights()

    def forward(self, *, H: int, W: int) -> tuple[Tensor, Tensor]:
        """
        Compute (sin, cos) rotary position embeddings for an `(H, W)` spatial grid.

        Parameters
        ----------
        H : int
            Patch grid height.
        W : int
            Patch grid width.

        Returns
        -------
        tuple of (torch.Tensor, torch.Tensor)
            `(sin, cos)` tensors of shape `(H * W, D_head)`.
        """
        device = self.periods.device
        dtype = self.dtype
        dd = {"device": device, "dtype": dtype}

        # Prepare coords in range [-1, +1]
        if self.normalize_coords == "max":
            max_HW = max(H, W)
            coords_h = torch.arange(0.5, H, **dd) / max_HW  # [H]
            coords_w = torch.arange(0.5, W, **dd) / max_HW  # [W]
        elif self.normalize_coords == "min":
            min_HW = min(H, W)
            coords_h = torch.arange(0.5, H, **dd) / min_HW  # [H]
            coords_w = torch.arange(0.5, W, **dd) / min_HW  # [W]
        elif self.normalize_coords == "separate":
            coords_h = torch.arange(0.5, H, **dd) / H  # [H]
            coords_w = torch.arange(0.5, W, **dd) / W  # [W]
        else:
            raise ValueError(f"Unknown normalize_coords: {self.normalize_coords}")
        coords = torch.stack(
            torch.meshgrid(coords_h, coords_w, indexing="ij"), dim=-1
        )  # [H, W, 2]
        coords = coords.flatten(0, 1)  # [HW, 2]
        coords = 2.0 * coords - 1.0  # Shift range [0, 1] to [-1, +1]

        # Shift coords by adding a uniform value in [-shift, shift]
        if self.training and self.shift_coords is not None:
            shift_hw = torch.empty(2, **dd).uniform_(
                -self.shift_coords, self.shift_coords
            )
            coords += shift_hw[None, :]

        # Jitter coords by multiplying the range [-1, 1] by a log-uniform value in [1/jitter, jitter]
        if self.training and self.jitter_coords is not None:
            jitter_max = np.log(self.jitter_coords)
            jitter_min = -jitter_max
            jitter_hw = torch.empty(2, **dd).uniform_(jitter_min, jitter_max).exp()
            coords *= jitter_hw[None, :]

        # Rescale coords by multiplying the range [-1, 1] by a log-uniform value in [1/rescale, rescale]
        if self.training and self.rescale_coords is not None:
            rescale_max = np.log(self.rescale_coords)
            rescale_min = -rescale_max
            rescale_hw = torch.empty(1, **dd).uniform_(rescale_min, rescale_max).exp()
            coords *= rescale_hw

        # Prepare angles and sin/cos
        angles = (
            2 * math.pi * coords[:, :, None] / self.periods[None, None, :]
        )  # [HW, 2, D//4]
        angles = angles.flatten(1, 2)  # [HW, D//2]
        angles = angles.tile(2)  # [HW, D]
        cos = torch.cos(angles)  # [HW, D]
        sin = torch.sin(angles)  # [HW, D]

        return (sin, cos)  # 2 * [HW, D]

    def _init_weights(self):
        """Compute frequency period buffer values."""
        device = self.periods.device
        dtype = self.dtype
        if self.base is not None:
            periods = self.base ** (
                2
                * torch.arange(self.D_head // 4, device=device, dtype=dtype)
                / (self.D_head // 2)
            )  # [D//4]
        else:
            base = self.max_period / self.min_period
            exponents = torch.linspace(
                0, 1, self.D_head // 4, device=device, dtype=dtype
            )  # [D//4] range [0, 1]
            periods = base**exponents  # range [1, max_period / min_period]
            periods = periods / base  # range [min_period / max_period, 1]
            periods = periods * self.max_period  # range [min_period, max_period]
        self.periods.data = periods


# layers.sparse_linear

# class LinearW24(torch.nn.Linear):
#     ALGO = "largest_abs_values_greedy"

#     def __init__(self, *args, **kwargs) -> None:
#         super().__init__(*args, **kwargs)
#         self.sparsity_enabled = False

#     def forward(self, input: torch.Tensor) -> torch.Tensor:
#         if not self.sparsity_enabled:
#             return super().forward(input)

#         input_shape = input.shape
#         input = input.flatten(end_dim=-2)
#         dim0 = input.shape[0]
#         if dim0 % 8 != 0:
#             # NOTE: This should be torch-compiled away
#             input = F.pad(input, [0, 0, 0, -dim0 % 8])
#         w_sparse = xops.sparsify24(
#             self.weight,
#             algo=self.ALGO,
#             gradient="ste",
#             backend="cusparselt",
#         )
#         return F.linear(input, w_sparse, self.bias,)[
#             :dim0
#         ].unflatten(dim=0, sizes=input_shape[:-1])


# def replace_linears_with_sparse_linear(root_module: nn.Module, *, filter_fn: Callable[[str], bool]) -> nn.Module:
#     total_count = 0

#     def replace(module: nn.Module, name: str) -> nn.Module:
#         nonlocal total_count
#         if not isinstance(module, nn.Linear) or not filter_fn(name):
#             return module
#         assert type(module) is nn.Linear, "Subtypes not supported"
#         new_module = LinearW24(
#             in_features=module.in_features,
#             out_features=module.out_features,
#             bias=module.bias is not None,
#             dtype=module.weight.dtype,
#             device=module.weight.device,
#         )
#         new_module.weight = module.weight
#         new_module.bias = module.bias
#         total_count += 1
#         return new_module

#     out = named_replace(replace, root_module)
#     assert total_count > 0, "2:4 sparsity: no layer found to sparsify"
#     return out


# def update_24sparsity(root_module: nn.Module, enabled: bool) -> int:
#     num_modified = 0

#     def maybe_apply_sparsity(module: nn.Module, name: str) -> nn.Module:
#         nonlocal num_modified
#         if not isinstance(module, LinearW24):
#             return module
#         num_modified += 1
#         module.sparsity_enabled = enabled
#         # logger.info(f"- {'' if module.sparsity_enabled else 'de'}sparsifying {name}")
#         return module

#     named_apply(maybe_apply_sparsity, root_module)
#     # Force re-compile everything
#     torch._dynamo.reset_code_caches()
#     from torch._inductor.cudagraph_trees import reset_cudagraph_trees

#     reset_cudagraph_trees()
#     return num_modified


ffn_layer_dict = {
    "mlp": Mlp,
    "swiglu": SwiGLUFFN,
    "swiglu32": partial(SwiGLUFFN, align_to=32),
    "swiglu64": partial(SwiGLUFFN, align_to=64),
    "swiglu128": partial(SwiGLUFFN, align_to=128),
}

norm_layer_dict = {
    "layernorm": partial(nn.LayerNorm, eps=1e-6),
    "layernormbf16": partial(nn.LayerNorm, eps=1e-5),
    "rmsnorm": RMSNorm,
}

dtype_dict = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}
