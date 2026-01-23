import torch
import torch.nn as nn
import numpy as np
import math
from timm.models.vision_transformer import Mlp
from timm.models.vision_transformer import PatchEmbed as PatchEmbed_dit
from timm.models.vision_transformer import Attention as Attention_dit
import torch.nn.functional as F
from typing import Any, Dict, Optional, Tuple, Union
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.loaders import PeftAdapterMixin
from diffusers.utils import USE_PEFT_BACKEND, is_torch_version, logging, scale_lora_layers, unscale_lora_layers
from diffusers.models.attention_processor import (
    Attention,
    AttentionProcessor,
    SanaLinearAttnProcessor2_0,
)
from diffusers.models.embeddings import PatchEmbed, PixArtAlphaTextProjection
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.normalization import AdaLayerNormSingle, RMSNorm
logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


#@torch.compile
def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
#################################################################################
#               Embedding Layers for Timesteps and Class Labels                 #
#################################################################################

class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=366):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    #@torch.compile
    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class S2SOptimalTransportPlan(nn.Module):
    """
        Optimal transport planning module for S2S forecasting, using soft-constrained Sinkhorn algorithm
    """
    def __init__(self, feature_dim, hidden_dim=128, sinkhorn_iters=5):
        super().__init__()
        
        # encoders
        self.boundary_encoder = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim)
        )
        
        self.atmosphere_encoder = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim)
        )
        
        # Sinkhorn hyper-parameter
        self.sinkhorn_iters = sinkhorn_iters
        
        # Soft constraint relaxation parameter
        self.row_relaxation = nn.Parameter(torch.tensor(0.1))
        self.col_relaxation = nn.Parameter(torch.tensor(0.1))
        
        self.temperature = nn.Parameter(torch.tensor(1.0))
        
    def compute_affinity_scores(self, boundary_features, atmosphere_features):
        """
        boundary_features: (B, N_b, D)
        atmosphere_features: (B, N_a, D)
        return: (B, N_b, N_a)
        """
        boundary_encoded = self.boundary_encoder(boundary_features)  # (B, N_b, D)
        atmosphere_encoded = self.atmosphere_encoder(atmosphere_features)  # (B, N_a, D)
        
        # L2 norm
        boundary_norm = F.normalize(boundary_encoded, p=2, dim=-1)  # (B, N_b, D)
        atmosphere_norm = F.normalize(atmosphere_encoded, p=2, dim=-1)  # (B, N_a, D)
        
        # Calculate similarity score (cosine similarity)
        scores = torch.bmm(boundary_norm, atmosphere_norm.transpose(1, 2))  # (B, N_b, N_a)
        
        return scores
    
    def soft_sinkhorn(self, scores):
        """
        Sinkhorn Iteration
        scores: (B, N_b, N_a)
        return: (B, N_b, N_a)
        """
        # prob
        P = torch.exp(scores / self.temperature)  # (B, N_b, N_a)
        
        # Sinkhorn
        for _ in range(self.sinkhorn_iters):
            row_sum = P.sum(dim=-1, keepdim=True)  # (B, N_b, 1)
            P = P / (row_sum + self.row_relaxation)
            
            col_sum = P.sum(dim=-2, keepdim=True)  # (B, 1, N_a)
            P = P / (col_sum + self.col_relaxation)
        
        return P

    def forward(self, boundary_features, atmosphere_features):
        """
        boundary_features: (B, N_b, D)
        atmosphere_features: (B, N_a, D)
        return: (B, N_b, N_a)
        """
        affinity_scores = self.compute_affinity_scores(boundary_features, atmosphere_features)
        # affinity_scores: (B, N_b, N_a)
        
        transport_plan = self.soft_sinkhorn(affinity_scores)
        # transport_plan: (B, N_b, N_a)
        
        # norm
        plan_sum = transport_plan.sum(dim=(1, 2), keepdim=True).clamp(min=1e-8)  # (B, 1, 1)
        transport_plan = transport_plan / plan_sum
        
        return transport_plan


class BoundaryAtmosphereInteraction(nn.Module):
    """
    OTB
    """
    def __init__(self, feature_dim, hidden_dim=256):
        super().__init__()
        
        self.optimal_transport = S2SOptimalTransportPlan(
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            sinkhorn_iters=5
        )

        self.boundary_projector = nn.Linear(feature_dim, feature_dim)
        self.atmosphere_projector = nn.Linear(feature_dim, feature_dim)
        
        self.atmos_norm = nn.LayerNorm(feature_dim)
        self.boundary_norm = nn.LayerNorm(feature_dim)
        
    def forward(self, atmosphere_state, boundary_state):
        """
        Args:
            atmosphere_state: (B, N_a, D)
            boundary_state: (B, N_b, D)
            
        Returns:
            atmosphere_new: (B, N_a, D)
            boundary_new: (B, N_b, D)
        """
        atmosphere_origin = atmosphere_state  # (B, N_a, D)
        boundary_origin = boundary_state      # (B, N_b, D)
        
        atmosphere_state = self.atmos_norm(atmosphere_state)    # (B, N_a, D)
        boundary_state = self.boundary_norm(boundary_state)      # (B, N_b, D)
        
        # 1. otb
        # boundary→atm
        P_b2a = self.optimal_transport(boundary_state, atmosphere_state)  # (B, N_b, N_a)
        
        # atm→boundary
        P_a2b = self.optimal_transport(atmosphere_state, boundary_state)  # (B, N_a, N_b)
        
        # 2. project
        boundary_to_transfer = self.boundary_projector(boundary_state)     # (B, N_b, D)
        atmosphere_to_transfer = self.atmosphere_projector(atmosphere_state)  # (B, N_a, D)
        
        # 3. transfer
        # P_b2a^T @ boundary_features
        # P_b2a: (B, N_b, N_a) -> P_b2a.transpose(1,2): (B, N_a, N_b)
        # boundary_to_transfer: (B, N_b, D)
        transported_b2a = torch.bmm(P_b2a.transpose(1, 2), boundary_to_transfer)  # (B, N_a, D)
        
        # P_a2b^T @ atmosphere_features  
        # P_a2b: (B, N_a, N_b) -> P_a2b.transpose(1,2): (B, N_b, N_a)
        # atmosphere_to_transfer: (B, N_a, D)
        transported_a2b = torch.bmm(P_a2b.transpose(1, 2), atmosphere_to_transfer)  # (B, N_b, D)
        
        # 4. residual update
        atmosphere_new = atmosphere_origin + transported_b2a  # (B, N_a, D)
        boundary_new = boundary_origin + transported_a2b      # (B, N_b, D)
        
        return atmosphere_new, boundary_new


class GLUMBConv(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        expand_ratio: float = 4,
        norm_type: Optional[str] = None,
        residual_connection: bool = True,
    ) -> None:
        super().__init__()

        hidden_channels = int(expand_ratio * in_channels)
        self.norm_type = norm_type
        self.residual_connection = residual_connection

        self.nonlinearity = nn.SiLU()
        self.conv_inverted = nn.Conv2d(in_channels, hidden_channels * 2, 1, 1, 0)
        self.conv_depth = nn.Conv2d(hidden_channels * 2, hidden_channels * 2, 3, 1, 1, groups=hidden_channels * 2)
        self.conv_point = nn.Conv2d(hidden_channels, out_channels, 1, 1, 0, bias=False)

        self.norm = None
        if norm_type == "rms_norm":
            self.norm = RMSNorm(out_channels, eps=1e-5, elementwise_affine=True, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.residual_connection:
            residual = hidden_states

        hidden_states = self.conv_inverted(hidden_states)
        hidden_states = self.nonlinearity(hidden_states)

        hidden_states = self.conv_depth(hidden_states)
        hidden_states, gate = torch.chunk(hidden_states, 2, dim=1)
        hidden_states = hidden_states * self.nonlinearity(gate)

        hidden_states = self.conv_point(hidden_states)

        if self.norm_type == "rms_norm":
            # move channel to the last dimension so we apply RMSnorm across channel dimension
            hidden_states = self.norm(hidden_states.movedim(1, -1)).movedim(-1, 1)

        if self.residual_connection:
            hidden_states = hidden_states + residual

        return hidden_states

class SanaTransformerBlock(nn.Module):
    r"""
    Transformer block introduced in [Sana](https://huggingface.co/papers/2410.10629).
    """

    def __init__(
        self,
        dim: int = 2240,
        num_attention_heads: int = 70,
        attention_head_dim: int = 32,
        dropout: float = 0.0,
        num_cross_attention_heads: Optional[int] = 20,
        cross_attention_head_dim: Optional[int] = 112,
        cross_attention_dim: Optional[int] = 2240,
        attention_bias: bool = True,
        norm_elementwise_affine: bool = False,
        norm_eps: float = 1e-6,
        attention_out_bias: bool = True,
        mlp_ratio: float = 2.5,
    ) -> None:
        super().__init__()

        # 1. Self Attention
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=norm_eps)
        self.attn1 = Attention(
            query_dim=dim,
            heads=num_attention_heads,
            dim_head=attention_head_dim,
            dropout=dropout,
            bias=attention_bias,
            cross_attention_dim=None,
            qk_norm=None,
            processor=SanaLinearAttnProcessor2_0(),
        )

        # 2. Cross Attention
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=norm_elementwise_affine, eps=norm_eps)

        # 3. Feed-forward
        self.ff = GLUMBConv(dim, dim, mlp_ratio, norm_type=None, residual_connection=False)

        self.scale_shift_table = nn.Parameter(torch.randn(6, dim) / dim**0.5)

    #@torch.compile
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        timestep: Optional[torch.LongTensor] = None,
        height: int = None,
        width: int = None,
    ) -> torch.Tensor:
        batch_size = hidden_states.shape[0]

        # 1. Modulation
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.scale_shift_table[None] + timestep.reshape(batch_size, 6, -1)
        ).chunk(6, dim=1)

        # 2. Self Attention
        norm_hidden_states = self.norm1(hidden_states)
        norm_hidden_states = norm_hidden_states * (1 + scale_msa) + shift_msa
        norm_hidden_states = norm_hidden_states.to(hidden_states.dtype)

        attn_output = self.attn1(norm_hidden_states)
        hidden_states = hidden_states + gate_msa * attn_output

        # 4. Feed-forward
        norm_hidden_states = self.norm2(hidden_states)
        norm_hidden_states = norm_hidden_states * (1 + scale_mlp) + shift_mlp

        norm_hidden_states = norm_hidden_states.unflatten(1, (height, width)).permute(0, 3, 1, 2)
        ff_output = self.ff(norm_hidden_states)
        ff_output = ff_output.flatten(2, 3).permute(0, 2, 1)
        hidden_states = hidden_states + gate_mlp * ff_output

        return hidden_states

class InteractionBlock(nn.Module):
    def __init__(
        self,
        dim: int = 2240,
        # SanaTransformerBlock 
        num_attention_heads: int = 70,
        attention_head_dim: int = 32,
        dropout: float = 0.0,
        norm_eps: float = 1e-6,
        mlp_ratio: float = 2.5,
        # BoundaryAtmosphereInteraction 
        hidden_dim: int = 128,
        transport_hidden_dim: int = 128,
        sinkhorn_iters: int = 5,
        time_feature_dim: Optional[int] = None,
    ):
        super().__init__()
        
        # Transformer
        self.atm_transformer = SanaTransformerBlock(
            dim=dim,
            num_attention_heads=num_attention_heads,
            attention_head_dim=attention_head_dim,
            dropout=dropout,
            num_cross_attention_heads=None,
            cross_attention_head_dim=None,
            cross_attention_dim=None,
            attention_bias=True,
            norm_elementwise_affine=False,
            norm_eps=norm_eps,
            attention_out_bias=True,
            mlp_ratio=mlp_ratio,
        )
        
        # Transformer
        self.bound_transformer = SanaTransformerBlock(
            dim=dim,
            num_attention_heads=num_attention_heads,
            attention_head_dim=attention_head_dim,
            dropout=dropout,
            num_cross_attention_heads=None,
            cross_attention_head_dim=None,
            cross_attention_dim=None,
            attention_bias=True,
            norm_elementwise_affine=False,
            norm_eps=norm_eps,
            attention_out_bias=True,
            mlp_ratio=mlp_ratio,
        )
        
        # OTB
        self.interaction = BoundaryAtmosphereInteraction(
            feature_dim=dim,
            hidden_dim=transport_hidden_dim
        )
        
    def forward(
        self,
        atmosphere_state: torch.Tensor,
        boundary_state: torch.Tensor,
        timestep: torch.Tensor,
        height: int,
        width: int,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # 1. atm self-attention
        atmosphere_transformed = self.atm_transformer(
            hidden_states=atmosphere_state,
            attention_mask=attention_mask,
            encoder_hidden_states=None,
            encoder_attention_mask=None,
            timestep=timestep,
            height=height,
            width=width,
        )
        
        # 2. boundary self-attention
        boundary_transformed = self.bound_transformer(
            hidden_states=boundary_state,
            attention_mask=attention_mask,
            encoder_hidden_states=None,
            encoder_attention_mask=None,
            timestep=timestep,
            height=height,
            width=width,
        )
        
        # 3. interaction
        updated_atmosphere, updated_boundary = self.interaction(
            atmosphere_state=atmosphere_transformed,
            boundary_state=boundary_transformed
            # lead_time=timestep,
        )
        
        return updated_atmosphere, updated_boundary


class Diffusion_Model(ModelMixin, ConfigMixin, PeftAdapterMixin):
    r"""
    The diffusion stage of TianXing-S2S model, bulit on SANATransformer in diffusers.
    'A 2D Transformer model introduced in [Sana](https://huggingface.co/papers/2410.10629) family of models.'
    """

    _supports_gradient_checkpointing = True
    _no_split_modules = ["SanaTransformerBlock", "PatchEmbed"]

    @register_to_config
    def __init__(
        self,
        in_channels_atm: int = 3*48,
        in_channels_bound: int = 3*16,
        out_channels: int = 64,
        num_attention_heads: int = 70,
        attention_head_dim: int = 32,
        num_layers: int = 20,
        num_layers_encoder: int = 8,
        num_layers_decoder: int = 8,
        mlp_ratio: float = 2.5,
        dropout: float = 0.0,
        attention_bias: bool = False,
        sample_size: tuple = (30, 60),
        patch_size: tuple = (2, 2),
        norm_elementwise_affine: bool = False,
        norm_eps: float = 1e-6,
        interpolation_scale: Optional[int] = None
    ) -> None:
        super().__init__()

        inner_dim = num_attention_heads * attention_head_dim

        # 1. Patch Embedding
        interpolation_scale = interpolation_scale if interpolation_scale is not None else max(sample_size[0] // 64, 1)
        self.patch_embed_atm = PatchEmbed(
            height=sample_size[0],
            width=sample_size[1],
            patch_size=patch_size[0],
            in_channels=in_channels_atm,
            embed_dim=inner_dim,
            interpolation_scale=interpolation_scale,
        )

        self.patch_embed_bound = PatchEmbed(
            height=sample_size[0],
            width=sample_size[1],
            patch_size=patch_size[0],
            in_channels=in_channels_bound,
            embed_dim=inner_dim,
            interpolation_scale=interpolation_scale,
        )

        # 2. Additional condition embeddings
        self.time_embed = AdaLayerNormSingle(inner_dim)
        self.timecode_enbed = TimestepEmbedder(inner_dim*6)

        # 3. Encoder
        self.atm_encoder = nn.ModuleList(
            [
                SanaTransformerBlock(
                    inner_dim,
                    num_attention_heads,
                    attention_head_dim,
                    dropout=dropout,
                    num_cross_attention_heads=None,
                    cross_attention_head_dim=None,
                    cross_attention_dim=None,
                    attention_bias=attention_bias,
                    norm_elementwise_affine=norm_elementwise_affine,
                    norm_eps=norm_eps,
                    mlp_ratio=mlp_ratio,
                )
                for _ in range(num_layers_encoder)
            ]
        )
        self.bound_encoder = nn.ModuleList(
            [
                SanaTransformerBlock(
                    inner_dim,
                    num_attention_heads,
                    attention_head_dim,
                    dropout=dropout,
                    num_cross_attention_heads=None,
                    cross_attention_head_dim=None,
                    cross_attention_dim=None,
                    attention_bias=attention_bias,
                    norm_elementwise_affine=norm_elementwise_affine,
                    norm_eps=norm_eps,
                    mlp_ratio=mlp_ratio,
                )
                for _ in range(num_layers_encoder)
            ]
        )

        # 4. Interaction
        self.interaction_blocks = nn.ModuleList(
            [
                InteractionBlock(
                    inner_dim,
                    num_attention_heads,
                    attention_head_dim,
                    dropout=dropout,
                    hidden_dim=inner_dim//2,
                    transport_hidden_dim=inner_dim//2,
                    norm_eps=norm_eps,
                    mlp_ratio=mlp_ratio,
                )
                for _ in range(num_layers)
            ]
        )

        # 5. Decoder
        self.atm_decoder = nn.ModuleList(
            [
                SanaTransformerBlock(
                    inner_dim,
                    num_attention_heads,
                    attention_head_dim,
                    dropout=dropout,
                    num_cross_attention_heads=None,
                    cross_attention_head_dim=None,
                    cross_attention_dim=None,
                    attention_bias=attention_bias,
                    norm_elementwise_affine=norm_elementwise_affine,
                    norm_eps=norm_eps,
                    mlp_ratio=mlp_ratio,
                )
                for _ in range(num_layers_decoder)
            ]
        )
        self.bound_decoder = nn.ModuleList(
            [
                SanaTransformerBlock(
                    inner_dim,
                    num_attention_heads,
                    attention_head_dim,
                    dropout=dropout,
                    num_cross_attention_heads=None,
                    cross_attention_head_dim=None,
                    cross_attention_dim=None,
                    attention_bias=attention_bias,
                    norm_elementwise_affine=norm_elementwise_affine,
                    norm_eps=norm_eps,
                    mlp_ratio=mlp_ratio,
                )
                for _ in range(num_layers_decoder)
            ]
        )

        # 6. Output blocks
        self.hidden_merge = nn.Linear(inner_dim * 2, inner_dim)
        self.scale_shift_table = nn.Parameter(torch.randn(2, inner_dim) / inner_dim**0.5)

        self.norm_out = nn.LayerNorm(inner_dim, elementwise_affine=False, eps=1e-6)
        self.proj_out = nn.Linear(inner_dim, patch_size[0] * patch_size[1] * out_channels)

        self.gradient_checkpointing = True

    def _set_gradient_checkpointing(self, module, value=False):
        if hasattr(module, "gradient_checkpointing"):
            module.gradient_checkpointing = value

    @property
    # Copied from diffusers.models.unets.unet_2d_condition.UNet2DConditionModel.attn_processors
    def attn_processors(self) -> Dict[str, AttentionProcessor]:
        r"""
        Returns:
            `dict` of attention processors: A dictionary containing all attention processors used in the model with
            indexed by its weight name.
        """
        # set recursively
        processors = {}

        def fn_recursive_add_processors(name: str, module: torch.nn.Module, processors: Dict[str, AttentionProcessor]):
            if hasattr(module, "get_processor"):
                processors[f"{name}.processor"] = module.get_processor()

            for sub_name, child in module.named_children():
                fn_recursive_add_processors(f"{name}.{sub_name}", child, processors)

            return processors

        for name, module in self.named_children():
            fn_recursive_add_processors(name, module, processors)

        return processors

    # Copied from diffusers.models.unets.unet_2d_condition.UNet2DConditionModel.set_attn_processor
    def set_attn_processor(self, processor: Union[AttentionProcessor, Dict[str, AttentionProcessor]]):
        count = len(self.attn_processors.keys())
        if isinstance(processor, dict) and len(processor) != count:
            raise ValueError(
                f"A dict of processors was passed, but the number of processors {len(processor)} does not match the"
                f" number of attention layers: {count}. Please make sure to pass {count} processor classes."
            )

        def fn_recursive_attn_processor(name: str, module: torch.nn.Module, processor):
            if hasattr(module, "set_processor"):
                if not isinstance(processor, dict):
                    module.set_processor(processor)
                else:
                    module.set_processor(processor.pop(f"{name}.processor"))

            for sub_name, child in module.named_children():
                fn_recursive_attn_processor(f"{name}.{sub_name}", child, processor)

        for name, module in self.named_children():
            fn_recursive_attn_processor(name, module, processor)

    def forward(
        self,
        hidden_states: torch.Tensor,
        # encoder_hidden_states: torch.Tensor,
        timecode: torch.Tensor,
        timestep: torch.LongTensor,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        return_dict: bool = True,
    ) -> Union[Tuple[torch.Tensor, ...], Transformer2DModelOutput]:
        if attention_kwargs is not None:
            attention_kwargs = attention_kwargs.copy()
            lora_scale = attention_kwargs.pop("scale", 1.0)
        else:
            lora_scale = 1.0

        if USE_PEFT_BACKEND:
            # weight the lora layers by setting `lora_scale` for each PEFT layer
            scale_lora_layers(self, lora_scale)
        else:
            if attention_kwargs is not None and attention_kwargs.get("scale", None) is not None:
                logger.warning(
                    "Passing `scale` via `attention_kwargs` when not using the PEFT backend is ineffective."
                )

        if attention_mask is not None and attention_mask.ndim == 2:
            attention_mask = (1 - attention_mask.to(hidden_states.dtype)) * -10000.0
            attention_mask = attention_mask.unsqueeze(1)

        # convert encoder_attention_mask to a bias the same way we do for attention_mask
        if encoder_attention_mask is not None and encoder_attention_mask.ndim == 2:
            encoder_attention_mask = (1 - encoder_attention_mask.to(hidden_states.dtype)) * -10000.0
            encoder_attention_mask = encoder_attention_mask.unsqueeze(1)

        # 1. Input
        batch_size, num_channels, height, width = hidden_states.shape

        atm_per_frame = self.config.in_channels_atm // 3
        bound_per_frame = self.config.in_channels_bound // 3
        frame_ch = atm_per_frame + bound_per_frame

        atm_hidden_state = torch.cat([
            hidden_states[:, i*frame_ch : i*frame_ch+atm_per_frame, :, :]
            for i in range(3)
        ], dim=1)

        bound_hidden_state = torch.cat([
            hidden_states[:, i*frame_ch+atm_per_frame : (i+1)*frame_ch, :, :]
            for i in range(3)
        ], dim=1)

        # (B, 144, 30, 60)
        # (B, 48, 30, 60)

        atm_hidden_state = self.patch_embed_atm(atm_hidden_state)
        bound_hidden_state = self.patch_embed_bound(bound_hidden_state)

        p = self.config.patch_size[0]
        post_patch_height, post_patch_width = height // p, width // p

        timestep, embedded_timestep = self.time_embed(
            timestep, batch_size=batch_size, hidden_dtype=atm_hidden_state.dtype
        )

        timecode = self.timecode_enbed(timecode)
        time_condition = timestep + timecode

        # encoder
        def create_custom_forward(module, return_dict=None):
            def custom_forward(*inputs):
                if return_dict is not None:
                    return module(*inputs, return_dict=return_dict)
                else:
                    return module(*inputs)
            return custom_forward
        ckpt_kwargs: Dict[str, Any] = {"use_reentrant": False} if is_torch_version(">=", "1.11.0") else {}
        for block in self.atm_encoder:
            atm_hidden_state = torch.utils.checkpoint.checkpoint(
                create_custom_forward(block),
                atm_hidden_state,
                None,  # attention_mask
                None,  # encoder_hidden_states
                None,  # encoder_attention_mask
                time_condition,
                post_patch_height,
                post_patch_width,
                **ckpt_kwargs,
            )
        for block in self.bound_encoder:
            bound_hidden_state = torch.utils.checkpoint.checkpoint(
                create_custom_forward(block),
                bound_hidden_state,
                None,  # attention_mask
                None,  # encoder_hidden_states
                None,  # encoder_attention_mask
                time_condition,
                post_patch_height,
                post_patch_width,
                **ckpt_kwargs,
            )

        for block in self.interaction_blocks:
            atm_hidden_state, bound_hidden_state = torch.utils.checkpoint.checkpoint(
                block,
                atm_hidden_state,
                bound_hidden_state,
                time_condition,
                post_patch_height,
                post_patch_width
            )


        for block in self.atm_decoder:
            atm_hidden_state = torch.utils.checkpoint.checkpoint(
                create_custom_forward(block),
                atm_hidden_state,
                None,  # attention_mask
                None,  # encoder_hidden_states
                None,  # encoder_attention_mask
                time_condition,
                post_patch_height,
                post_patch_width,
                **ckpt_kwargs,
            )
        for block in self.bound_decoder:
            bound_hidden_state = torch.utils.checkpoint.checkpoint(
                create_custom_forward(block),
                bound_hidden_state,
                None,  # attention_mask
                None,  # encoder_hidden_states
                None,  # encoder_attention_mask
                time_condition,
                post_patch_height,
                post_patch_width,
                **ckpt_kwargs,
            )

        # 2. Concatenate the hidden states
        hidden_states = torch.cat([atm_hidden_state, bound_hidden_state], dim=-1)
        hidden_states = self.hidden_merge(hidden_states)

        # 3. Normalization
        shift, scale = (
            self.scale_shift_table[None] + embedded_timestep[:, None].to(self.scale_shift_table.device)
        ).chunk(2, dim=1)
        hidden_states = self.norm_out(hidden_states)

        # 4. Modulation
        hidden_states = hidden_states * (1 + scale) + shift
        hidden_states = self.proj_out(hidden_states)

        # 5. Unpatchify
        hidden_states = hidden_states.reshape(
            batch_size, post_patch_height, post_patch_width, self.config.patch_size[0], self.config.patch_size[1], -1
        )
        hidden_states = hidden_states.permute(0, 5, 1, 3, 2, 4)
        output = hidden_states.reshape(batch_size, -1, post_patch_height * p, post_patch_width * p)

        if USE_PEFT_BACKEND:
            # remove `lora_scale` from each PEFT layer
            unscale_lora_layers(self, lora_scale)

        if not return_dict:
            return (output,)

        return Transformer2DModelOutput(sample=output)

# cfg = {
#     "batch_size": 8,
#     "max_epochs": 150,
#     "accumulate_grad_batches": 1,
#     "lr": 1e-4,
#     'num_train_timesteps': 1000,
#     'unipc_steps': 15,

#     # config
#     "in_channels_atm": 3*48,
#     "in_channels_bound": 3*16,
#     "out_channels": 48 + 16,
    
#     "num_attention_heads": 8,
#     "attention_head_dim": 128,
#     "num_layers": 20,
#     "num_layers_encoder": 6,
#     "num_layers_decoder": 10,
    
#     "sample_size": (30, 60),
#     "patch_size": (1, 1),

#     # 训练设备
#     "devices": -1,
#     "log_dir": "",
#     "save_dir": "",
# }

# if __name__ == "__main__":
#     device = torch.device("cuda:0")
    
#     sana_dit = Diffusion_Model(
#         in_channels_atm=cfg["in_channels_atm"],
#         in_channels_bound=cfg["in_channels_bound"],
#         out_channels=cfg["out_channels"],
#         num_attention_heads=cfg["num_attention_heads"],
#         attention_head_dim=cfg["attention_head_dim"],
#         num_layers=cfg["num_layers"],
#         num_layers_encoder=cfg["num_layers_encoder"],
#         num_layers_decoder=cfg["num_layers_decoder"],
#         sample_size=cfg["sample_size"],
#         patch_size=cfg["patch_size"],
#     ).to(device)
    
#     print(f"Model loaded on {device}")
#     print(f"Total parameters: {sum(p.numel() for p in sana_dit.parameters()) / 1e6:.2f}M")
    
#     # 创建随机测试数据
#     batch_size = 2
    
#     # hidden_states: 3帧 × 60通道 = 180通道
#     # 每帧: 48(大气) + 12(边界) = 60
#     hidden_states = torch.randn(batch_size, 192, 30, 60, device=device)

#     # 去掉 encoder_hidden_states

#     timecode = torch.randint(0, 366, (batch_size,), device=device).float()
#     timestep = torch.randint(0, 1000, (batch_size,), device=device).long()
    
#     print(f"\nInput shapes:")
#     print(f"  hidden_states: {hidden_states.shape}")
#     print(f"  timecode: {timecode.shape}")
#     print(f"  timestep: {timestep.shape}")
    
#     # 前向传播测试
#     print("\nRunning forward pass...")
#     with torch.no_grad():
#         output = sana_dit(
#             hidden_states=hidden_states,
#             timecode=timecode,
#             timestep=timestep,
#         )
    
#     print(f"\nOutput shape: {output.sample.shape}")
#     print(f"Expected shape: ({batch_size}, {cfg['out_channels']}, 30, 60)")
#     print("\n✓ Model test passed!")