import inspect
import math
from typing import Any, Callable, Optional, Union

import torch
import torch.nn.functional as F
from torch import nn

from transformers.activations import ACT2FN
from transformers.cache_utils import Cache
from transformers.generation import GenerationMixin
from transformers.integrations import use_kernel_forward_from_hub
from transformers.masking_utils import create_causal_mask
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from transformers.utils import TransformersKwargs, can_return_tuple, logging
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.import_utils import is_causal_conv1d_available, is_flash_linear_attention_available
from typing_extensions import Unpack

from .configuration_gigachat4 import GigaChat4Config

if is_causal_conv1d_available():
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
else:
    causal_conv1d_update, causal_conv1d_fn = None, None

if is_flash_linear_attention_available():
    from fla.modules import FusedRMSNormGated
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
else:
    chunk_gated_delta_rule, fused_recurrent_gated_delta_rule = None, None
    FusedRMSNormGated = None

logger = logging.get_logger(__name__)
_CAUSAL_MASK_USES_INPUTS_EMBEDS = "inputs_embeds" in inspect.signature(create_causal_mask).parameters


class GigaChat4GatedDeltaRMSNorm(nn.Module):
    """Pure-PyTorch fallback for `fla.modules.FusedRMSNormGated`.

    Supports the activation/zero-centered variants used by
    `GigaChat4GatedDeltaNetWrapper` so the model can run without FLA installed.
    """

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        activation: str = "silu",
        zero_centered: bool = False,
        **kwargs,
    ):
        super().__init__()
        if activation not in ("silu", "sigmoid"):
            raise ValueError(
                f"Unsupported activation {activation!r} for GigaChat4GatedDeltaRMSNorm; expected 'silu' or 'sigmoid'."
            )
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        self.activation = activation
        self.zero_centered = zero_centered

    def forward(self, hidden_states: torch.Tensor, gate: Optional[torch.Tensor] = None) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        weight = self.weight.float()
        if self.zero_centered:
            weight = 1.0 + weight
        hidden_states = weight * hidden_states
        if gate is not None:
            gate_f32 = gate.to(torch.float32)
            if self.activation == "silu":
                hidden_states = hidden_states * F.silu(gate_f32)
            else:
                hidden_states = hidden_states * torch.sigmoid(gate_f32)
        return hidden_states.to(input_dtype)


@use_kernel_forward_from_hub("RMSNorm")
class GigaChat4RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6, **kwargs):
        """
        Apply RMS normalization with a learned per-channel scale.
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class GigaChat4ZeroCenteredRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, **kwargs):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float())
        # Apply the scale in float32 before casting back to the input dtype.
        output = output * (1.0 + self.weight.float())
        return output.type_as(x)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.eps}"


class GigaChat4ZeroCenteredGatedNorm(GigaChat4ZeroCenteredRMSNorm):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        layernorm_gating_weight: float = 2.0,
        **kwargs,
    ):
        super().__init__(hidden_size, eps=eps)
        self.layernorm_gating_weight = layernorm_gating_weight
        self.gate_up_projection = nn.Linear(hidden_size, 16, bias=False)
        self.gate_down_projection = nn.Linear(16, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = super().forward(hidden_states)
        gate_hidden = F.linear(hidden_states.float(), self.gate_up_projection.weight.float())
        gate_hidden = F.silu(gate_hidden)
        gate_hidden = F.linear(gate_hidden, self.gate_down_projection.weight.float())
        return (hidden_states.float() * self.layernorm_gating_weight * torch.sigmoid(gate_hidden)).to(
            hidden_states.dtype
        )


class GigaChat4GatedNorm(GigaChat4RMSNorm):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        layernorm_gating_weight: float = 2.0,
        **kwargs,
    ):
        super().__init__(hidden_size, eps=eps)
        self.layernorm_gating_weight = layernorm_gating_weight
        self.gate_up_projection = nn.Linear(hidden_size, 16, bias=False)
        self.gate_down_projection = nn.Linear(16, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = (hidden_states * self.weight.float()).to(input_dtype)
        gate_hidden = F.linear(hidden_states, self.gate_up_projection.weight.to(input_dtype))
        gate_hidden = F.silu(gate_hidden.float()).to(input_dtype)
        gate_hidden = F.linear(gate_hidden, self.gate_down_projection.weight.to(input_dtype))
        gate_hidden = torch.sigmoid(gate_hidden.float()).to(input_dtype)
        return (hidden_states * self.layernorm_gating_weight * gate_hidden).to(
            input_dtype
        )


class GigaChat4DynamicCache:
    """
    A dynamic cache that can handle both the attention cache (which has a seq_len dimension) and the linear attention
    cache (which has a constant shape regardless of seq_len).

    This cache has two sets of lists of tensors: `key_cache` and `value_cache` for attention cache and `conv_states`
    and `recurrent_states` for gated deltanet cache. Each of these lists has `num_layers` tensors. The expected shape for each tensor
    For attention layers, `key_cache` and `value_cache` have a shape of `(batch_size, num_heads, seq_len, head_dim)`,
    while `conv_states` and `recurrent_states` are `None`.
    For linear attention layers, `key_cache` and `value_cache` are `None`,
    while `conv_states` represents the convolution state and has a shape of `(batch_size, d_inner, d_conv)`,
    and `recurrent_states` represents the recurrent state and has a shape of `(batch_size, d_inner, d_state)`.
    """

    is_compileable = False

    def __init__(self, config: GigaChat4Config):
        super().__init__()
        self.layer_types = config.layer_types
        self.transformer_layers = [
            i for i in range(config.num_hidden_layers) if self.layer_types[i] == "full_attention"
        ]
        linear_layers = [i for i, kind in enumerate(self.layer_types) if kind == "linear_attention"]
        self.last_linear_layer = linear_layers[-1] if linear_layers else None

        # Initialize everything to None -> will be lazy initialized to allow multi-gpu (device_map) inference
        self.conv_states = [None for _ in range(config.num_hidden_layers)]
        self.recurrent_states = [None for _ in range(config.num_hidden_layers)]
        self.key_cache = [None for _ in range(config.num_hidden_layers)]
        self.value_cache = [None for _ in range(config.num_hidden_layers)]
        # DSA indexer keys (batch_size, seq_len, index_head_dim), stored post-rope
        # like key_cache; only populated for full-attention layers of DSA models.
        self.index_key_cache = [None for _ in range(config.num_hidden_layers)]

    def __len__(self):
        return len(self.layer_types)

    def __getitem__(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict[str, Any]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=2)

        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def update_index_k(self, index_k: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """Append the DSA indexer keys of the current tokens; returns the full (B, kv_len, D) buffer."""
        if self.index_key_cache[layer_idx] is None:
            self.index_key_cache[layer_idx] = index_k
        else:
            self.index_key_cache[layer_idx] = torch.cat([self.index_key_cache[layer_idx], index_k], dim=1)
        return self.index_key_cache[layer_idx]

    def reorder_cache(self, beam_idx: torch.LongTensor):
        """Reorders the cache for beam search, given the selected beam indices."""
        for layer_idx in range(len(self.key_cache)):
            if self.key_cache[layer_idx] is not None:
                device = self.key_cache[layer_idx].device
                beam_idx = beam_idx.to(device)
                self.key_cache[layer_idx] = self.key_cache[layer_idx].index_select(0, beam_idx)
                self.value_cache[layer_idx] = self.value_cache[layer_idx].index_select(0, beam_idx)

            if self.index_key_cache[layer_idx] is not None:
                device = self.index_key_cache[layer_idx].device
                self.index_key_cache[layer_idx] = self.index_key_cache[layer_idx].index_select(
                    0, beam_idx.to(device)
                )

            if self.conv_states[layer_idx] is not None:
                conv_state = self.conv_states[layer_idx]
                beam_idx = beam_idx.to(conv_state.device)
                self.conv_states[layer_idx] = conv_state.index_select(0, beam_idx)
                self.recurrent_states[layer_idx] = self.recurrent_states[layer_idx].index_select(0, beam_idx)

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        """Returns the sequence length of the cached states. A layer index can be optionally passed."""
        # take any layer that contains cache and not empty tensor
        layer_idx = self.transformer_layers[0] if layer_idx not in self.transformer_layers else layer_idx
        if len(self.key_cache) <= layer_idx or self.key_cache[layer_idx] is None:
            return 0
        return self.key_cache[layer_idx].shape[-2]

    def get_query_offset(self, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx)

    def get_mask_sizes(self, cache_position: torch.Tensor, layer_idx: int) -> tuple[int, int]:
        """
        Return a tuple (kv_length, kv_offset) corresponding to the length and offset that will be returned for
        the given layer at `layer_idx`.
        The masks are then prepared according to the given lengths (kv_length, kv_offset) and patterns for each layer.
        """
        kv_offset = 0
        # depending on the transformers version this receives either the
        # cache_position tensor or the plain query length
        if isinstance(cache_position, int):
            query_length = cache_position
        else:
            query_length = cache_position.shape[0]
        past_seen_tokens = self.get_seq_length(layer_idx)
        kv_length = query_length + past_seen_tokens
        return kv_length, kv_offset

    @property
    def has_previous_state(self):
        """We have a previous state if the last linear (conv) layer was already updated."""
        return (
            self.last_linear_layer is not None
            and self.conv_states[self.last_linear_layer] is not None
        )


is_fast_path_available = all(
    (causal_conv1d_fn, causal_conv1d_update, chunk_gated_delta_rule, fused_recurrent_gated_delta_rule)
)


def torch_causal_conv1d_update(
    hidden_states,
    conv_state,
    weight,
    bias=None,
    activation=None,
):
    _, hidden_size, seq_len = hidden_states.shape
    state_len = conv_state.shape[-1]

    hidden_states_new = torch.cat([conv_state, hidden_states], dim=-1).to(weight.dtype)
    conv_state.copy_(hidden_states_new[:, :, -state_len:])
    out = F.conv1d(hidden_states_new, weight.unsqueeze(1), bias, padding=0, groups=hidden_size)
    out = F.silu(out[:, :, -seq_len:])
    out = out.to(hidden_states.dtype)
    return out


def l2norm(x: torch.FloatTensor, dim: int = -1, eps: float = 1e-6):
    """Normalize along the selected dimension with an epsilon-stabilized L2 norm."""
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def torch_chunk_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
):
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    # reshape to chunks
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)

    # chunk decay
    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim).to(value)
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)

    # for each chunk
    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = (q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]).masked_fill_(mask, 0)
        v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def torch_recurrent_gated_delta_rule(
    query, key, value, g, beta, initial_state, output_final_state, use_qk_l2norm_in_kernel=False
):
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    core_attn_out = torch.zeros(batch_size, num_heads, sequence_length, v_head_dim).to(value)
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim).to(value)
        if initial_state is None
        else initial_state.to(value)
    )

    for i in range(sequence_length):
        q_t = query[:, :, i]
        k_t = key[:, :, i]
        v_t = value[:, :, i]
        g_t = g[:, :, i].exp().unsqueeze(-1).unsqueeze(-1)
        beta_t = beta[:, :, i].unsqueeze(-1)

        last_recurrent_state = last_recurrent_state * g_t
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def _apply_sigmoid_gate_fp32(hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return (hidden_states.float() * torch.sigmoid(gate.float())).to(hidden_states.dtype)


def _apply_linear_attention_padding_mask(
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
) -> torch.Tensor:
    seq_len = hidden_states.shape[1]
    if attention_mask is not None and attention_mask.dim() == 2:
        if attention_mask.shape[1] > seq_len:
            attention_mask = attention_mask[:, -seq_len:]
        if attention_mask.shape[1] == seq_len and attention_mask.shape[1] > 1:
            hidden_states = hidden_states * attention_mask[:, :, None].to(hidden_states.dtype)
    return hidden_states


def _build_gated_delta_norm(
    head_v_dim: int,
    eps: float,
    activation: str,
    zero_centered: bool = False,
) -> nn.Module:
    if FusedRMSNormGated is not None:
        return FusedRMSNormGated(
            head_v_dim,
            eps=eps,
            activation=activation,
            zero_centered=zero_centered,
        )
    return GigaChat4GatedDeltaRMSNorm(
        head_v_dim,
        eps=eps,
        activation=activation,
        zero_centered=zero_centered,
    )


class GigaChat4GatedDeltaNetWrapper(nn.Module):
    """Gated DeltaNet with the output gating configured by GigaChat 4."""

    def __init__(self, config: GigaChat4Config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads

        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.layer_idx = layer_idx
        self.activation = config.hidden_act
        self.act = ACT2FN[config.hidden_act]
        self.layer_norm_epsilon = config.rms_norm_eps

        # QKV
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
        )

        # projection of the input hidden states
        projection_size_qkvz = self.key_dim * 2 + self.value_dim * 2
        projection_size_ba = self.num_v_heads * 2
        self.in_proj_qkvz = nn.Linear(self.hidden_size, projection_size_qkvz, bias=False)
        self.in_proj_ba = nn.Linear(self.hidden_size, projection_size_ba, bias=False)

        # time step projection (discretization)
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))

        A = torch.empty(self.num_v_heads).uniform_(0, 16)
        self.A_log = nn.Parameter(torch.log(A))
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

        self.causal_conv1d_fn = causal_conv1d_fn
        self.causal_conv1d_update = causal_conv1d_update or torch_causal_conv1d_update
        self.chunk_gated_delta_rule = chunk_gated_delta_rule or torch_chunk_gated_delta_rule
        self.recurrent_gated_delta_rule = fused_recurrent_gated_delta_rule or torch_recurrent_gated_delta_rule

        if not is_fast_path_available:
            logger.warning_once(
                "The fast path is not available because one of the required library is not installed. Falling back to "
                "torch implementation. To install follow https://github.com/fla-org/flash-linear-attention#installation and"
                " https://github.com/Dao-AILab/causal-conv1d"
            )

        self.linear_gating_type = getattr(config, "linear_gating_type", "gated_rmsnorm")
        self.linear_sigmoid_gate_scale = getattr(config, "linear_sigmoid_gate_scale", 1.0)

        o_norm_eps = getattr(config, "linear_attn_o_norm_eps", None)
        if o_norm_eps is None:
            o_norm_eps = config.rms_norm_eps

        if self.linear_gating_type == "gated_rmsnorm":
            self.norm = _build_gated_delta_norm(self.head_v_dim, o_norm_eps, activation="silu")
        elif self.linear_gating_type == "gated_rmsnorm_sigmoid":
            self.norm = _build_gated_delta_norm(self.head_v_dim, o_norm_eps, activation="sigmoid")
        elif self.linear_gating_type == "gated_rmsnorm_sigmoid_zero_centered":
            self.norm = _build_gated_delta_norm(
                self.head_v_dim,
                o_norm_eps,
                activation="sigmoid",
                zero_centered=True,
            )
        elif self.linear_gating_type == "sigmoid_gate":
            self.norm = None
        else:
            raise ValueError(
                f"Unknown linear_gating_type: {self.linear_gating_type!r}. "
                "Supported: 'gated_rmsnorm', 'gated_rmsnorm_sigmoid', "
                "'gated_rmsnorm_sigmoid_zero_centered', 'sigmoid_gate'."
            )

    def fix_query_key_value_ordering(self, mixed_qkvz, mixed_ba):
        """
        Derives `query`, `key` and `value` tensors from `mixed_qkvz` and `mixed_ba`.
        """

        new_tensor_shape_qkvz = mixed_qkvz.size()[:-1] + (
            self.num_k_heads,
            2 * self.head_k_dim + 2 * self.head_v_dim * self.num_v_heads // self.num_k_heads,
        )
        new_tensor_shape_ba = mixed_ba.size()[:-1] + (self.num_k_heads, 2 * self.num_v_heads // self.num_k_heads)

        mixed_qkvz = mixed_qkvz.view(*new_tensor_shape_qkvz)
        mixed_ba = mixed_ba.view(*new_tensor_shape_ba)
        split_arg_list_qkvz = [
            self.head_k_dim,
            self.head_k_dim,
            (self.num_v_heads // self.num_k_heads * self.head_v_dim),
            (self.num_v_heads // self.num_k_heads * self.head_v_dim),
        ]
        split_arg_list_ba = [self.num_v_heads // self.num_k_heads, self.num_v_heads // self.num_k_heads]
        query, key, value, z = torch.split(mixed_qkvz, split_arg_list_qkvz, dim=3)
        b, a = torch.split(mixed_ba, split_arg_list_ba, dim=3)
        # [b, sq, ng, np/ng * hn] -> [b, sq, np, hn]
        value = value.reshape(value.size(0), value.size(1), -1, self.head_v_dim)
        z = z.reshape(z.size(0), z.size(1), -1, self.head_v_dim)
        b = b.reshape(b.size(0), b.size(1), self.num_v_heads)
        a = a.reshape(a.size(0), a.size(1), self.num_v_heads)
        return query, key, value, z, b, a

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache_params: Optional["GigaChat4DynamicCache"] = None,
        cache_position: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        # Callers using the full-attention keyword past_key_values can pass
        # the same cache object here. An explicit cache_params takes precedence.
        if cache_params is None and "past_key_values" in kwargs:
            cache_params = kwargs["past_key_values"]
        hidden_states = _apply_linear_attention_padding_mask(hidden_states, attention_mask)

        batch_size, seq_len, _ = hidden_states.shape

        has_previous_state = (
            cache_params is not None and cache_params.has_previous_state and cache_position is not None
        )
        use_recurrent_kernel = has_previous_state and seq_len == 1

        recurrent_state = None
        if cache_params is not None:
            conv_state = cache_params.conv_states[self.layer_idx]
            recurrent_state = cache_params.recurrent_states[self.layer_idx]

        projected_states_qkvz = self.in_proj_qkvz(hidden_states)
        projected_states_ba = self.in_proj_ba(hidden_states)
        query, key, value, z, b, a = self.fix_query_key_value_ordering(
            projected_states_qkvz,
            projected_states_ba,
        )
        query, key, value = (x.reshape(x.shape[0], x.shape[1], -1) for x in (query, key, value))

        mixed_qkv = torch.cat((query, key, value), dim=-1)
        mixed_qkv = mixed_qkv.transpose(1, 2)

        if has_previous_state:
            mixed_qkv = self.causal_conv1d_update(
                mixed_qkv,
                conv_state,
                self.conv1d.weight.squeeze(1),
                self.conv1d.bias,
                self.activation,
            )
        else:
            if cache_params is not None:
                conv_state = F.pad(mixed_qkv, (self.conv_kernel_size - mixed_qkv.shape[-1], 0))
                cache_params.conv_states[self.layer_idx] = conv_state
            if self.causal_conv1d_fn is not None:
                mixed_qkv = self.causal_conv1d_fn(
                    x=mixed_qkv,
                    weight=self.conv1d.weight.squeeze(1),
                    bias=self.conv1d.bias,
                    activation=self.activation,
                    seq_idx=None,
                )
            else:
                mixed_qkv = F.silu(self.conv1d(mixed_qkv)[:, :, :seq_len])

        mixed_qkv = mixed_qkv.transpose(1, 2)
        query, key, value = torch.split(
            mixed_qkv,
            [self.key_dim, self.key_dim, self.value_dim],
            dim=-1,
        )
        query = query.reshape(query.shape[0], query.shape[1], -1, self.head_k_dim)
        key = key.reshape(key.shape[0], key.shape[1], -1, self.head_k_dim)
        value = value.reshape(value.shape[0], value.shape[1], -1, self.head_v_dim)

        beta = b.sigmoid()
        # If the model is loaded in fp16, without the .float() here, A might be -inf
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        if self.num_v_heads // self.num_k_heads > 1:
            query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)

        if not use_recurrent_kernel:
            core_attn_out, last_recurrent_state = self.chunk_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=recurrent_state if has_previous_state else None,
                output_final_state=cache_params is not None,
                use_qk_l2norm_in_kernel=True,
            )
        else:
            core_attn_out, last_recurrent_state = self.recurrent_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=recurrent_state,
                output_final_state=cache_params is not None,
                use_qk_l2norm_in_kernel=True,
            )

        if cache_params is not None:
            cache_params.recurrent_states[self.layer_idx] = last_recurrent_state

        core_attn_out = self._apply_output_gate(core_attn_out, z)
        output = self.out_proj(core_attn_out)
        return output

    def _apply_output_gate(self, core_attn_out: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Apply the configured gating to the per-head linear-attention output.

        Both `core_attn_out` and `z` are shaped `(b, t, h, d)`.
        Returns a tensor shaped `(b, t, h * d)` ready to be fed into `out_proj`.
        """
        b, t = core_attn_out.shape[0], core_attn_out.shape[1]

        if self.linear_gating_type == "gated_rmsnorm":
            o_flat = core_attn_out.reshape(-1, core_attn_out.shape[-1])
            z_flat = z.reshape(-1, z.shape[-1])
            output = self.norm(o_flat, z_flat)
        elif self.linear_gating_type in ("gated_rmsnorm_sigmoid", "gated_rmsnorm_sigmoid_zero_centered"):
            o_flat = core_attn_out.reshape(-1, core_attn_out.shape[-1])
            z_flat = z.reshape(-1, z.shape[-1])
            output = self.norm(o_flat, z_flat)
            if self.linear_sigmoid_gate_scale != 1.0:
                output = output * self.linear_sigmoid_gate_scale
        else:
            # "sigmoid_gate": no norm, element-wise sigmoid over the flattened value_dim
            o_flat = core_attn_out.reshape(b, t, -1).contiguous()
            z_flat = z.reshape(b, t, -1).contiguous()
            output = _apply_sigmoid_gate_fp32(o_flat, z_flat * self.linear_sigmoid_gate_scale)

        return output.reshape(b, t, -1)


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        position_ids (`torch.Tensor`, *optional*):
            Deprecated and unused.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Unpack[TransformersKwargs],
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights


def apply_rotary_pos_emb_interleave(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    r"""
    Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        position_ids (`torch.Tensor`):
            The position indices of the tokens corresponding to the query and key tensors. For example, this can be
            used to pass offsetted position ids when working with a KV-cache.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)

    b, h, s, d = q.shape
    q = q.view(b, h, s, d // 2, 2).transpose(4, 3).reshape(b, h, s, d)

    b, h, s, d = k.shape
    k = k.view(b, h, s, d // 2, 2).transpose(4, 3).reshape(b, h, s, d)

    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def yarn_get_mscale(scale=1, mscale=1):
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def resolve_norm_class(norm_type: str) -> type[nn.Module]:
    if norm_type == "LlamaRMSNorm":
        return GigaChat4RMSNorm
    if norm_type == "ZeroCenteredRMSNorm":
        return GigaChat4ZeroCenteredRMSNorm
    if norm_type == "ZeroCenteredGatedNorm":
        return GigaChat4ZeroCenteredGatedNorm
    if norm_type == "GatedNorm":
        return GigaChat4GatedNorm
    raise ValueError(
        "Unknown norm type "
        f"`{norm_type}`. Available values: LlamaRMSNorm, ZeroCenteredGatedNorm, ZeroCenteredRMSNorm, GatedNorm."
    )


def build_norm(config: GigaChat4Config, hidden_size: int) -> nn.Module:
    norm_class = resolve_norm_class(getattr(config, "norm_type", "LlamaRMSNorm"))
    return norm_class(
        hidden_size,
        eps=config.rms_norm_eps,
        layernorm_gating_weight=getattr(config, "layernorm_gating_weight", 2.0),
    )


class GigaChat4DSAIndexer(nn.Module):
    """DSA lightning indexer: scores (query, key) pairs and selects the top-k KV
    positions each query may attend to.

    The indexer uses:
      * the key norm is a plain RMSNorm chosen INDEPENDENTLY of the model-wide
        norm_type (configured by `indexer_norm_type`);
      * non-interleaved rope on the first qk_rope_head_dim dims of q and k;
      * score(t, s) = sum_h [w_h(t) * n_heads^-0.5] * relu(q_h(t) . k(s)) * head_dim^-0.5.
    """

    # Bounds the (B, q_block, n_heads, kv_len) score intermediate.
    _Q_BLOCK = 256

    def __init__(self, config: GigaChat4Config):
        super().__init__()
        if config.index_n_heads is None or config.index_head_dim is None:
            raise ValueError(
                "index_n_heads and index_head_dim are required when index_topk is set"
            )
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.rope_head_dim = config.qk_rope_head_dim
        self.index_topk = config.index_topk
        q_input_dim = config.hidden_size if config.q_lora_rank is None else config.q_lora_rank
        self.wq_b = nn.Linear(
            q_input_dim,
            self.n_heads * self.head_dim,
            bias=False,
        )
        self.wk = nn.Linear(config.hidden_size, self.head_dim, bias=False)
        indexer_norm_type = getattr(config, "indexer_norm_type", None) or "LlamaRMSNorm"
        self.k_norm = resolve_norm_class(indexer_norm_type)(
            self.head_dim, eps=getattr(config, "indexer_norm_eps", None) or 1e-6
        )
        self.weights_proj = nn.Linear(config.hidden_size, self.n_heads, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        q_input: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project the current tokens.

        Returns roped q (B, S, H, D), roped k (B, S, D) and pre-scaled head
        weights (B, S, H). `q_input` is the same (alpha_q-scaled) query latent
        the main attention consumes.
        """
        bsz, seq_len = hidden_states.shape[:-1]
        cos, sin = position_embeddings
        q = self.wq_b(q_input).view(bsz, seq_len, self.n_heads, self.head_dim)
        k = self.k_norm(self.wk(hidden_states))
        q_rot, q_pass = torch.split(q, [self.rope_head_dim, self.head_dim - self.rope_head_dim], dim=-1)
        k_rot, k_pass = torch.split(k, [self.rope_head_dim, self.head_dim - self.rope_head_dim], dim=-1)
        # The indexer uses non-interleaved RoPE regardless of rope_interleave.
        q_rot, k_rot = apply_rotary_pos_emb(
            q_rot.transpose(1, 2), k_rot.unsqueeze(1), cos, sin
        )
        q = torch.cat([q_rot.transpose(1, 2), q_pass], dim=-1)
        k = torch.cat([k_rot.squeeze(1), k_pass], dim=-1)
        weights = self.weights_proj(hidden_states) * self.n_heads**-0.5
        return q, k, weights

    def compute_scores(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        weights: torch.Tensor,
        eligible: torch.Tensor,
    ) -> torch.Tensor:
        """Index scores (B, Sq, Sk) in fp32; ineligible (non-causal/padding) keys are -inf."""
        bsz, q_len = q.shape[:2]
        kv_len = k.shape[1]
        scale = self.head_dim**-0.5
        weights = weights.float()
        scores = q.new_empty((bsz, q_len, kv_len), dtype=torch.float32)
        for q0 in range(0, q_len, self._Q_BLOCK):
            q_blk = slice(q0, min(q0 + self._Q_BLOCK, q_len))
            logits = F.relu(torch.einsum("bqhd,bkd->bqhk", q[:, q_blk], k)).float()
            scores[:, q_blk] = torch.einsum("bqhk,bqh->bqk", logits, weights[:, q_blk]) * scale
        return scores.masked_fill(~eligible, float("-inf"))

    def build_index_mask(self, scores: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Additive attention mask (B, 1, Sq, Sk): 0 on the selected top-k keys, min elsewhere.

        A query with fewer than top-k eligible keys keeps only the eligible ones
        selected (-inf score entries picked up by topk stay masked).
        """
        bsz, q_len, kv_len = scores.shape
        topk = min(self.index_topk, kv_len)
        top_scores, top_idx = scores.topk(topk, dim=-1)
        fmin = torch.finfo(dtype).min
        src = torch.where(
            top_scores > float("-inf"),
            torch.zeros_like(top_scores, dtype=dtype),
            torch.full_like(top_scores, fmin, dtype=dtype),
        )
        mask = scores.new_full((bsz, q_len, kv_len), fmin, dtype=dtype)
        mask.scatter_(-1, top_idx, src)
        return mask.unsqueeze(1)


class GigaChat4Attention(nn.Module):
    """Multi-head latent attention with an optional DSA indexer."""

    def __init__(self, config: GigaChat4Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.attention_dropout = config.attention_dropout
        self.num_heads = config.num_attention_heads
        self.rope_theta = config.rope_theta
        self.q_lora_rank = config.q_lora_rank
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.v_head_dim = config.v_head_dim
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_head_dim = config.qk_head_dim

        self.is_causal = True

        self.use_mla_scaling_factor = bool(getattr(config, "use_mla_scaling_factor", False))
        q_hidden_dim = config.hidden_size if self.q_lora_rank is None else self.q_lora_rank
        kv_hidden_dim = config.hidden_size if self.kv_lora_rank is None else self.kv_lora_rank
        if self.use_mla_scaling_factor:
            self.alpha_q = math.sqrt(config.hidden_size / q_hidden_dim)
            self.alpha_kv = math.sqrt(config.hidden_size / kv_hidden_dim)
        else:
            self.alpha_q = 1.0
            self.alpha_kv = 1.0

        if self.q_lora_rank is None:
            self.q_proj = nn.Linear(
                config.hidden_size,
                self.num_heads * self.qk_head_dim,
                bias=False,
            )
        else:
            self.q_a_proj = nn.Linear(config.hidden_size, config.q_lora_rank, bias=config.attention_bias)
            self.q_a_layernorm = build_norm(config, config.q_lora_rank)
            self.q_b_proj = nn.Linear(config.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False)

        self.kv_a_proj_with_mqa = nn.Linear(
            config.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=config.attention_bias,
        )
        self.kv_a_layernorm = build_norm(config, self.kv_lora_rank)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )

        self.use_dsa = config.is_dsa_attention_layer(layer_idx)
        if self.use_dsa:
            self.indexer = GigaChat4DSAIndexer(config)

        self.o_proj = nn.Linear(
            self.num_heads * self.v_head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )

        self.scaling = self.qk_head_dim ** (-0.5)
        if self.config.rope_scaling is not None:
            mscale_all_dim = self.config.rope_scaling.get("mscale_all_dim", 0)
            if mscale_all_dim:
                scaling_factor = self.config.rope_scaling["factor"]
                mscale = yarn_get_mscale(scaling_factor, mscale_all_dim)
                self.scaling = self.scaling * mscale * mscale

        self.gated_attention = getattr(config, "gated_attention", False)
        if self.gated_attention:
            self.gate_proj = nn.Linear(
                config.hidden_size,
                self.num_heads * self.v_head_dim,
                bias=False,
            )

    def _dsa_attention_mask(
        self,
        hidden_states: torch.Tensor,
        q_input: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache],
        cache_position: torch.LongTensor,
        kv_len: int,
    ) -> torch.Tensor:
        """Fold the DSA indexer's per-query top-k selection into the additive attention mask."""
        if self.config._attn_implementation not in ("eager", "sdpa"):
            raise ValueError(
                "DSA top-k attention builds an additive attention mask and supports only "
                f"eager/sdpa attention implementations, got {self.config._attn_implementation}"
            )
        idx_q, idx_k, idx_w = self.indexer(hidden_states, q_input, position_embeddings)
        if past_key_values is not None:
            if not hasattr(past_key_values, "update_index_k"):
                raise TypeError(
                    "DSA layers with use_cache=True require GigaChat4DynamicCache, "
                    f"got {type(past_key_values).__name__} (no indexer key cache)"
                )
            idx_k = past_key_values.update_index_k(idx_k, self.layer_idx)
        idx_k = idx_k[:, :kv_len]
        bsz, q_len = idx_q.shape[:2]
        base_mask = attention_mask[:, :, :, :kv_len] if attention_mask is not None else None
        if base_mask is None:
            key_pos = torch.arange(kv_len, device=idx_q.device)
            eligible = (key_pos[None, None, :] <= cache_position[None, :, None]).expand(bsz, -1, -1)
        elif base_mask.dtype == torch.bool:
            # sdpa-style mask: True = attend
            eligible = base_mask[:, 0]
        else:
            # additive float mask: 0 = attend; already carries causality and padding
            eligible = base_mask[:, 0] == 0
        scores = self.indexer.compute_scores(idx_q, idx_k, idx_w, eligible)
        dsa_mask = self.indexer.build_index_mask(scores, idx_q.dtype)
        if base_mask is not None:
            if base_mask.dtype == torch.bool:
                dsa_mask = dsa_mask.masked_fill(~base_mask, torch.finfo(dsa_mask.dtype).min)
            else:
                dsa_mask = base_mask + dsa_mask
        return dsa_mask

    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[tuple[torch.Tensor]]]:
        batch_size, seq_length = hidden_states.shape[:-1]
        query_shape = (batch_size, seq_length, -1, self.qk_head_dim)
        key_shape = (batch_size, seq_length, -1, self.qk_nope_head_dim + self.v_head_dim)

        if self.q_lora_rank is None:
            # alpha_q == 1.0 when q_lora_rank is None, so the indexer consumes raw hidden states
            dsa_q_input = hidden_states
            q_states = self.alpha_q * self.q_proj(hidden_states)
        else:
            q_latent = self.q_a_layernorm(self.q_a_proj(hidden_states))
            # the indexer shares the alpha_q-scaled query latent
            dsa_q_input = self.alpha_q * q_latent
            q_states = self.q_b_proj(dsa_q_input)
        q_states = q_states.view(query_shape).transpose(1, 2)
        q_pass, q_rot = torch.split(q_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        k_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        k_pass = self.kv_a_layernorm(k_pass)
        k_pass = self.kv_b_proj(self.alpha_kv * k_pass).view(key_shape).transpose(1, 2)
        k_pass, value_states = torch.split(k_pass, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)

        k_rot = k_rot.view(batch_size, 1, seq_length, self.qk_rope_head_dim)

        cos, sin = position_embeddings
        if self.config.rope_interleave:
            q_rot, k_rot = apply_rotary_pos_emb_interleave(q_rot, k_rot, cos, sin)
        else:
            q_rot, k_rot = apply_rotary_pos_emb(q_rot, k_rot, cos, sin)
        k_rot = k_rot.expand(*k_pass.shape[:-1], -1)

        query_states = torch.cat((q_pass, q_rot), dim=-1)
        key_states = torch.cat((k_pass, k_rot), dim=-1)

        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(
                key_states,
                value_states,
                self.layer_idx,
                cache_kwargs,
            )

        if self.use_dsa:
            attention_mask = self._dsa_attention_mask(
                hidden_states,
                dsa_q_input,
                position_embeddings,
                attention_mask,
                past_key_values,
                cache_position,
                key_states.shape[-2],
            )

        if self.config._attn_implementation == "flash_attention_2" and self.qk_head_dim != self.v_head_dim:
            value_states = F.pad(value_states, [0, self.qk_head_dim - self.v_head_dim])

        attention_interface: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )

        if self.config._attn_implementation == "flash_attention_2" and self.qk_head_dim != self.v_head_dim:
            attn_output = attn_output[:, :, :, : self.v_head_dim]

        attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
        if self.gated_attention:
            attn_output = _apply_sigmoid_gate_fp32(attn_output, self.gate_proj(hidden_states))
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


class GigaChat4TopkRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts
        self.routed_scaling_factor = config.routed_scaling_factor
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob

        self.weight = nn.Parameter(torch.empty((self.n_routed_experts, config.hidden_size)))
        self.register_buffer("e_score_correction_bias", torch.zeros(self.n_routed_experts))

    @torch.no_grad()
    def get_topk_indices(self, scores):
        scores_for_choice = scores.view(-1, self.n_routed_experts) + self.e_score_correction_bias.unsqueeze(0)
        group_scores = (
            scores_for_choice.view(-1, self.n_group, self.n_routed_experts // self.n_group)
            .topk(2, dim=-1)[0]
            .sum(dim=-1)
        )
        group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(-1, self.n_group, self.n_routed_experts // self.n_group)
            .reshape(-1, self.n_routed_experts)
        )
        scores_for_choice = scores_for_choice.masked_fill(~score_mask.bool(), 0.0)
        topk_indices = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)[1]
        return topk_indices

    def forward(self, hidden_states):
        hidden_states = hidden_states.view(-1, self.config.hidden_size)
        router_logits = F.linear(hidden_states.type(torch.float32), self.weight.type(torch.float32))
        scores = router_logits.sigmoid()
        topk_indices = self.get_topk_indices(scores)
        topk_weights = scores.gather(1, topk_indices)
        if self.norm_topk_prob:
            denominator = topk_weights.sum(dim=-1, keepdim=True) + 1e-20
            topk_weights /= denominator
        topk_weights = topk_weights * self.routed_scaling_factor
        return topk_indices, topk_weights


class GigaChat4MLP(nn.Module):
    """MLP with optional hard SwiGLU activation clipping.

    When ``config.swiglu_limit > 0``, gate is clamped to ``<= L``
    (upper-only, since silu makes large negative values vanish anyway) and up
    to ``[-L, L]`` (symmetric) before the SwiGLU product. ``swiglu_limit = 0.0``
    disables clipping (default).
    """

    def __init__(self, config, hidden_size=None, intermediate_size=None):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size if hidden_size is None else hidden_size
        self.intermediate_size = config.intermediate_size if intermediate_size is None else intermediate_size

        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        L = float(self.config.swiglu_limit or 0.0)
        if L > 0:
            gate = gate.clamp(max=L)
            up = up.clamp(-L, L)
        return self.down_proj(self.act_fn(gate) * up)


class GigaChat4MoE(nn.Module):
    """
    A mixed expert module containing shared experts.
    """

    def __init__(self, config: GigaChat4Config):
        super().__init__()
        self.config = config
        self.experts = nn.ModuleList(
            [
                GigaChat4MLP(config, intermediate_size=config.moe_intermediate_size)
                for _ in range(config.n_routed_experts)
            ]
        )
        self.gate = GigaChat4TopkRouter(config)
        self.shared_experts = GigaChat4MLP(
            config=config, intermediate_size=config.moe_intermediate_size * config.n_shared_experts
        )
        self.use_shared_expert_sigmoid = bool(getattr(config, "use_shared_expert_sigmoid", False))
        if self.use_shared_expert_sigmoid:
            self.shared_expert_sigmoid = nn.Linear(config.hidden_size, 1, bias=False)

    def moe(self, hidden_states: torch.Tensor, topk_indices: torch.Tensor, topk_weights: torch.Tensor):
        """Compute routed experts locally without expert parallelism."""
        final_hidden_states = torch.zeros_like(hidden_states, dtype=topk_weights.dtype)
        expert_mask = torch.nn.functional.one_hot(topk_indices, num_classes=len(self.experts))
        expert_mask = expert_mask.permute(2, 0, 1)

        for expert_idx in range(len(self.experts)):
            expert = self.experts[expert_idx]
            mask = expert_mask[expert_idx]
            token_indices, weight_indices = torch.where(mask)

            if token_indices.numel() > 0:
                expert_weights = topk_weights[token_indices, weight_indices]
                expert_input = hidden_states[token_indices]
                expert_output = expert(expert_input)
                weighted_output = expert_output * expert_weights.unsqueeze(-1)
                final_hidden_states.index_add_(0, token_indices, weighted_output)

        # Each token accumulates the weighted outputs of its selected experts.
        return final_hidden_states.type(hidden_states.dtype)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residuals = hidden_states
        orig_shape = hidden_states.shape
        topk_indices, topk_weights = self.gate(hidden_states)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        hidden_states = self.moe(hidden_states, topk_indices, topk_weights).view(*orig_shape)
        shared_states = self.shared_experts(residuals)
        if self.use_shared_expert_sigmoid:
            shared_states = _apply_sigmoid_gate_fp32(
                shared_states,
                self.shared_expert_sigmoid(residuals),
            )
        hidden_states = hidden_states + shared_states
        return hidden_states


class GigaChat4DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: GigaChat4Config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size

        if layer_idx >= config.first_k_dense_replace:
            self.mlp = GigaChat4MoE(config)
        else:
            self.mlp = GigaChat4MLP(config)

        self.input_layernorm = GigaChat4RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = GigaChat4RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        layernorm_type = getattr(config, "layernorm_type", "pre")
        self._use_pre_layernorm = layernorm_type in {"pre", "pre_post"}
        self._use_post_layernorm = layernorm_type in {"post", "pre_post"}

        if self._use_pre_layernorm:
            self.input_layernorm = build_norm(config, config.hidden_size)
            self.post_attention_layernorm = build_norm(config, config.hidden_size)

        if self._use_post_layernorm:
            self.post_self_attn_layernorm = build_norm(config, config.hidden_size)
            self.post_feedforward_layernorm = build_norm(config, config.hidden_size)

        self.layer_type = config.layer_types[layer_idx]
        if layer_idx in config.full_attention_layers:
            self.self_attn = GigaChat4Attention(config=config, layer_idx=layer_idx)
        else:
            if config.linear_attention_type != "GigaChat4GatedDeltaNet":
                raise ValueError(f"Unsupported linear_attention_type: {config.linear_attention_type!r}")
            self.self_attn = GigaChat4GatedDeltaNetWrapper(config=config, layer_idx=layer_idx)

    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,  # necessary, but kept here for BC
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        if self._use_pre_layernorm:
            hidden_states = self.input_layernorm(hidden_states)

        # Linear Attention
        if self.layer_type == "linear_attention":
            linear_attention_mask = padding_mask
            if linear_attention_mask is None and attention_mask is not None and attention_mask.dim() == 2:
                linear_attention_mask = attention_mask
            hidden_states = self.self_attn(
                hidden_states=hidden_states,
                cache_params=past_key_values,
                cache_position=cache_position,
                attention_mask=linear_attention_mask,
            )
        # Full Attention
        else:
            hidden_states, _ = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        if self._use_post_layernorm:
            hidden_states = self.post_self_attn_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        if self._use_pre_layernorm:
            hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        if self._use_post_layernorm:
            hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class GigaChat4RotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor  # fix linting for `register_buffer`

    def __init__(self, config: GigaChat4Config, device=None):
        super().__init__()
        # BC: "rope_type" was originally "type"
        if hasattr(config, "rope_scaling") and isinstance(config.rope_scaling, dict):
            self.rope_type = config.rope_scaling.get("rope_type", config.rope_scaling.get("type"))
        else:
            self.rope_type = "default"
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config
        self.rope_init_fn = (
            self.compute_default_rope_parameters
            if self.rope_type == "default"
            else ROPE_INIT_FUNCTIONS[self.rope_type]
        )
        inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = self.inv_freq

    @staticmethod
    def compute_default_rope_parameters(config, device=None, seq_len=None):
        dim = config.qk_rope_head_dim
        inv_freq = 1.0 / (
            config.rope_theta
            ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim)
        )
        return inv_freq, 1.0

    @torch.no_grad()
    @dynamic_rope_update  # power user: used with advanced RoPE types (e.g. dynamic rope)
    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class GigaChat4PreTrainedModel(PreTrainedModel):
    config: GigaChat4Config
    config_class = GigaChat4Config
    base_model_prefix = "model"
    _is_stateful = True
    supports_gradient_checkpointing = True
    _no_split_modules = ["GigaChat4DecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _can_compile_fullgraph = False
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": GigaChat4DecoderLayer,
        "attentions": GigaChat4Attention,
    }

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, GigaChat4TopkRouter):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)


class GigaChat4Model(GigaChat4PreTrainedModel):
    def __init__(self, config: GigaChat4Config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [GigaChat4DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = build_norm(config, config.hidden_size)
        self.rotary_emb = GigaChat4RotaryEmbedding(config=config)
        self.gradient_checkpointing = False

        # Initialize weights and apply final processing
        self.post_init()

    @can_return_tuple
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds: torch.Tensor = self.embed_tokens(input_ids)

        use_cache = self.config.use_cache if use_cache is None else use_cache
        if use_cache and past_key_values is None:
            past_key_values = GigaChat4DynamicCache(config=self.config)
        if past_key_values is not None and not isinstance(
            past_key_values, GigaChat4DynamicCache
        ):
            raise TypeError("past_key_values must be a GigaChat4DynamicCache")
        if not use_cache:
            past_key_values = None

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position: torch.Tensor = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        mask_kwargs = (
            {"inputs_embeds": inputs_embeds}
            if _CAUSAL_MASK_USES_INPUTS_EMBEDS
            else {"input_embeds": inputs_embeds, "cache_position": cache_position}
        )
        causal_mask = create_causal_mask(
            config=self.config,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=position_ids,
            **mask_kwargs,
        )
        padding_mask = attention_mask if attention_mask is not None and attention_mask.dim() == 2 else None

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                padding_mask=padding_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )


class GigaChat4ForCausalLM(GigaChat4PreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _tp_plan = {"lm_head": "colwise_rep"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}
    config_class = GigaChat4Config

    @classmethod
    def _supports_default_dynamic_cache(cls) -> bool:
        return False

    def __init__(self, config: GigaChat4Config):
        super().__init__(config)
        self.model = GigaChat4Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    @can_return_tuple
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        outputs = self.model(
            return_dict=True,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=kwargs.pop("cache_position", None),
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])
        if (final_logit_softcapping := self.config.final_logit_softcapping) is not None:
            logits_dtype = logits.dtype
            logits = logits.float() / final_logit_softcapping
            logits = torch.tanh(logits)
            logits = (logits * final_logit_softcapping).to(dtype=logits_dtype)

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


GigaChat4Model.register_for_auto_class("AutoModel")
GigaChat4ForCausalLM.register_for_auto_class("AutoModelForCausalLM")

__all__ = ["GigaChat4PreTrainedModel", "GigaChat4Model", "GigaChat4ForCausalLM"]
