from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Tuple
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


# ===========================================================================
# Configuration
# ===========================================================================
@dataclass
class ModelConfig:
    """Model hyper-parameters.

    Each decoder layer has full-sequence causal attention, one MoA block and a
    shared FFN.  The layout is a layer cake S+R[N]+S+...+R[N]+S, with one more
    shared anchor than routed blocks.  The router orders all N layers inside
    each R block, and every layer executes exactly once.
    """

    vocab_size: int = 6400
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 4
    n_experts: int = 8
    top_k: int = 2
    max_seq_len: int = 4096
    moe_ratio: int = 4

    moe_aux_coef: float = 1e-2
    aux_mean: bool = True

    layer_hops: Optional[int] = None
    layer_router_temperature: float = 1.0
    layer_router_input: str = "mean"
    layer_gumbel: bool = True
    auto_anchor_layers: bool = True
    num_routed_blocks: int = 1
    linear_routed_attention: bool = True
    linear_attention_chunk_size: int = 512
    layer_balance_coef: float = 5e-2
    layer_history_decay: float = 0.9
    anchor_layers: Tuple[int, ...] = ()
    anchor_after_hops: Optional[Tuple[int, ...]] = None
    static_layers: bool = False

    norm_eps: float = 1e-6
    final_norm: bool = False
    final_norm_init: float = 1.0
    logit_softcap: float = 0.0

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be > 0")
        if self.d_model <= 0 or self.n_heads <= 0:
            raise ValueError("d_model and n_heads must be > 0")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.d_model < self.n_heads:
            raise ValueError("d_model must be >= n_heads")
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for pairwise RoPE")
        if self.n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        if self.n_experts < 1:
            raise ValueError("n_experts must be >= 1")
        if not (1 <= self.top_k <= self.n_experts):
            raise ValueError("require 1 <= top_k <= n_experts")
        if self.max_seq_len < 1:
            raise ValueError("max_seq_len must be >= 1")
        if self.moe_ratio < 1:
            raise ValueError("moe_ratio must be >= 1")
        if self.layer_hops is None:
            self.layer_hops = 2 * self.n_layers
        if self.num_routed_blocks < 1:
            raise ValueError("num_routed_blocks must be >= 1")
        if self.layer_hops < 1:
            raise ValueError("layer_hops must be >= 1")
        if self.layer_router_temperature <= 0:
            raise ValueError("layer_router_temperature must be > 0")
        if self.layer_router_input not in ("mean", "last"):
            raise ValueError("layer_router_input must be 'mean' or 'last'")
        if self.linear_attention_chunk_size < 1:
            raise ValueError("linear_attention_chunk_size must be >= 1")
        if self.layer_balance_coef < 0:
            raise ValueError("layer balance coefficient must be >= 0")
        if not 0.0 <= self.layer_history_decay < 1.0:
            raise ValueError("layer history decay must be in [0, 1)")
        if self.final_norm_init <= 0:
            raise ValueError("final_norm_init must be > 0")
        if self.logit_softcap < 0:
            raise ValueError("logit_softcap must be >= 0")

        self.anchor_layers = tuple(int(i) for i in self.anchor_layers)
        if self.auto_anchor_layers and not self.static_layers:
            if not self.anchor_layers:
                shared_count = self.num_routed_blocks + 1
                remaining = self.n_layers - shared_count
                if remaining < self.num_routed_blocks:
                    raise ValueError("not enough layers for S+R[N]+...+S")
                if remaining % self.num_routed_blocks:
                    raise ValueError("routed layers must divide evenly across R blocks")
                per_block = remaining // self.num_routed_blocks
                anchors = []
                cursor = 0
                for _ in range(self.num_routed_blocks):
                    anchors.append(cursor)
                    cursor += 1 + per_block
                anchors.append(cursor)
                self.anchor_layers = tuple(anchors)
        elif self.num_routed_blocks > 1:
            raise ValueError("multiple R blocks require automatic S-layer placement")
        if len(set(self.anchor_layers)) != len(self.anchor_layers):
            raise ValueError("anchor_layers must not contain duplicates")
        if any(i < 0 or i >= self.n_layers for i in self.anchor_layers):
            raise ValueError("anchor layer index out of range")
        if tuple(sorted(self.anchor_layers)) != self.anchor_layers:
            raise ValueError("anchor_layers must be in ascending order")
        if len(self.anchor_layers) >= self.n_layers and not self.static_layers:
            raise ValueError("at least one non-anchor layer is required for routing")

        if self.anchor_after_hops is not None:
            self.anchor_after_hops = tuple(int(i) for i in self.anchor_after_hops)
        if self.anchor_layers:
            if self.anchor_after_hops is None:
                if self.auto_anchor_layers:
                    boundaries = [0]
                    cumulative = 0
                    for block_hops in self.routed_block_hops:
                        cumulative += block_hops
                        boundaries.append(cumulative)
                    self.anchor_after_hops = tuple(boundaries)
                else:
                    routed_count = self.n_layers - len(self.anchor_layers)
                    if self.layer_hops == routed_count:
                        self.anchor_after_hops = tuple(
                            sum(layer_id < anchor for layer_id in self.routed_layer_ids)
                            for anchor in self.anchor_layers
                        )
                    elif len(self.anchor_layers) == 1:
                        self.anchor_after_hops = (self.layer_hops,)
                    else:
                        self.anchor_after_hops = tuple(
                            round(i * self.layer_hops / (len(self.anchor_layers) - 1))
                            for i in range(len(self.anchor_layers))
                        )
            if len(self.anchor_after_hops) != len(self.anchor_layers):
                raise ValueError("anchor_after_hops must match anchor_layers")
            if any(i < 0 or i > sum(self.routed_block_hops) for i in self.anchor_after_hops):
                raise ValueError("anchor_after_hops must be within the routed block boundaries")
            if tuple(sorted(self.anchor_after_hops)) != self.anchor_after_hops:
                raise ValueError("anchor_after_hops must be nondecreasing")
        elif self.anchor_after_hops is not None:
            raise ValueError("anchor_after_hops requires anchor_layers")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def moe_hidden(self) -> int:
        return self.d_model * self.moe_ratio

    @property
    def moe_coef(self) -> float:
        return self.moe_aux_coef / self.n_layers if self.aux_mean else self.moe_aux_coef

    @property
    def routed_layer_ids(self) -> Tuple[int, ...]:
        anchors = set(self.anchor_layers)
        return tuple(i for i in range(self.n_layers) if i not in anchors)

    @property
    def layers_per_routed_block(self) -> int:
        if self.num_routed_blocks == 1:
            return len(self.routed_layer_ids)
        return (self.n_layers - self.num_routed_blocks - 1) // self.num_routed_blocks

    @property
    def routed_block_layer_ids(self) -> Tuple[Tuple[int, ...], ...]:
        if self.num_routed_blocks == 1:
            return (self.routed_layer_ids,)
        blocks = []
        cursor = 0
        per_block = self.layers_per_routed_block
        for _ in range(self.num_routed_blocks):
            cursor += 1
            blocks.append(tuple(range(cursor, cursor + per_block)))
            cursor += per_block
        return tuple(blocks)

    @property
    def routed_block_hops(self) -> Tuple[int, ...]:
        return tuple(self.layers_per_routed_block for _ in range(self.num_routed_blocks))

    @property
    def total_layer_executions(self) -> int:
        return self.n_layers

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        """Rebuild a config, preserving legacy router behavior when absent."""
        names = {f.name for f in cls.__dataclass_fields__.values()}
        values = {k: v for k, v in data.items() if k in names}
        values.setdefault("layer_router_input", "last")
        values.setdefault("layer_gumbel", False)
        values.setdefault("auto_anchor_layers", False)
        values.setdefault("num_routed_blocks", 1)
        values.setdefault("linear_routed_attention", False)
        values.setdefault("linear_attention_chunk_size", 512)
        values.setdefault("layer_balance_coef", 5e-2)
        values.setdefault("layer_history_decay", 0.9)
        return cls(**values)


# ===========================================================================
# Normalisation and position encoding
# ===========================================================================
class RMSNorm(nn.Module):
    """RMSNorm over the last dimension, with fp32 statistics."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        return xf * rstd * self.weight.float()


class RotaryEmbedding(nn.Module):
    """Pairwise RoPE: ``(x[2i], x[2i+1])`` rotated by ``pos * theta**(-2i/D)``.

    Used on q/k inside every decoder layer.  ``forward`` accepts any leading
    shape, e.g. ``(N, H, Dh)`` for q/k, as long as ``positions`` matches the
    leading dimensions (a 1-D ``positions`` broadcasts over heads).
    """

    def __init__(self, dim: int, max_seq_len: int, theta: float = 10000.0):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("RoPE dim must be even")
        self.dim = int(dim)
        self.max_seq_len = int(max_seq_len)
        inv_freq = theta ** (
            -torch.arange(0, self.dim, 2, dtype=torch.float32) / self.dim
        )
        angles = torch.outer(
            torch.arange(self.max_seq_len, dtype=torch.float32), inv_freq
        )
        self.register_buffer("cos_cached", angles.cos(), persistent=False)
        self.register_buffer("sin_cached", angles.sin(), persistent=False)

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        if positions.numel() == 0:
            return x
        if int(positions.max()) >= self.max_seq_len:
            raise ValueError(
                f"position {int(positions.max())} >= max_seq_len {self.max_seq_len}"
            )
        cos = self.cos_cached[positions].to(dtype=x.dtype)
        sin = self.sin_cached[positions].to(dtype=x.dtype)
        # (N,) positions + (N, H, Dh) q/k -> broadcast over the head axis.
        while cos.dim() < x.dim():
            cos = cos.unsqueeze(-2)
            sin = sin.unsqueeze(-2)
        x0, x1 = x[..., 0::2], x[..., 1::2]
        return torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1).flatten(
            -2
        )


# ===========================================================================
# Load balancing
# ===========================================================================
def balance_loss(
    scores: torch.Tensor,
    assignment: torch.Tensor,
    n_options: int,
    coef: float,
) -> torch.Tensor:
    """Load-balance auxiliary loss.

    ``loss = n_options * sum_o(frac_o * mean_tokens(scores[t, o])) * coef``

    ``assignment`` holds one option id per token-slot (MoA top-k
    assignments).  The loss only differentiates through ``scores``.
    """
    counts = torch.bincount(assignment, minlength=n_options).to(scores.dtype)
    frac = counts / assignment.numel()
    return n_options * (frac * scores.mean(dim=0)).sum() * coef


# ===========================================================================
# Full-sequence causal attention
# ===========================================================================
class CausalAttention(nn.Module):
    """Plain multi-head causal attention over the full token sequence.

    Runs on the layer input in token order.  RoPE is applied to ``q`` and
    ``k`` here, using the token positions inside the window.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, rope: RotaryEmbedding) -> torch.Tensor:
        """x: (B, L, D) -> (B, L, D) causal attention output."""
        batch, seq_len, _ = x.shape
        qkv = self.qkv(x).view(batch, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # each (B, H, L, Dh)

        # Positions cover the sequence axis; batch/head axes broadcast.
        positions = torch.arange(seq_len, device=x.device)
        positions = positions.view(1, 1, seq_len).expand(batch, self.n_heads, seq_len)
        q = rope(q, positions)
        k = rope(k, positions)

        ao = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(ao.transpose(1, 2).reshape(batch, seq_len, -1))


class LinearAttention(nn.Module):
    """Chunked causal linear attention with an ELU+1 feature map."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.chunk_size = cfg.linear_attention_chunk_size
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, rope: RotaryEmbedding) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        qkv = self.qkv(x).view(batch, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q = (F.elu(q.float()) + 1.0)
        k = (F.elu(k.float()) + 1.0)
        v = v.float()

        summary = q.new_zeros(batch, self.n_heads, self.head_dim, self.head_dim)
        normalizer = q.new_zeros(batch, self.n_heads, self.head_dim)
        outputs = []
        for start in range(0, seq_len, self.chunk_size):
            end = min(start + self.chunk_size, seq_len)
            q_chunk = q[:, :, start:end]
            k_chunk = k[:, :, start:end]
            v_chunk = v[:, :, start:end]
            kv = torch.einsum("bhld,bhle->bhlde", k_chunk, v_chunk)
            cumulative_kv = summary.unsqueeze(2) + torch.cumsum(kv, dim=2)
            cumulative_normalizer = normalizer.unsqueeze(2) + torch.cumsum(
                k_chunk.sum(dim=-1), dim=2
            ).unsqueeze(-1)
            numerator = torch.einsum(
                "bhld,bhlde->bhle", q_chunk, cumulative_kv
            )
            denominator = (q_chunk * cumulative_normalizer).sum(dim=-1)
            outputs.append(numerator / denominator.unsqueeze(-1).clamp_min(1e-6))
            summary = summary + kv.sum(dim=2)
            normalizer = normalizer + k_chunk.sum(dim=2)

        out = torch.cat(outputs, dim=2).to(dtype=x.dtype)
        return self.out(out.transpose(1, 2).reshape(batch, seq_len, -1))


# ===========================================================================
# Inter-layer sparse router
# ===========================================================================
class LayerRouter(nn.Module):
    """Per-sequence router over decoder layers.

    The router consumes a full-sequence latent summary, the previously selected
    layer, and the current position.  At each position it scores only the layers
    that remain in the block and selects exactly one of them.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.n_layers = cfg.n_layers
        self.temperature = cfg.layer_router_temperature
        self.num_routed_blocks = cfg.num_routed_blocks
        self.proj = nn.Linear(cfg.d_model, cfg.n_layers, bias=True)
        self.layer_embedding = nn.Embedding(cfg.n_layers + 1, cfg.d_model)
        self.position_embedding = nn.Embedding(
            cfg.layers_per_routed_block, cfg.d_model
        )
        self.transition_bias = nn.Parameter(torch.zeros(cfg.n_layers + 1, cfg.n_layers))
        self.block_embedding = (
            nn.Embedding(cfg.num_routed_blocks, cfg.d_model)
            if cfg.num_routed_blocks > 1
            else None
        )
        self.register_buffer(
            "route_history",
            torch.zeros(
                cfg.num_routed_blocks,
                cfg.layers_per_routed_block,
                cfg.n_layers,
            ),
            persistent=True,
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.layer_embedding.weight)
        nn.init.zeros_(self.position_embedding.weight)
        if self.block_embedding is not None:
            nn.init.zeros_(self.block_embedding.weight)
        with torch.no_grad():
            self.transition_bias.zero_()
            self.route_history.zero_()
            for block_id, layer_ids in enumerate(self.cfg.routed_block_layer_ids):
                self.route_history[block_id, :, list(layer_ids)] = 1.0 / len(layer_ids)

    def logits(
        self,
        summary: torch.Tensor,
        current: torch.Tensor,
        block_id: int,
        position: int,
        available_mask: torch.Tensor,
    ) -> torch.Tensor:
        """summary: (B, D), current: (B,), available_mask: (B, N)."""
        latent = (
            summary
            + self.layer_embedding(current)
            + self.position_embedding.weight[position]
        )
        if self.block_embedding is not None:
            latent = latent + self.block_embedding.weight[block_id]
        logits = self.proj(latent)
        logits = logits + self.transition_bias[current]
        return logits.masked_fill(~available_mask, float("-inf"))

    def forward(
        self,
        summary: torch.Tensor,
        current: torch.Tensor,
        block_id: int,
        position: int,
        available_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return scores over the layers still available at this position."""
        return torch.softmax(
            self.logits(
                summary,
                current,
                block_id=block_id,
                position=position,
                available_mask=available_mask,
            )
            / self.temperature,
            dim=-1,
        )


# ===========================================================================
# Mixture of active experts (MoA)
# ===========================================================================
class SwiGLUExpert(nn.Module):
    """SwiGLU FFN with separately callable up and down halves."""

    def __init__(self, d_model: int, hidden: int):
        super().__init__()
        self.gate_up = nn.Linear(d_model, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, d_model, bias=False)

    def up(self, x: torch.Tensor) -> torch.Tensor:
        """x: (..., D) -> SwiGLU activation (..., hidden)."""
        gate, value = self.gate_up(x).chunk(2, dim=-1)
        return F.silu(gate) * value

    def down_proj(self, h: torch.Tensor) -> torch.Tensor:
        """h: (..., hidden) -> output projection (..., D)."""
        return self.down(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.up(x))


class MoA(nn.Module):
    """Two-stage token-wise mixture of active SwiGLU experts.

    Stage 1 (up): each token is routed to ``top_k`` up projections and their
    SwiGLU activations are combined with the router weights into one
    ``moe_hidden`` vector.

    Stage 2 (down): that vector is routed to ``top_k`` down projections and
    their outputs are combined with an independently initialized second router.
    The down logits add the up-router logits as a residual, then training learns
    where the two stages should diverge.  Both routers emit a balance loss.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_experts = cfg.n_experts
        self.top_k = cfg.top_k
        self.coef = cfg.moe_coef
        self.d_model = cfg.d_model
        self.hidden = cfg.moe_hidden
        self.gate = nn.Linear(cfg.d_model, cfg.n_experts, bias=True)
        self.down_gate = nn.Linear(cfg.moe_hidden, cfg.n_experts, bias=True)
        self.experts = nn.ModuleList(
            [SwiGLUExpert(cfg.d_model, cfg.moe_hidden) for _ in range(cfg.n_experts)]
        )

    def _route(self, scores: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        top_w, top_i = torch.topk(scores, self.top_k, dim=-1)
        top_w = top_w / (top_w.sum(dim=-1, keepdim=True) + 1e-8)
        return top_w, top_i

    def _mix_up(
        self,
        x: torch.Tensor,
        top_w: torch.Tensor,
        top_i: torch.Tensor,
    ) -> torch.Tensor:
        """Run the selected up projections on their rows and combine them."""
        rows = x.shape[0]
        pieces: List[torch.Tensor] = []
        sources: List[torch.Tensor] = []
        for e, expert in enumerate(self.experts):
            token_idx, slot_idx = (top_i == e).nonzero(as_tuple=True)
            if token_idx.numel() == 0:
                continue
            y = expert.up(x.index_select(0, token_idx))
            pieces.append(y * top_w[token_idx, slot_idx].unsqueeze(-1))
            sources.append(token_idx)
        if not pieces:
            return x.new_zeros(rows, self.hidden)
        return x.new_zeros(rows, self.hidden).index_add(
            0, torch.cat(sources), torch.cat(pieces)
        )

    def _mix_down(
        self,
        h: torch.Tensor,
        top_w: torch.Tensor,
        top_i: torch.Tensor,
    ) -> torch.Tensor:
        """Run the selected down projections on their rows and combine them."""
        rows = h.shape[0]
        pieces: List[torch.Tensor] = []
        sources: List[torch.Tensor] = []
        for e, expert in enumerate(self.experts):
            token_idx, slot_idx = (top_i == e).nonzero(as_tuple=True)
            if token_idx.numel() == 0:
                continue
            y = expert.down_proj(h.index_select(0, token_idx))
            pieces.append(y * top_w[token_idx, slot_idx].unsqueeze(-1))
            sources.append(token_idx)
        if not pieces:
            return h.new_zeros(rows, self.d_model)
        return h.new_zeros(rows, self.d_model).index_add(
            0, torch.cat(sources), torch.cat(pieces)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """x: (N, D) -> MoA delta (N, D), summed balance loss scalar."""
        up_logits = self.gate(x)
        up_scores = torch.softmax(up_logits, dim=-1)
        up_w, up_i = self._route(up_scores)
        h = self._mix_up(x, up_w, up_i)

        # The down router reads the combined up activation and learns its own
        # assignment, with the up logits providing a residual routing signal.
        down_scores = torch.softmax(self.down_gate(h) + up_logits, dim=-1)
        down_w, down_i = self._route(down_scores)
        delta = self._mix_down(h, down_w, down_i)

        # Average the two balance terms so the configured coefficient keeps
        # the same total auxiliary scale as the old single-router MoE.
        aux = 0.5 * (
            balance_loss(up_scores, up_i.reshape(-1), self.n_experts, self.coef)
            + balance_loss(down_scores, down_i.reshape(-1), self.n_experts, self.coef)
        )
        return delta, aux


# ===========================================================================
# One decoder layer
# ===========================================================================
class RoutedDecoderLayer(nn.Module):
    """One decoder layer: full-sequence causal attention -> MoA -> shared FFN.

    Returns the branch delta (attention + MoA + FFN).  The inter-layer router
    owns the residual stream and executes each layer in an R block exactly once.
    """

    def __init__(self, cfg: ModelConfig, use_linear_attention: bool = False):
        super().__init__()
        self.cfg = cfg

        self.norm_global = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.global_attn = (
            LinearAttention(cfg) if use_linear_attention else CausalAttention(cfg)
        )

        # The former packed-attention MoA was removed; its experts were folded
        # into this single MoA block, so n_experts is the combined count.
        self.norm_moe = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.moe = MoA(cfg)

        self.norm_ffn = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = SwiGLUExpert(cfg.d_model, cfg.d_model * cfg.moe_ratio)

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """x: (B, L, D) -> branch delta (B, L, D), MoA aux."""
        batch, seq_len, dim = x.shape

        # ---- q/k RoPE + causal attention over the full window ----------
        delta = self.global_attn(self.norm_global(x), rope)
        h = x + delta

        # ---- single MoA before the shared FFN --------------------------
        moe_delta, aux_moe = self.moe(self.norm_moe(h).reshape(batch * seq_len, dim))
        moe_delta = moe_delta.view(batch, seq_len, dim)
        h = h + moe_delta
        delta = delta + moe_delta

        # ---- shared expert ffn -----------------------------------------
        delta = delta + self.ffn(self.norm_ffn(h))
        return delta, aux_moe


# ===========================================================================
# Full model
# ===========================================================================
@dataclass
class ModelOutput:
    """Forward result with detached routing diagnostics."""

    logits: torch.Tensor
    hidden: torch.Tensor
    aux_loss: torch.Tensor
    metrics: Optional[dict] = None


class MetaModel(nn.Module):
    """Tied-embedding decoder with sparse inter-layer routing, MoA and FFN."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        # One embedding for input lookup and output projection (tied head).
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)

        # RoPE is applied to q/k inside every decoder layer (head_dim table).
        self.qk_rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len)
        # self.qk_rope = lambda x, y: x

        # Per-sequence sparse router over the decoder layers.
        self.layer_router = LayerRouter(cfg)

        anchor_ids = set(cfg.anchor_layers)
        self.layers = nn.ModuleList(
            [
                RoutedDecoderLayer(
                    cfg,
                    use_linear_attention=(
                        cfg.linear_routed_attention and layer_id not in anchor_ids
                    ),
                )
                for layer_id in range(cfg.n_layers)
            ]
        )

        self.head_norm = RMSNorm(cfg.d_model, cfg.norm_eps)

        # Runtime switch: recompute each layer in backward to save memory.
        self.grad_checkpointing = False

        self.apply(self._init_weights)
        # Restore the router's sequential-order initialisation (apply() resets
        # the embedding table above to normal noise).
        self.layer_router.reset_parameters()
        if cfg.final_norm:
            nn.init.constant_(self.head_norm.weight, cfg.final_norm_init)

    # ------------------------------------------------------------------
    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Linear):
            # PyTorch default: U(-1/sqrt(fan_in), 1/sqrt(fan_in)) for w and b.
            module.reset_parameters()

    def _run_layer(
        self, layer_id: int, state: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.training and self.grad_checkpointing:
            return checkpoint(
                self.layers[layer_id], state, self.qk_rope, use_reentrant=False
            )
        return self.layers[layer_id](state, self.qk_rope)

    def _router_latent(self, state: torch.Tensor) -> torch.Tensor:
        if self.cfg.layer_router_input == "mean":
            return state.mean(dim=1)
        return state[:, -1, :]

    def _empty_route_metrics(self, device: torch.device, dtype: torch.dtype) -> dict:
        zero = torch.zeros((), device=device, dtype=dtype)
        return {
            "route_entropy": zero.clone(),
            "route_unique_fraction": zero.clone(),
            "route_dead_fraction": torch.ones((), device=device, dtype=dtype),
            "route_dominance": zero.clone(),
            "route_mean_max_prob": zero.clone(),
            "route_self_rate": zero.clone(),
            "route_repeat_rate": zero.clone(),
            "route_reuse_penalty": zero.clone(),
            "route_max_visits": zero.clone(),
            "route_path_diversity": zero.clone(),
            "route_anchor_executions": zero.clone(),
            "route_position_imbalance": zero.clone(),
            "route_history_mass": zero.clone(),
            "route_position_layer_freq": torch.zeros(
                self.cfg.num_routed_blocks,
                self.cfg.layers_per_routed_block,
                self.cfg.n_layers,
                device=device,
                dtype=dtype,
            ),
            "route_layer_freq": torch.zeros(
                self.cfg.n_layers, device=device, dtype=dtype
            ),
        }

    def _forward_impl(
        self, ids: torch.Tensor, collect_metrics: bool
    ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        batch, seq_len = ids.shape
        if seq_len > self.cfg.max_seq_len:
            raise ValueError(f"seq_len {seq_len} > max_seq_len {self.cfg.max_seq_len}")

        state = self.embedding(ids)
        aux = state.new_zeros(())
        metrics = (
            self._empty_route_metrics(state.device, state.dtype)
            if collect_metrics
            else {}
        )

        if self.cfg.static_layers:
            for layer_id in range(self.cfg.n_layers):
                delta, aux_moe = self._run_layer(layer_id, state)
                state = state + delta
                aux = aux + aux_moe
            return state, aux, {}

        n_layers = self.cfg.n_layers
        n_routed = len(self.cfg.routed_layer_ids)
        counts = torch.zeros(n_layers, dtype=torch.long, device=state.device)
        entropy_sum = state.new_zeros(())
        max_prob_sum = state.new_zeros(())
        balance_sum = state.new_zeros(())
        balance_terms = 0
        order_history = []
        history_updates = torch.zeros_like(self.layer_router.route_history)

        for block_id, block_layers in enumerate(self.cfg.routed_block_layer_ids):
            if self.cfg.anchor_layers:
                delta, aux_moe = self._run_layer(
                    self.cfg.anchor_layers[block_id], state
                )
                state = state + delta
                aux = aux + aux_moe

            available_mask = torch.zeros(
                batch, n_layers, dtype=torch.bool, device=state.device
            )
            available_mask[:, list(block_layers)] = True
            current = torch.full(
                (batch,), n_layers, dtype=torch.long, device=state.device
            )

            for position in range(len(block_layers)):
                logits = self.layer_router.logits(
                    self._router_latent(state),
                    current,
                    block_id=block_id,
                    position=position,
                    available_mask=available_mask,
                )
                scores = torch.softmax(
                    logits / self.cfg.layer_router_temperature, dim=-1
                )
                if self.training and self.cfg.layer_gumbel:
                    gumbel_uniform = torch.rand_like(logits).clamp_(
                        1e-6, 1.0 - 1e-6
                    )
                    gumbel = -torch.log(-torch.log(gumbel_uniform))
                    sample_scores = torch.softmax(
                        (logits + gumbel) / self.cfg.layer_router_temperature,
                        dim=-1,
                    )
                else:
                    sample_scores = scores

                dest = sample_scores.argmax(dim=-1)
                selected_weight = sample_scores.gather(
                    1, dest.unsqueeze(1)
                ).squeeze(1)
                gate = selected_weight + (1.0 - selected_weight).detach()
                current_counts = torch.bincount(
                    dest, minlength=n_layers
                ).to(state.dtype)

                current_frequency = current_counts / batch
                history = self.layer_router.route_history[
                    block_id, position
                ].detach()
                history_fraction = (
                    self.cfg.layer_history_decay * history
                    + (1.0 - self.cfg.layer_history_decay) * current_frequency
                )
                uniform = state.new_zeros(n_layers)
                uniform[list(block_layers)] = 1.0 / len(block_layers)
                history_weight = 1.0 + len(block_layers) * (
                    history_fraction - uniform
                ).abs()
                balance_sum = balance_sum + len(block_layers) ** 2 * (
                    history_weight * (scores.mean(dim=0) - uniform).square()
                ).sum()
                balance_terms += 1
                history_updates[block_id, position] += current_counts
                counts += current_counts.to(torch.long)

                available_mask.scatter_(1, dest.unsqueeze(1), False)
                if collect_metrics:
                    scores_detached = scores.detach()
                    block_entropy = -(
                        scores_detached.clamp_min(1e-8).log() * scores_detached
                    ).sum(dim=-1).mean()
                    entropy_sum += block_entropy / torch.log(
                        torch.tensor(
                            max(len(block_layers), 2),
                            device=state.device,
                            dtype=state.dtype,
                        )
                    )
                    max_prob_sum += scores_detached.max(dim=-1).values.mean()
                    order_history.append(dest.unsqueeze(1))

                delta_all = torch.zeros_like(state)
                for layer_id in block_layers:
                    idx = (dest == layer_id).nonzero(as_tuple=True)[0]
                    if idx.numel() == 0:
                        continue
                    sub_state = state.index_select(0, idx)
                    delta, aux_moe = self._run_layer(layer_id, sub_state)
                    aux = aux + aux_moe
                    delta_all = delta_all.index_copy(
                        0, idx, delta * gate[idx].view(-1, 1, 1)
                    )
                state = state + delta_all
                current = dest

        if self.training:
            world_size = 1
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(history_updates, op=dist.ReduceOp.SUM)
                world_size = dist.get_world_size()
            batch_frequency = history_updates / (batch * world_size)
            self.layer_router.route_history.mul_(
                self.cfg.layer_history_decay
            ).add_(batch_frequency, alpha=1.0 - self.cfg.layer_history_decay)

        if self.cfg.anchor_layers:
            delta, aux_moe = self._run_layer(self.cfg.anchor_layers[-1], state)
            state = state + delta
            aux = aux + aux_moe

        balance = (
            balance_sum / max(balance_terms, 1)
        ) * self.cfg.layer_balance_coef
        aux = aux + balance

        if collect_metrics:
            history = self.layer_router.route_history.detach()
            history_totals = history.sum(dim=-1)
            position_freq = history / history_totals.clamp_min(1.0).unsqueeze(-1)
            valid_positions = history_totals > 0
            position_imbalance = state.new_zeros(())
            if bool(valid_positions.any()):
                deviations = []
                for block_id, block_layers in enumerate(
                    self.cfg.routed_block_layer_ids
                ):
                    target = state.new_zeros(n_layers)
                    target[list(block_layers)] = 1.0 / len(block_layers)
                    deviations.append(
                        (position_freq[block_id] - target).abs().sum(dim=-1) * 0.5
                    )
                position_imbalance = torch.cat(
                    [deviation.reshape(-1) for deviation in deviations]
                )[valid_positions.reshape(-1)].mean()

            unique_fraction = counts.gt(0).sum().to(state.dtype) / n_routed
            position_count = (
                self.cfg.num_routed_blocks * self.cfg.layers_per_routed_block
            )
            metrics.update(
                {
                    "route_entropy": entropy_sum / max(position_count, 1),
                    "route_unique_fraction": unique_fraction,
                    "route_dead_fraction": 1.0 - unique_fraction,
                    "route_dominance": counts.max().to(state.dtype)
                    / counts.sum().clamp_min(1),
                    "route_mean_max_prob": max_prob_sum / max(position_count, 1),
                    "route_self_rate": state.new_zeros(()),
                    "route_repeat_rate": state.new_zeros(()),
                    "route_reuse_penalty": state.new_zeros(()),
                    "route_max_visits": state.new_ones(()),
                    "route_path_diversity": state.new_tensor(
                        torch.unique(
                            torch.cat(order_history, dim=1), dim=0
                        ).shape[0]
                        / batch,
                        dtype=state.dtype,
                    ),
                    "route_anchor_executions": state.new_tensor(
                        len(self.cfg.anchor_layers), dtype=state.dtype
                    ),
                    "route_position_imbalance": position_imbalance,
                    "route_history_mass": history_totals.mean(),
                    "route_position_layer_freq": position_freq,
                    "route_layer_freq": (
                        counts.to(state.dtype) / counts.sum().clamp_min(1)
                    ).detach(),
                }
            )
        return state, aux, metrics

    def forward_features(self, ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """ids: (B, L) -> final hidden (B, L, D), summed routing/MoA aux."""
        hidden, aux, _ = self._forward_impl(ids, collect_metrics=False)
        return hidden, aux

    def forward(self, ids: torch.Tensor) -> ModelOutput:
        hidden, aux, metrics = self._forward_impl(ids, collect_metrics=True)
        head = self.head_norm(hidden) if self.cfg.final_norm else hidden
        logits = F.linear(head, self.embedding.weight)
        if self.cfg.logit_softcap > 0:
            cap = self.cfg.logit_softcap
            logits = (cap * torch.tanh(logits.float() / cap)).to(hidden.dtype)
        return ModelOutput(logits=logits, hidden=hidden, aux_loss=aux, metrics=metrics)

    def compute_loss(
        self,
        ids: torch.Tensor,
        targets: torch.Tensor,
        ce_weight: float = 1.0,
        aux_scale: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        loss, ce, aux, _ = self.compute_loss_with_metrics(
            ids, targets, ce_weight=ce_weight, aux_scale=aux_scale
        )
        return loss, ce, aux

    def compute_loss_with_metrics(
        self,
        ids: torch.Tensor,
        targets: torch.Tensor,
        ce_weight: float = 1.0,
        aux_scale: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        out = self.forward(ids)
        ce = F.cross_entropy(
            out.logits.reshape(-1, self.cfg.vocab_size).float(),
            targets.reshape(-1),
            reduction="mean",
        )
        loss = ce_weight * ce + aux_scale * out.aux_loss
        return loss, ce.detach(), out.aux_loss.detach(), out.metrics or {}

    # ------------------------------------------------------------------
    def num_parameters(self, trainable_only: bool = False) -> int:
        return sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad or not trainable_only
        )

    def embedding_parameters(self) -> int:
        """Parameters in the tied input/output embedding table."""
        return self.embedding.weight.numel()
