from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


# ===========================================================================
# Configuration
# ===========================================================================
@dataclass
class ModelConfig:
    """Model hyper-parameters.

    The defaults are a small research configuration for the local 6400-token
    Minimind cache.  Each layer has a full-sequence causal attention, one MoA
    block (8 experts, top-2 active) and a shared FFN.  A sequence router picks
    the next layer at every hop (self-loops allowed) for at most
    ``layer_hops`` executions.
    """

    vocab_size: int = 6400
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 4  # S, parallel decoder branches
    n_experts: int = 8  # E, MoA up/down experts
    top_k: int = 2  # K, experts per token
    max_seq_len: int = 4096
    moe_ratio: int = 4  # expert hidden dim = d_model * moe_ratio

    moe_aux_coef: float = 1e-2
    aux_mean: bool = True  # divide the balance coefficient by n_layers

    layer_hops: int = 4  # max layer executions per sequence (propagation cap)
    layer_router_temperature: float = 1.0
    layer_aux_coef: float = 1e-2
    layer_self_coef: float = 1e-2

    norm_eps: float = 1e-6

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
        if self.layer_hops < 1:
            raise ValueError("layer_hops must be >= 1")
        if self.layer_router_temperature <= 0:
            raise ValueError("layer_router_temperature must be > 0")
        if self.layer_aux_coef < 0 or self.layer_self_coef < 0:
            raise ValueError("layer routing coefficients must be >= 0")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def moe_hidden(self) -> int:
        return self.d_model * self.moe_ratio

    @property
    def moe_coef(self) -> float:
        return self.moe_aux_coef / self.n_layers if self.aux_mean else self.moe_aux_coef

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        """Rebuild a config, ignoring unknown keys from newer checkpoints."""
        names = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in names})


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


# ===========================================================================
# Inter-layer sparse router
# ===========================================================================
class LayerRouter(nn.Module):
    """Per-sequence top-1 router over decoder layers.

    The router reads the last token's hidden state plus a learned embedding of
    the current layer (``n_layers`` is the virtual entry state).  A learned
    transition matrix is added to the content logits.  It is initialised to
    the original sequential path (entry -> 0 -> 1 -> ...), so a loaded base
    starts with exactly the old execution order and can then learn to reorder
    or repeat layers.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_layers = cfg.n_layers
        self.temperature = cfg.layer_router_temperature
        self.proj = nn.Linear(cfg.d_model, cfg.n_layers, bias=True)
        self.layer_embedding = nn.Embedding(cfg.n_layers + 1, cfg.d_model)
        self.transition_bias = nn.Parameter(torch.zeros(cfg.n_layers + 1, cfg.n_layers))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.layer_embedding.weight)
        with torch.no_grad():
            self.transition_bias.zero_()
            # Entry -> layer 0, then 0 -> 1 -> ... -> n_layers - 1.
            # A moderate bias keeps the initial path nearly sequential while
            # leaving enough softmax gradient for the router to explore.
            self.transition_bias[self.n_layers, 0] = 4.0
            for i in range(self.n_layers - 1):
                self.transition_bias[i, i + 1] = 4.0

    def forward(
        self,
        summary: torch.Tensor,
        current: torch.Tensor,
    ) -> torch.Tensor:
        """summary: (B, D), current: (B,) -> next-layer scores (B, n_layers)."""
        logits = self.proj(summary + self.layer_embedding(current))
        logits = logits + self.transition_bias[current]
        return torch.softmax(logits / self.temperature, dim=-1)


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
    their outputs are combined with a second router.  The down logits add the
    up-router logits as a residual and ``down_gate`` starts at zero, so the
    initial down assignment matches the up assignment (preserving the base
    model); training then learns where the two stages should diverge.  Both
    routers emit a balance loss.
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

        # The down router reads the combined up activation and starts from the
        # up assignment (zero-initialised down_gate), then learns to diverge.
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
class DecoderLayer(nn.Module):
    """One decoder layer: full-sequence causal attention -> MoA -> shared FFN.

    Returns the branch delta (attention + MoA + FFN).  The inter-layer router
    owns the residual stream, so a layer can be executed repeatedly or skipped
    without double-counting the input.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        self.norm_global = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.global_attn = CausalAttention(cfg)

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
    """Forward result.  ``logits`` is (B, L, V); ``aux_loss`` is a scalar."""

    logits: torch.Tensor
    hidden: torch.Tensor
    aux_loss: torch.Tensor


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

        self.layers = nn.ModuleList([DecoderLayer(cfg) for _ in range(cfg.n_layers)])

        self.head_norm = RMSNorm(cfg.d_model, cfg.norm_eps)

        # Runtime switch: recompute each layer in backward to save memory.
        self.grad_checkpointing = False

        self.apply(self._init_weights)
        # Restore the router's sequential-order initialisation (apply() resets
        # the embedding table above to normal noise).
        self.layer_router.reset_parameters()
        # The single MoA inherits the first half of its experts from the
        # removed packed-attention MoA; the second half is new capacity.  All
        # expert down projections start at zero (a from-scratch run therefore
        # starts with an identity MoA) and the down router starts aligned with
        # the up router.  Matching base tensors overwrite these values during
        # --base loading; the new experts still receive routing gradients so
        # they do not become dead.
        for layer in self.layers:
            moe = layer.moe
            nn.init.zeros_(moe.down_gate.weight)
            nn.init.zeros_(moe.down_gate.bias)
            for expert in moe.experts:
                nn.init.zeros_(expert.down.weight)

    # ------------------------------------------------------------------
    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Linear):
            # PyTorch default: U(-1/sqrt(fan_in), 1/sqrt(fan_in)) for w and b.
            module.reset_parameters()

    # ------------------------------------------------------------------
    def forward_features(self, ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """ids: (B, L) -> final hidden (B, L, D), summed routing/MoA aux."""
        batch, seq_len = ids.shape
        if seq_len > self.cfg.max_seq_len:
            raise ValueError(f"seq_len {seq_len} > max_seq_len {self.cfg.max_seq_len}")

        state = self.embedding(ids)  # (B, L, D)
        aux = state.new_zeros(())
        n_layers = self.cfg.n_layers
        hops = self.cfg.layer_hops

        # ``n_layers`` is the virtual entry state: the first hop can pick any
        # layer.  Afterwards the current layer conditions the next hop.
        current = torch.full((batch,), n_layers, dtype=torch.long, device=state.device)
        prob_sum = state.new_zeros(n_layers)
        counts = torch.zeros(n_layers, dtype=torch.long, device=state.device)
        self_prob_sum = state.new_zeros(())
        self_count = 0

        for _ in range(hops):
            scores = self.layer_router(state[:, -1, :], current)  # (B, S)
            weight, dest = scores.max(dim=-1)
            # Straight-through top-1: the chosen layer contributes in full,
            # while the router still receives the task gradient.
            gate = weight + (1.0 - weight).detach()

            # Aggregate load-balance statistics over the whole path.
            prob_sum = prob_sum + scores.mean(dim=0)
            counts = counts + torch.bincount(dest, minlength=n_layers)
            active = current < n_layers
            if active.any():
                self_prob_sum = self_prob_sum + scores[active, current[active]].sum()
                self_count += int(active.sum())

            delta_all = torch.zeros_like(state)
            for layer_id in range(n_layers):
                idx = (dest == layer_id).nonzero(as_tuple=True)[0]
                if idx.numel() == 0:
                    continue
                sub_state = state.index_select(0, idx)
                if self.training and self.grad_checkpointing:
                    delta, aux_moe = checkpoint(
                        self.layers[layer_id],
                        sub_state,
                        self.qk_rope,
                        use_reentrant=False,
                    )
                else:
                    delta, aux_moe = self.layers[layer_id](sub_state, self.qk_rope)
                aux = aux + aux_moe
                delta_all = delta_all.index_copy(
                    0, idx, delta * gate[idx].view(-1, 1, 1)
                )
            state = state + delta_all
            current = dest

        # Load balance across the whole path, plus a mild self-loop penalty.
        frac = counts.to(state.dtype) / counts.sum().clamp_min(1)
        balance = n_layers * (frac * (prob_sum / hops)).sum() * self.cfg.layer_aux_coef
        self_prob = self_prob_sum / max(self_count, 1)
        aux = aux + balance + self.cfg.layer_self_coef * self_prob
        return state, aux

    # ------------------------------------------------------------------
    def forward(self, ids: torch.Tensor) -> ModelOutput:
        """ids: (B, L) -> ModelOutput with (B, L, V) logits."""
        hidden, aux = self.forward_features(ids)
        logits = F.linear(hidden, self.embedding.weight)  # tied embedding
        return ModelOutput(logits=logits, hidden=hidden, aux_loss=aux)

    # ------------------------------------------------------------------
    def compute_loss(
        self,
        ids: torch.Tensor,
        targets: torch.Tensor,
        ce_weight: float = 1.0,
        aux_scale: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Cross entropy + auxiliary balance loss.

        Returns ``(loss, ce, aux)``; the last two are detached for logging.
        """
        out = self.forward(ids)
        ce = F.cross_entropy(
            out.logits.reshape(-1, self.cfg.vocab_size).float(),
            targets.reshape(-1),
            reduction="mean",
        )
        loss = ce_weight * ce + aux_scale * out.aux_loss
        return loss, ce.detach(), out.aux_loss.detach()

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
