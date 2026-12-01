"""Train :class:`model.MetaModel` on a token-cache manifest.

Data
----
The cache manifest (``--meta``) lists int32 token streams and the vocabulary
size.  Both splits are memory-mapped, so the training stream is never copied
into RAM.  A sample is one contiguous window; the targets are the same window
shifted by one token.  Manifests may be flat or wrap a single
preset under ``{"presets": {name: {...}}}`` (as ``mix_bil3b_meta.json`` does).

Example
-------
::

    python train.py                        # train from scratch, 1 epoch
    python train.py --base path/to.pt      # any partially compatible base
    python train.py --init none            # train from scratch
    python train.py --steps 5000 --lr 6e-4
    python train.py --resume auto
    python train.py --eval_every 200 --no_aux_mean

By default the run starts from scratch and uses a fresh optimizer, step counter
and cosine LR schedule.  ``--lr_schedule onecycle --warmup 0`` selects
OneCycleLR instead; AdEMAMix remains the matrix optimizer.  ``--base`` optionally
loads matching tensors from an existing checkpoint; the base config is never
adopted, so CLI architecture flags define the model that is trained.  New or
missing MoA tensors retain their random initialization and are routable from
step 0.  ``--init none`` (alias ``--base none``) explicitly selects scratch
initialization.

Each layer is: full-sequence causal attention -> MoA -> shared FFN.  The
former routed-group attention branch and its MoA were removed; the surviving
MoA uses the combined expert count (8 by default) with top-k active.  The
first half of its experts and MoA gate rows can inherit the removed MoA's
weights from the base, while any missing tensors keep their random initialization.

Attention is the original softmax causal attention using
``scaled_dot_product_attention``.  Because the routed-group branch is gone,
the base is only a partial initialization and the first validation loss is
high; the new layout needs its own training run.

At each R[N] block a per-sequence router reads a full-sequence latent summary
and orders all N layers.  Every layer executes exactly once in that order.
Training uses Gumbel-Softmax straight-through permutation sampling; evaluation
uses deterministic ordering.  The default layout is S+R[N]+S+...+R[N]+S, with
linear attention inside R blocks and load-balance regularization.

Without ``--steps`` the run trains for one epoch: the step count is derived
from the manifest's train-token count and ``batch * grad_accum * seq_len``.
Outputs go to ``checkpoints/Meta-V9`` so existing checkpoints are never
overwritten.

Checkpoints are written atomically to ``<out>.pt`` (last), ``<out>_best.pt``
(best validation loss) and ``<out>_interrupt.pt`` (Ctrl+C).  A checkpoint
contains the model config, weights, optimizer state, step, best loss and RNG
states, so ``--resume`` continues the exact run.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from model import MetaModel, ModelConfig

ROOT = Path(__file__).resolve().parent
ARCH_FIELDS = (
    "d_model",
    "n_heads",
    "n_layers",
    "n_experts",
    "top_k",
    "moe_ratio",
    "moe_aux_coef",
    "aux_mean",
    "layer_hops",
    "layer_router_temperature",
    "layer_router_input",
    "layer_gumbel",
    "auto_anchor_layers",
    "num_routed_blocks",
    "linear_routed_attention",
    "linear_attention_chunk_size",
    "layer_balance_coef",
    "layer_history_decay",
    "anchor_layers",
    "anchor_after_hops",
    "norm_eps",
    "final_norm",
    "logit_softcap",
)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    data = p.add_argument_group("data")
    data.add_argument(
        "--meta",
        type=Path,
        default=ROOT / "datasets/cache/mix_bil3b_minimind_meta.json",
        help="cache manifest; bins are resolved relative to it",
    )
    data.add_argument("--seq_len", type=int, default=4096)
    data.add_argument("--batch", type=int, default=4, help="micro-batch size")
    data.add_argument("--grad_accum", type=int, default=2)
    data.add_argument(
        "--epoch_sampler",
        action="store_true",
        help="consume every non-overlapping window once (true full epoch); "
        "default is random windows with replacement",
    )
    data.add_argument(
        "--bytes_per_token",
        type=float,
        default=None,
        help="override manifest UTF-8 bytes/token used for BPB reporting",
    )

    arch = p.add_argument_group("architecture")
    arch.add_argument("--d_model", type=int, default=256)
    arch.add_argument("--n_heads", type=int, default=4)
    arch.add_argument("--n_layers", type=int, default=4, help="S, decoder layers")
    arch.add_argument(
        "--n_experts",
        type=int,
        default=8,
        help="E, MoA experts; the first half can inherit the base MoA",
    )
    arch.add_argument("--top_k", type=int, default=2, help="experts per token")
    arch.add_argument(
        "--moe_ratio", type=int, default=4, help="expert hidden = D * ratio"
    )
    arch.add_argument("--max_seq_len", type=int, default=0, help="0 -> --seq_len")
    arch.add_argument("--moe_aux", type=float, default=1e-2)
    arch.add_argument(
        "--layer_hops",
        type=int,
        default=0,
        help="legacy routed-hop setting; permutation blocks execute each layer once",
    )
    arch.add_argument("--layer_temp", type=float, default=1.0)
    arch.add_argument(
        "--layer_router_input",
        choices=("mean", "last"),
        default="mean",
        help="latent summary read by the layer router",
    )
    arch.add_argument(
        "--no_layer_gumbel",
        action="store_true",
        help="disable training-only Gumbel-Softmax straight-through sampling",
    )
    arch.add_argument(
        "--no_auto_anchor_layers",
        action="store_true",
        help="do not automatically place S layers around R blocks",
    )
    arch.add_argument(
        "--num_routed_blocks",
        type=int,
        default=1,
        help="number of R[N] blocks; S count is automatically R+1",
    )
    arch.add_argument(
        "--no_linear_routed_attention",
        action="store_true",
        help="use standard causal attention instead of linear attention in R blocks",
    )
    arch.add_argument(
        "--linear_attention_chunk_size",
        type=int,
        default=512,
        help="chunk size for routed linear attention",
    )
    arch.add_argument(
        "--final_norm",
        action="store_true",
        help="apply head_norm before the tied-embedding logits",
    )
    arch.add_argument(
        "--final_norm_init",
        type=float,
        default=1.0,
        help="head_norm weight used when --init starts a new run",
    )
    arch.add_argument(
        "--logit_softcap",
        type=float,
        default=0.0,
        help="softcap logits as cap*tanh(logits/cap); 0 disables",
    )
    arch.add_argument(
        "--anchor_layers",
        type=str,
        default="",
        help="comma-separated always-on layer indices, e.g. 0,4,9",
    )
    arch.add_argument(
        "--anchor_after_hops",
        type=str,
        default="",
        help="comma-separated routed-hop boundaries for each anchor; empty distributes anchors evenly",
    )
    arch.add_argument(
        "--layer_balance",
        type=float,
        default=5e-2,
        help="position-wise historical load-balancing coefficient for MoL routing",
    )
    arch.add_argument(
        "--layer_history_decay",
        type=float,
        default=0.9,
        help="EMA decay for per-position layer frequencies; 0 uses only the latest batch",
    )
    arch.add_argument(
        "--no_aux_mean",
        action="store_true",
        help="do not divide balance coefs by n_layers",
    )

    opt = p.add_argument_group("optimisation")
    opt.add_argument(
        "--steps",
        type=int,
        default=0,
        help="0 -> one full epoch (train tokens / tokens per step)",
    )
    opt.add_argument("--warmup", type=int, default=100)
    opt.add_argument("--lr", type=float, default=1e-4)
    opt.add_argument("--min_lr", type=float, default=1e-5)
    opt.add_argument(
        "--lr_schedule", choices=("cosine", "onecycle"), default="cosine"
    )
    opt.add_argument("--onecycle_pct_start", type=float, default=0.2)
    opt.add_argument("--onecycle_initial_lr", type=float, default=None)
    opt.add_argument("--wd", type=float, default=0.01)
    opt.add_argument("--beta1", type=float, default=0.9)
    opt.add_argument("--beta2", type=float, default=0.95)
    opt.add_argument("--eps", type=float, default=1e-8)
    opt.add_argument("--clip", type=float, default=0.5)
    opt.add_argument(
        "--router_lr_scale",
        type=float,
        default=0.01,
        help="learning-rate multiplier for the inter-layer router",
    )
    opt.add_argument(
        "--router_freeze_steps",
        type=int,
        default=0,
        help="freeze the inter-layer router for the first N optimizer steps",
    )
    opt.add_argument(
        "--optimizer",
        choices=("ademamix",),
        default="ademamix",
        help="parameter optimizer: AdEMAMix for matrices; AdamW for "
        "norms/biases/router",
    )
    opt.add_argument(
        "--ademamix_alpha",
        type=float,
        default=4.0,
        help="AdEMAMix slow-EMA mixing coefficient",
    )
    opt.add_argument(
        "--ademamix_beta2",
        type=float,
        default=0.999,
        help="AdEMAMix second-moment decay",
    )
    opt.add_argument(
        "--ademamix_beta3",
        type=float,
        default=0.999,
        help="AdEMAMix slow-EMA decay",
    )
    opt.add_argument(
        "--ademamix_beta3_warmup",
        type=int,
        default=2000,
        help="AdEMAMix steps to ramp beta3 from beta1 to beta3",
    )
    opt.add_argument(
        "--ademamix_alpha_warmup",
        type=int,
        default=2000,
        help="AdEMAMix steps to ramp alpha from 0 to the final value",
    )
    opt.add_argument(
        "--ademamix_lr_scale",
        type=float,
        default=1.0,
        help="learning-rate multiplier applied to the AdEMAMix matrix group",
    )
    opt.add_argument(
        "--probe_grad_every",
        type=int,
        default=100,
        help="capture gradient L2 via tc_probe every N steps (0 disables)",
    )

    run = p.add_argument_group("runtime")
    run.add_argument(
        "--out",
        type=Path,
        default=ROOT / "checkpoints/Meta-V9",
        help="checkpoint prefix; existing checkpoints are never overwritten",
    )
    run.add_argument(
        "--init",
        "--base",
        dest="init",
        type=str,
        default="none",
        help="load matching tensors (name+shape) from this base checkpoint, "
        "ignore missing/mismatched ones, and restart the optimizer/step/LR "
        "schedule; 'none' trains from scratch",
    )
    run.add_argument(
        "--resume",
        type=str,
        default=None,
        help="checkpoint path, or 'auto' for the newest of "
        "<out>.pt / <out>_interrupt.pt",
    )
    run.add_argument(
        "--reset_optimizer",
        action="store_true",
        help="with --resume: restore weights/step/sampler but rebuild optimizer "
        "state (required when switching optimizer class)",
    )
    run.add_argument("--device", type=str, default="auto")
    run.add_argument("--dtype", choices=("auto", "bf16", "fp32"), default="auto")
    run.add_argument("--seed", type=int, default=1337)
    run.add_argument("--log_every", type=int, default=10)
    run.add_argument("--eval_every", type=int, default=100, help="0 -> final only")
    run.add_argument("--eval_batches", type=int, default=20)
    run.add_argument(
        "--stop_at",
        type=int,
        default=0,
        help="debug: stop after this completed step (0 = disabled)",
    )
    run.add_argument(
        "--grad_checkpoint",
        action="store_true",
        help="recompute each decoder layer in backward",
    )
    run.add_argument(
        "--compile", action="store_true", help="experimental torch.compile"
    )
    return p


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.seq_len < 2:
        parser.error("--seq_len must be >= 2")
    if args.batch < 1:
        parser.error("--batch must be >= 1")
    if args.grad_accum < 1:
        parser.error("--grad_accum must be >= 1")
    if args.steps < 0:
        parser.error("--steps must be >= 0 (0 = one epoch)")
    if args.eval_batches < 1:
        parser.error("--eval_batches must be >= 1")
    if args.bytes_per_token is not None and args.bytes_per_token <= 0:
        parser.error("--bytes_per_token must be > 0")
    if args.warmup < 0:
        parser.error("--warmup must be >= 0")
    if args.lr_schedule == "onecycle":
        if args.warmup:
            parser.error("--warmup must be 0 with --lr_schedule onecycle")
        if not 0 < args.onecycle_pct_start < 1:
            parser.error("--onecycle_pct_start must be between 0 and 1")
        initial_lr = args.onecycle_initial_lr or args.min_lr * 10
        args.onecycle_initial_lr = initial_lr
        if not 0 < args.min_lr < initial_lr < args.lr:
            parser.error(
                "onecycle requires 0 < min_lr < initial_lr < lr; "
                "set --onecycle_initial_lr explicitly"
            )
    if args.router_freeze_steps < 0:
        parser.error("--router_freeze_steps must be >= 0")
    if args.log_every < 0:
        parser.error("--log_every must be >= 0")
    if args.max_seq_len and args.max_seq_len < args.seq_len:
        parser.error("--max_seq_len must be >= --seq_len")

    args.device = pick_device(args.device)
    args.use_bf16 = pick_dtype(args.dtype, args.device)
    args.distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    args.rank = int(os.environ.get("RANK", "0"))
    args.world_size = int(os.environ.get("WORLD_SIZE", "1"))
    args.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if args.distributed:
        if args.device.type != "cuda":
            raise SystemExit("torchrun multi-GPU training requires --device cuda")
        if args.world_size < 1 or args.rank < 0 or args.rank >= args.world_size:
            raise SystemExit("invalid distributed rank/world_size environment")
        args.device = torch.device("cuda", args.local_rank)
        torch.cuda.set_device(args.local_rank)
    return args


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is false")
    return device


def pick_dtype(name: str, device: torch.device) -> bool:
    """Return True when bf16 autocast should be used."""
    if name == "fp32":
        return False
    if device.type != "cuda":
        if name == "bf16":
            print("note: bf16 autocast needs CUDA here; running fp32 on CPU")
        return False
    if name == "bf16":
        return True
    return torch.cuda.is_bf16_supported()


def is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def is_main_process() -> bool:
    return not is_distributed() or dist.get_rank() == 0


def all_reduce_route_metrics(metrics: dict) -> dict:
    if not is_distributed():
        return metrics
    world_size = dist.get_world_size()
    reduced = {}
    for key, value in metrics.items():
        value = value.detach().clone()
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
        reduced[key] = value / world_size
    return reduced


def all_reduce_bool(value: torch.Tensor, device: torch.device) -> bool:
    flag = torch.tensor(int(bool(value)), device=device)
    if is_distributed():
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item())


def compute_model_loss(
    model,
    ids: torch.Tensor,
    targets: torch.Tensor,
    bytes_per_token: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    out = model(ids)
    ce = F.cross_entropy(
        out.logits.reshape(-1, out.logits.size(-1)).float(),
        targets.reshape(-1),
        reduction="mean",
    )
    metrics = dict(out.metrics or {})
    if bytes_per_token > 0:
        metrics["bpb"] = ce.detach() / math.log(2.0) / bytes_per_token
    return (
        ce + out.aux_loss,
        ce.detach(),
        out.aux_loss.detach(),
        metrics,
    )


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def resolve_bin(meta_path: Path, name: str) -> Path:
    path = Path(name)
    if path.is_absolute():
        if path.exists():
            return path
        raise FileNotFoundError(f"token bin not found: {path}")
    for base in (meta_path.parent, ROOT):
        candidate = base / path
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"token bin {name!r} not found relative to {meta_path.parent} or {ROOT}"
    )


def unwrap_preset(meta: dict, meta_path: Path) -> dict:
    """Accept both flat manifests and ``{"presets": {name: {...}}}`` ones."""
    if "bins" in meta:
        return meta

    presets = meta.get("presets")
    if not isinstance(presets, dict) or not presets:
        raise SystemExit(f"{meta_path}: manifest has neither 'bins' nor 'presets'")

    candidates = [meta_path.stem, meta_path.stem.removesuffix("_meta")]
    for name in candidates:
        if name in presets:
            return presets[name]
    if len(presets) == 1:
        return next(iter(presets.values()))

    raise SystemExit(
        f"{meta_path}: multiple presets {sorted(presets)} and none match "
        f"{candidates}; use a single-preset manifest"
    )


def load_manifest(meta_path: Path) -> Tuple[int, Dict[str, Path], dict]:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta = unwrap_preset(meta, meta_path)
    vocab = int(meta["vocab_size"])
    bins = {
        split: resolve_bin(meta_path, meta["bins"][split]) for split in ("train", "val")
    }
    return vocab, bins, meta


def resolve_bytes_per_token(
    meta: dict, override: Optional[float]
) -> Tuple[float, float]:
    value = meta.get("bytes_per_token", 0.0)
    if isinstance(value, dict):
        train_value = float(value.get("train", 0.0) or 0.0)
        val_value = float(value.get("val", train_value) or 0.0)
    else:
        train_value = val_value = float(value or 0.0)
    if override is not None:
        train_value = val_value = float(override)
    return train_value, val_value


def epoch_steps(train_tokens: int, tokens_per_step: int) -> int:
    """Steps that consume roughly one pass over the training stream."""
    return max(1, math.ceil(train_tokens / tokens_per_step))


def epoch_window_steps(train_tokens: int, seq_len: int, tokens_per_step: int) -> int:
    """Steps needed to visit every non-overlapping window exactly once."""
    n_windows = len(range(0, train_tokens - seq_len, seq_len))
    windows_per_step = max(1, tokens_per_step // seq_len)
    return max(1, math.ceil(n_windows / windows_per_step))


class TokenStream:
    """A memory-mapped int32 token stream with fixed-length windows."""

    def __init__(self, path: Path, seq_len: int):
        self.path = path
        self.seq_len = seq_len
        self.data = np.memmap(path, dtype=np.int32, mode="r")
        self.tokens = int(self.data.size)
        if self.tokens < seq_len + 2:
            raise ValueError(
                f"{path} has {self.tokens} tokens, need at least {seq_len + 2}"
            )
        # The last sampled window still needs one target token after it.
        self.max_offset = self.tokens - seq_len - 1

    def batch(self, offsets: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        """offsets: (B,) start positions -> inputs (B, L), targets (B, L)."""
        length = self.seq_len
        buffer = np.empty((len(offsets), length + 1), dtype=np.int64)
        for i, offset in enumerate(offsets):
            start = int(offset)
            buffer[i] = self.data[start : start + length + 1]
        tokens = torch.from_numpy(buffer)
        return tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()


class WindowSampler:
    """Reproducible random training windows (sampling with replacement)."""

    def __init__(self, stream: TokenStream, seed: int):
        self.max_offset = stream.max_offset
        self.rng = np.random.default_rng(seed)

    def batch(self, size: int) -> np.ndarray:
        return self.rng.integers(0, self.max_offset + 1, size=size, dtype=np.int64)

    def save_state(self) -> dict:
        return self.rng.bit_generator.state

    def load_state(self, state: dict) -> None:
        self.rng.bit_generator.state = state


class EpochWindowSampler:
    """Shuffle non-overlapping windows so one epoch covers the stream once.

    ``WindowSampler`` draws offsets uniformly with replacement: after one
    dataset's worth of sampled tokens only about ``1 - 1/e`` (~63%) of token
    positions have been seen.  This sampler instead enumerates the
    non-overlapping ``seq_len`` windows, permutes them per epoch and consumes
    each window exactly once.  It is the sampling used by the cloud V3
    ``ChunkedWindowSampler`` and is what "one full epoch" should mean here.
    """

    def __init__(self, stream: TokenStream, seed: int):
        self.max_offset = stream.max_offset
        self.seq_len = stream.seq_len
        self.starts = np.arange(0, self.max_offset + 1, self.seq_len, dtype=np.int64)
        if len(self.starts) == 0:
            raise ValueError("no non-overlapping windows in stream")
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(len(self.starts))
        self.pos = 0

    def _new_epoch(self) -> None:
        self.order = self.rng.permutation(len(self.starts))
        self.pos = 0

    def batch(self, size: int) -> np.ndarray:
        out: List[int] = []
        while len(out) < size:
            if self.pos >= len(self.order):
                self._new_epoch()
            take = min(size - len(out), len(self.order) - self.pos)
            idx = self.order[self.pos : self.pos + take]
            out.extend(int(x) for x in self.starts[idx])
            self.pos += take
        return np.asarray(out, dtype=np.int64)

    def save_state(self) -> dict:
        return {
            "kind": "epoch",
            "order": self.order.tolist(),
            "pos": self.pos,
            "rng": self.rng.bit_generator.state,
        }

    def load_state(self, state: dict) -> None:
        if not isinstance(state, dict) or state.get("kind") != "epoch":
            raise ValueError(
                "checkpoint was written with the random WindowSampler; "
                "restart with --init or use the old sampler"
            )
        self.order = np.asarray(state["order"], dtype=np.int64)
        self.pos = int(state["pos"])
        self.rng.bit_generator.state = state["rng"]


def validation_offsets(stream: TokenStream, n_windows: int) -> np.ndarray:
    """Evenly spaced, deterministic windows covering the validation split."""
    if n_windows < 1:
        raise ValueError("need at least one validation window")
    return np.linspace(0, stream.max_offset, n_windows, dtype=np.int64)


# ---------------------------------------------------------------------------
# Schedule / optimiser
# ---------------------------------------------------------------------------
def learning_rate(step: int, args: argparse.Namespace) -> float:
    """Linear warmup, then cosine decay from ``lr`` to ``min_lr``."""
    warmup = max(1, args.warmup)
    if step < warmup:
        return args.lr * (step + 1) / warmup
    total = max(args.steps, warmup + 1)
    if step >= total:
        return args.min_lr
    progress = (step - warmup) / max(1, total - warmup)
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (
        1.0 + math.cos(math.pi * progress)
    )


def build_lr_schedulers(
    optimizer: torch.optim.Optimizer, args: argparse.Namespace
) -> list:
    if args.lr_schedule != "onecycle":
        return []
    matrix, adamw = optimizer.optimizers
    initial_lr = args.onecycle_initial_lr
    return [
        torch.optim.lr_scheduler.OneCycleLR(
            matrix,
            max_lr=[args.lr * args.ademamix_lr_scale],
            total_steps=args.steps,
            pct_start=args.onecycle_pct_start,
            anneal_strategy="cos",
            cycle_momentum=False,
            div_factor=args.lr * args.ademamix_lr_scale / initial_lr,
            final_div_factor=initial_lr / args.min_lr,
        ),
        torch.optim.lr_scheduler.OneCycleLR(
            adamw,
            max_lr=[args.lr, args.lr * args.router_lr_scale],
            total_steps=args.steps,
            pct_start=args.onecycle_pct_start,
            anneal_strategy="cos",
            cycle_momentum=False,
            div_factor=args.lr / initial_lr,
            final_div_factor=initial_lr / args.min_lr,
        ),
    ]


def scheduler_state_dicts(schedulers: list) -> Optional[list]:
    return [scheduler.state_dict() for scheduler in schedulers] or None


class AdEMAMix(torch.optim.Optimizer):
    """AdamW with a fast and a slow gradient EMA (AdEMAMix)."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: Tuple[float, float, float] = (0.9, 0.999, 0.9999),
        alpha: float = 8.0,
        beta3_warmup: Optional[int] = None,
        alpha_warmup: Optional[int] = None,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        defaults = dict(
            lr=lr,
            betas=betas,
            alpha=alpha,
            beta3_warmup=beta3_warmup,
            alpha_warmup=alpha_warmup,
            eps=eps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

    @staticmethod
    def _linear_warmup(step: int, end: float, start: float, warmup: int) -> float:
        if step < warmup:
            a = step / float(max(1, warmup))
            return (1.0 - a) * start + a * end
        return end

    @staticmethod
    def _linear_hl_warmup(
        step: int, beta_end: float, beta_start: float, warmup: int
    ) -> float:
        def half_life(beta: float) -> float:
            return math.log(0.5) / math.log(beta + 1e-8) - 1.0

        if step < warmup:
            a = step / float(max(1, warmup))
            t = (1.0 - a) * half_life(beta_start) + a * half_life(beta_end)
            return math.pow(0.5, 1.0 / (t + 1.0))
        return beta_end

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            lmbda = group["weight_decay"]
            eps = group["eps"]
            beta1, beta2, beta3_final = group["betas"]
            beta3_warmup = group["beta3_warmup"]
            alpha_final = group["alpha"]
            alpha_warmup = group["alpha_warmup"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("AdEMAMix does not support sparse gradients")

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg_fast"] = (
                        torch.zeros_like(p, memory_format=torch.preserve_format)
                        if beta1 != 0.0
                        else None
                    )
                    state["exp_avg_slow"] = torch.zeros_like(
                        p, memory_format=torch.preserve_format
                    )
                    state["exp_avg_sq"] = torch.zeros_like(
                        p, memory_format=torch.preserve_format
                    )

                exp_avg_fast = state["exp_avg_fast"]
                exp_avg_slow = state["exp_avg_slow"]
                exp_avg_sq = state["exp_avg_sq"]

                state["step"] += 1
                bias_correction1 = 1 - beta1 ** state["step"]
                bias_correction2 = 1 - beta2 ** state["step"]

                alpha = (
                    self._linear_warmup(state["step"], alpha_final, 0.0, alpha_warmup)
                    if alpha_warmup is not None
                    else alpha_final
                )
                beta3 = (
                    self._linear_hl_warmup(
                        state["step"], beta3_final, beta1, beta3_warmup
                    )
                    if beta3_warmup is not None
                    else beta3_final
                )

                if beta1 != 0.0:
                    exp_avg_fast.mul_(beta1).add_(grad, alpha=1 - beta1)
                else:
                    exp_avg_fast = grad
                exp_avg_slow.mul_(beta3).add_(grad, alpha=1 - beta3)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)
                update = (
                    exp_avg_fast.div(bias_correction1) + alpha * exp_avg_slow
                ) / denom
                update.add_(p, alpha=lmbda)
                p.add_(-lr * update)

        return loss


class ChainedOptimizer(torch.optim.Optimizer):
    """Chain of optimizers stepped in order (AdEMAMix + AdamW)."""

    def __init__(self, optimizers: List[torch.optim.Optimizer]):
        if not optimizers:
            raise ValueError("ChainedOptimizer requires at least one optimizer")
        self.optimizers = optimizers
        groups = [g for o in optimizers for g in o.param_groups]
        super().__init__(groups, optimizers[0].defaults)

    @torch.no_grad()
    def step(self):
        for optimizer in self.optimizers:
            optimizer.step()

    def zero_grad(self, set_to_none: bool = True):
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return {"optimizers": [o.state_dict() for o in self.optimizers]}

    def load_state_dict(self, state_dict):
        for optimizer, data in zip(self.optimizers, state_dict["optimizers"]):
            optimizer.load_state_dict(data)


def build_optimizer(
    model: nn.Module, args: argparse.Namespace
) -> torch.optim.Optimizer:
    """AdEMAMix for matrix parameters; AdamW for norms/biases/router."""
    router, matrix_params, adamw_no_decay = [], [], []
    for pname, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # Embeddings and the layer router stay on AdamW: their rows are
        # meaningful directions and must not be orthogonally rewritten.
        if pname.startswith("layer_router."):
            router.append(param)
        elif pname == "embedding.weight" or param.ndim < 2:
            adamw_no_decay.append(param)
        else:
            matrix_params.append(param)

    # Norms/biases and the inter-layer router use AdamW with no weight decay.
    adamw_groups = [
        {"params": adamw_no_decay, "weight_decay": 0.0, "lr": args.lr},
        {
            "params": router,
            "weight_decay": 0.0,
            "lr": args.lr * args.router_lr_scale,
            "lr_scale": args.router_lr_scale,
        },
    ]
    adamw = torch.optim.AdamW(
        adamw_groups, lr=args.lr, betas=(args.beta1, args.beta2), eps=args.eps
    )

    matrix_groups = [
        {
            "params": matrix_params,
            "lr": args.lr * args.ademamix_lr_scale,
            "lr_scale": args.ademamix_lr_scale,
            "weight_decay": args.wd,
        }
    ]
    ademamix = AdEMAMix(
        matrix_groups,
        lr=args.lr * args.ademamix_lr_scale,
        betas=(args.beta1, args.ademamix_beta2, args.ademamix_beta3),
        alpha=args.ademamix_alpha,
        beta3_warmup=args.ademamix_beta3_warmup or None,
        alpha_warmup=args.ademamix_alpha_warmup or None,
        eps=args.eps,
        weight_decay=args.wd,
    )
    return ChainedOptimizer([ademamix, adamw])


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def autocast(device: torch.device, use_bf16: bool):
    if use_bf16 and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def accumulate_route_metrics(sums: dict, metrics: dict, weight: float = 1.0) -> None:
    for key, value in metrics.items():
        value = value.detach().float()
        if key in sums:
            sums[key] += value * weight
        else:
            sums[key] = value * weight


def finalize_route_metrics(sums: dict, weight: float) -> dict:
    return {key: value / max(weight, 1) for key, value in sums.items()}


def route_metrics_to_dict(metrics: dict) -> dict:
    return {
        key: (value.float().cpu().tolist() if value.ndim else float(value))
        for key, value in metrics.items()
    }


def format_route_metrics(metrics: dict) -> str:
    if not metrics:
        return "route n/a"
    freq = metrics.get("route_layer_freq")
    freq_text = ""
    if freq is not None:
        freq_text = " freq=[" + ",".join(f"{float(v):.2f}" for v in freq) + "]"
    return (
        "route "
        f"ent={float(metrics['route_entropy']):.3f} "
        f"unique={float(metrics['route_unique_fraction']):.2f} "
        f"dead={float(metrics['route_dead_fraction']):.2f} "
        f"dom={float(metrics['route_dominance']):.2f} "
        f"maxp={float(metrics['route_mean_max_prob']):.2f} "
        f"self={float(metrics['route_self_rate']):.2f} "
        f"repeat={float(metrics['route_repeat_rate']):.2f} "
        f"reuse={float(metrics['route_reuse_penalty']):.3f} "
        f"maxvis={float(metrics['route_max_visits']):.1f} "
        f"posimb={float(metrics['route_position_imbalance']):.3f} "
        f"hmass={float(metrics['route_history_mass']):.3f} "
        f"diversity={float(metrics['route_path_diversity']):.2f}"
        f"{freq_text}"
    )


@torch.no_grad()
def evaluate(
    model: MetaModel,
    stream: TokenStream,
    offsets: np.ndarray,
    batch_size: int,
    device: torch.device,
    use_bf16: bool,
    bytes_per_token: float = 0.0,
) -> Tuple[float, float, float, dict]:
    """Token-weighted mean of loss, CE, aux and routing diagnostics."""
    model.eval()
    loss_sum = ce_sum = aux_sum = 0.0
    route_sums: dict = {}
    n_tokens = 0

    for start in range(0, len(offsets) - batch_size + 1, batch_size):
        chunk = offsets[start : start + batch_size]
        ids, targets = stream.batch(chunk)
        ids = ids.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with autocast(device, use_bf16):
            loss, ce, aux, metrics = compute_model_loss(
                model, ids, targets, bytes_per_token=bytes_per_token
            )
        n = ids.numel()
        loss_sum += float(loss) * n
        ce_sum += float(ce) * n
        aux_sum += float(aux) * n
        accumulate_route_metrics(route_sums, metrics, n)
        n_tokens += n

    model.train()
    if n_tokens == 0:
        return float("nan"), float("nan"), float("nan"), {}
    return (
        loss_sum / n_tokens,
        ce_sum / n_tokens,
        aux_sum / n_tokens,
        finalize_route_metrics(route_sums, n_tokens),
    )


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------
def checkpoint_paths(out: Path) -> Dict[str, Path]:
    parent, name = out.parent, out.name
    return {
        "last": parent / f"{name}.pt",
        "best": parent / f"{name}_best.pt",
        "interrupt": parent / f"{name}_interrupt.pt",
        "numerical_failure": parent / f"{name}_numerical_failure.pt",
    }


def save_checkpoint(
    path: Path,
    model: MetaModel,
    optimizer: torch.optim.Optimizer,
    cfg: ModelConfig,
    args: argparse.Namespace,
    step: int,
    best_val: float,
    sampler,
    schedulers: Optional[list] = None,
) -> None:
    sampler_state = sampler.save_state()
    torch_state = torch.get_rng_state()
    cuda_state = (
        [torch.cuda.get_rng_state(args.device)]
        if torch.cuda.is_available()
        else []
    )
    if is_distributed():
        world_size = dist.get_world_size()
        sampler_states = [None] * world_size
        torch_states = [None] * world_size
        cuda_states = [None] * world_size
        dist.all_gather_object(sampler_states, sampler_state)
        dist.all_gather_object(torch_states, torch_state)
        dist.all_gather_object(cuda_states, cuda_state)
    else:
        sampler_states = [sampler_state]
        torch_states = [torch_state]
        cuda_states = [cuda_state]
    if not is_main_process():
        return

    payload = {
        "format": "metamodel-torch-3",
        "config": cfg.to_dict(),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "lr_schedule": args.lr_schedule,
        "lr_schedulers": scheduler_state_dicts(schedulers or []),
        "step": step,
        "best_val": best_val,
        "args": {
            k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
        },
        "world_size": len(sampler_states),
        "sampler_states": sampler_states,
        "numpy_rng": sampler_states[0],
        "torch_rng_states": torch_states,
        "torch_rng": torch_states[0],
    }
    if cuda_states and cuda_states[0]:
        payload["cuda_rng_states"] = cuda_states
        payload["cuda_rng"] = cuda_states[0]

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / (path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"checkpoint not found: {path}")
    return torch.load(path, map_location="cpu", weights_only=False)


def pick_resume(args: argparse.Namespace) -> Optional[Path]:
    paths = checkpoint_paths(args.out)
    if args.resume in (None, "", "none"):
        return None
    if args.resume != "auto":
        return Path(args.resume)

    existing = [p for p in (paths["last"], paths["interrupt"]) if p.exists()]
    if not existing:
        print("resume auto: no checkpoint found; falling back to --init / scratch")
        return None
    chosen = max(existing, key=lambda p: p.stat().st_mtime)
    print(f"resume auto: {chosen}")
    return chosen


def pick_init(args: argparse.Namespace) -> Optional[Path]:
    if args.init in (None, "", "none"):
        return None
    return Path(args.init)


def checkpoint_config(
    ckpt: dict,
    cfg: ModelConfig,
    vocab: int,
    args: argparse.Namespace,
    source: Path,
) -> ModelConfig:
    """Adopt the architecture stored in a checkpoint, warning on CLI drift."""
    if "sinkhorn_iters" in ckpt["config"] or any(
        key.startswith("mixer.") for key in ckpt["model"]
    ):
        raise SystemExit(
            f"{source} uses the old sequential Birkhoff architecture; "
            "this version uses the current layer-routed decoder layout. "
            "Start a new run (or choose a different --out)."
        )
    saved_cfg = ModelConfig.from_dict(ckpt["config"])
    if saved_cfg.vocab_size != vocab:
        raise SystemExit(
            f"{source}: checkpoint vocab {saved_cfg.vocab_size} != "
            f"manifest vocab {vocab}; pass a matching --meta"
        )
    mismatched = [k for k in ARCH_FIELDS if getattr(saved_cfg, k) != getattr(cfg, k)]
    if mismatched:
        details = ", ".join(
            f"{k}: ckpt={getattr(saved_cfg, k)!r} cli={getattr(cfg, k)!r}"
            for k in mismatched
        )
        print(f"warning: using architecture from {source} ({details})")
    saved_cfg.max_seq_len = max(saved_cfg.max_seq_len, args.max_seq_len or args.seq_len)
    return saved_cfg


def _extend_moe_router(key: str, base: torch.Tensor, own: torch.Tensor) -> bool:
    """True when a base MoA router can be partially copied into an expanded one."""
    router_keys = (
        "moe.gate.weight",
        "moe.gate.bias",
        "moe.down_gate.weight",
        "moe.down_gate.bias",
    )
    if not key.endswith(router_keys):
        return False
    if base.dim() != own.dim():
        return False
    return base.shape[1:] == own.shape[1:] and base.shape[0] != own.shape[0]


def load_base_weights(
    model: MetaModel,
    state: Dict[str, torch.Tensor],
    source: Path,
) -> None:
    """Load every tensor whose name and shape match; ignore everything else.

    The base checkpoint does not need to share the current architecture: only
    tensors with the same key and shape are copied.  Missing keys, shape
    mismatches and checkpoint tensors the model does not use are skipped.
    Expanded MoA routers are the exception: the overlapping expert rows are
    copied when the base has a different expert count, which carries the
    removed packed-attention MoA into the surviving expanded block.  Missing
    tensors retain the model's random initialization.
    """
    if not state:
        raise SystemExit(f"{source}: checkpoint contains no model weights")

    base_state: Dict[str, torch.Tensor] = {}
    for key, value in state.items():
        key = key.removeprefix("_orig_mod.").removeprefix("module.")
        base_state[key] = value

    own_state = model.state_dict()
    matched: Dict[str, torch.Tensor] = {}
    partial = []
    missing = []
    mismatched = []
    for key, tensor in own_state.items():
        other = base_state.get(key)
        if other is None:
            missing.append(key)
        elif tuple(other.shape) == tuple(tensor.shape):
            matched[key] = other
        elif _extend_moe_router(key, other, tensor):
            partial.append((key, min(other.shape[0], tensor.shape[0])))
        else:
            mismatched.append((key, tuple(other.shape), tuple(tensor.shape)))

    model.load_state_dict(matched, strict=False)
    for key, rows in partial:
        with torch.no_grad():
            own_state[key][:rows].copy_(base_state[key][:rows])

    unused = [key for key in base_state if key not in own_state]
    loaded = len(matched) + len(partial)
    print(
        f"init     : {source} | loaded {loaded:,}/{len(own_state):,} "
        f"tensors ({len(partial)} partial MoA router rows)"
    )
    print(
        f"           skipped {len(missing)} missing, {len(mismatched)} shape "
        f"mismatch, {len(unused)} unused | missing tensors keep random init"
    )
    emb_params = model.embedding_parameters()
    total_params = model.num_parameters()
    emb_state = "loaded" if "embedding.weight" in matched else "not loaded"
    print(
        f"           embedding: {emb_params:,} params | "
        f"{emb_params / total_params:.2%} of model | {emb_state} from base"
    )
    if mismatched:
        preview = "; ".join(
            f"{key} {base_shape}->{model_shape}"
            for key, base_shape, model_shape in mismatched[:3]
        )
        print(f"           shape mismatch: {preview}")
    if unused:
        print(f"           unused base keys: {', '.join(unused[:3])}")
    if loaded == 0:
        print("warning  : base checkpoint contributed no compatible tensors")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_int_tuple(value: str) -> Tuple[int, ...]:
    if not value.strip():
        return ()
    return tuple(int(part.strip()) for part in value.split(",") if part.strip())


def make_config(args: argparse.Namespace, vocab: int) -> ModelConfig:
    max_seq_len = args.max_seq_len or args.seq_len
    anchor_after = parse_int_tuple(args.anchor_after_hops)
    return ModelConfig(
        vocab_size=vocab,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        n_experts=args.n_experts,
        top_k=args.top_k,
        max_seq_len=max_seq_len,
        moe_ratio=args.moe_ratio,
        moe_aux_coef=args.moe_aux,
        layer_hops=args.layer_hops or 2 * args.n_layers,
        layer_router_temperature=args.layer_temp,
        layer_router_input=args.layer_router_input,
        layer_gumbel=not args.no_layer_gumbel,
        auto_anchor_layers=not args.no_auto_anchor_layers,
        num_routed_blocks=args.num_routed_blocks,
        linear_routed_attention=not args.no_linear_routed_attention,
        linear_attention_chunk_size=args.linear_attention_chunk_size,
        layer_balance_coef=args.layer_balance,
        layer_history_decay=args.layer_history_decay,
        anchor_layers=parse_int_tuple(args.anchor_layers),
        anchor_after_hops=anchor_after or None,
        aux_mean=not args.no_aux_mean,
        final_norm=args.final_norm,
        final_norm_init=args.final_norm_init,
        logit_softcap=args.logit_softcap,
    )


def main(argv: Optional[list] = None) -> int:
    args = parse_args(argv)
    if args.distributed:
        dist.init_process_group(backend="nccl")
    main_process = is_main_process()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed + args.rank)
    if args.device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    device = args.device
    vocab, bins, meta = load_manifest(args.meta)
    train_bytes_per_token, val_bytes_per_token = resolve_bytes_per_token(
        meta, args.bytes_per_token
    )
    train_stream = TokenStream(bins["train"], args.seq_len)
    val_stream = TokenStream(bins["val"], args.seq_len)

    print(f"meta     : {args.meta}")
    print(f"train    : {train_stream.path.name}  {train_stream.tokens:,} tokens")
    print(f"val      : {val_stream.path.name}  {val_stream.tokens:,} tokens")
    if train_bytes_per_token > 0 and val_bytes_per_token > 0:
        print(
            f"bpb      : train bytes/token={train_bytes_per_token:.6f} "
            f"val bytes/token={val_bytes_per_token:.6f}"
        )
    else:
        print("bpb      : unavailable (manifest has no UTF-8 bytes/token)")
    for split, stream in (("train", train_stream), ("val", val_stream)):
        expected = meta.get("splits", {}).get(split, {}).get("tokens")
        if expected is not None and int(expected) != stream.tokens:
            print(
                f"warning  : {split} manifest says {int(expected):,} tokens, "
                f"file has {stream.tokens:,}"
            )
    print(f"device   : {device}  autocast={'bf16' if args.use_bf16 else 'fp32'}")

    tokens_per_step = (
        args.batch * args.grad_accum * args.seq_len * args.world_size
    )
    if args.steps == 0:
        if args.epoch_sampler:
            args.steps = epoch_window_steps(
                train_stream.tokens, args.seq_len, tokens_per_step
            )
            print(
                f"epoch    : non-overlapping windows, "
                f"{train_stream.tokens:,} train tokens / "
                f"{tokens_per_step:,} tokens per step -> {args.steps:,} steps"
            )
        else:
            args.steps = epoch_steps(train_stream.tokens, tokens_per_step)
            print(
                f"epoch    : random windows, "
                f"{train_stream.tokens:,} train tokens / "
                f"{tokens_per_step:,} tokens per step -> {args.steps:,} steps"
            )

    # ---- config; --resume adopts the exact run, --init does not ---------
    cfg = make_config(args, vocab)
    resume_path = pick_resume(args)
    init_path = pick_init(args)
    ckpt = load_checkpoint(resume_path) if resume_path else None
    init_ckpt = None
    start_step, best_val = 0, float("inf")

    if ckpt is not None:
        if init_path is not None:
            print(f"note     : --init {init_path} ignored while resuming")
        cfg = checkpoint_config(ckpt, cfg, vocab, args, resume_path)
        start_step = int(ckpt.get("step", 0))
        best_val = float(ckpt.get("best_val", float("inf")))
    elif init_path is not None:
        init_ckpt = load_checkpoint(init_path)
        if "model" not in init_ckpt:
            raise SystemExit(f"{init_path}: checkpoint has no 'model' weights")
        # Keep the CLI architecture: the base only contributes tensors that
        # match the current model by name and shape.

    # ---- model / optimiser ---------------------------------------------
    raw_model = MetaModel(cfg).to(device)
    raw_model.grad_checkpointing = args.grad_checkpoint
    optimizer = build_optimizer(raw_model, args)
    schedulers = build_lr_schedulers(optimizer, args)
    print(
        f"optim    : AdEMAMix matrices lr x{args.ademamix_lr_scale:g} "
        f"(alpha {args.ademamix_alpha:g}, betas "
        f"{args.beta1:g}/{args.ademamix_beta2:g}/{args.ademamix_beta3:g}, "
        f"warmup {args.ademamix_alpha_warmup}/{args.ademamix_beta3_warmup}, "
        f"wd {args.wd:g}) + AdamW norms/biases/router "
        f"(router lr x{args.router_lr_scale:g})"
    )
    sampler = (
        EpochWindowSampler(train_stream, args.seed + args.rank)
        if args.epoch_sampler
        else WindowSampler(train_stream, args.seed + args.rank)
    )

    if ckpt is not None:
        try:
            raw_model.load_state_dict(ckpt["model"])
        except RuntimeError as exc:
            raise SystemExit(
                f"{resume_path}: cannot resume with the current architecture "
                f"({exc}); use --base <path> to load matching tensors instead"
            ) from exc
        saved_optimizer = str((ckpt.get("args") or {}).get("optimizer", "unknown"))
        saved_schedule = str(ckpt.get("lr_schedule", "cosine"))
        if saved_schedule != args.lr_schedule:
            raise SystemExit(
                f"checkpoint schedule={saved_schedule}, requested={args.lr_schedule}; "
                "use --init <checkpoint> to start a fresh schedule from these weights"
            )
        if schedulers:
            saved_schedulers = ckpt.get("lr_schedulers")
            if not saved_schedulers:
                raise SystemExit(
                    f"{resume_path}: OneCycleLR state is missing; "
                    "use --init <checkpoint> to start a fresh schedule"
                )
            if args.reset_optimizer:
                raise SystemExit("OneCycleLR resume cannot reset the optimizer; use --init")
        if args.reset_optimizer:
            print("optimizer: reset (checkpoint optimizer state ignored)")
        elif saved_optimizer != args.optimizer:
            print(
                f"optimizer: checkpoint={saved_optimizer}, "
                f"requested={args.optimizer}; resetting optimizer state"
            )
        else:
            try:
                optimizer.load_state_dict(ckpt["optimizer"])
            except (ValueError, RuntimeError) as exc:
                raise SystemExit(
                    f"{resume_path}: cannot restore optimizer state ({exc}); "
                    "use --reset_optimizer to rebuild it, or --base <path> "
                    "to start a fresh run from these weights"
                ) from exc
        if schedulers:
            for scheduler, state in zip(schedulers, saved_schedulers):
                scheduler.load_state_dict(state)
        saved_world_size = int(ckpt.get("world_size", 1))
        if saved_world_size != args.world_size:
            raise SystemExit(
                f"checkpoint world_size={saved_world_size}, requested={args.world_size}; "
                "resume with the same GPU count or use --init for a fresh run"
            )
        sampler_states = ckpt.get("sampler_states")
        if sampler_states is None:
            if args.world_size > 1:
                raise SystemExit("legacy single-rank checkpoint cannot resume DDP exactly")
            sampler_states = [ckpt["numpy_rng"]]
        sampler.load_state(sampler_states[args.rank])
        torch_states = ckpt.get("torch_rng_states")
        if torch_states is None:
            torch_states = [ckpt["torch_rng"]] * args.world_size
        torch.set_rng_state(torch_states[args.rank])
        cuda_states = ckpt.get("cuda_rng_states")
        if device.type == "cuda" and cuda_states is not None:
            state = cuda_states[args.rank]
            if isinstance(state, (list, tuple)):
                state = state[min(args.local_rank, len(state) - 1)]
            torch.cuda.set_rng_state(state, device=device)
        elif device.type == "cuda" and "cuda_rng" in ckpt:
            state = ckpt["cuda_rng"]
            if isinstance(state, (list, tuple)):
                state = state[min(args.local_rank, len(state) - 1)]
            torch.cuda.set_rng_state(state, device=device)
        print(f"resumed  : {resume_path} at step {start_step} (best {best_val:.4f})")
    elif init_ckpt is not None:
        load_base_weights(raw_model, init_ckpt["model"], init_path)
        if cfg.final_norm and cfg.final_norm_init != 1.0:
            with torch.no_grad():
                raw_model.head_norm.weight.fill_(cfg.final_norm_init)
            print(f"head_norm: initialised to {cfg.final_norm_init:g}")
        print("start    : step 0 (fresh optimizer and LR schedule)")
    else:
        torch.manual_seed(args.seed + args.rank)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed + args.rank)

    model = raw_model
    if args.distributed:
        model = DDP(
            raw_model,
            device_ids=[args.local_rank],
            output_device=args.local_rank,
            find_unused_parameters=True,
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
            bucket_cap_mb=128,
        )
    elif args.compile:
        print("note: torch.compile is experimental on this platform")
        try:
            model = torch.compile(raw_model)
        except Exception as exc:  # pragma: no cover - depends on the platform
            print(f"torch.compile unavailable: {exc}")
            model = raw_model

    n_params = raw_model.num_parameters()
    print(
        f"model    : {n_params:,} params | D={cfg.d_model} H={cfg.n_heads} "
        f"S={cfg.n_layers} E={cfg.n_experts} K={cfg.top_k} "
        f"ratio={cfg.moe_ratio} moa=1 "
        f"R_blocks={cfg.num_routed_blocks} R_size={cfg.layers_per_routed_block} "
        f"anchors={list(cfg.anchor_layers)} execs={cfg.total_layer_executions} "
        f"router={cfg.layer_router_input}/gumbel={cfg.layer_gumbel} | "
        f"balance={cfg.layer_balance_coef:g}/ema={cfg.layer_history_decay:g} | "
        f"L={args.seq_len} B={args.batch} GA={args.grad_accum}"
    )
    emb_params = raw_model.embedding_parameters()
    print(
        f"embedding: {emb_params:,} params | "
        f"{emb_params / n_params:.2%} of model | "
        f"{cfg.vocab_size:,} x {cfg.d_model} (tied output head)"
    )
    if args.lr_schedule == "onecycle":
        print(
            f"schedule : {args.steps} steps x {tokens_per_step:,} tokens "
            f"= {args.steps * tokens_per_step:,} tokens | OneCycleLR "
            f"{args.onecycle_initial_lr:g} -> {args.lr:g} -> {args.min_lr:g} "
            f"| warmup {args.onecycle_pct_start:.0%}"
        )
    else:
        print(
            f"schedule : {args.steps} steps x {tokens_per_step:,} tokens "
            f"= {args.steps * tokens_per_step:,} tokens | cosine lr {args.lr:g} -> "
            f"{args.min_lr:g} | warmup {args.warmup}"
        )

    if start_step >= args.steps:
        print(f"nothing to do: checkpoint is already at step {start_step}")
        if is_distributed():
            dist.destroy_process_group()
        return 0

    # ---- validation windows (fixed for the whole run) ------------------
    eval_windows = args.eval_batches * args.batch
    val_offsets = validation_offsets(val_stream, eval_windows)
    paths = checkpoint_paths(args.out)
    paths["last"].parent.mkdir(parents=True, exist_ok=True)
    stop_path = Path(str(args.out) + ".STOP")

    probe = None
    probe_grad_every = max(1, args.probe_grad_every)
    if main_process:
        try:
            from tc_probe import Probe  # type: ignore

            probe = Probe()
            if probe.enabled:
                probe.watch(raw_model)
                print(f"probe    : tc_probe on (grad every {probe_grad_every} steps)")
            else:
                probe = None
        except Exception as exc:
            print(f"probe    : unavailable ({exc})")

    # ---- training loop --------------------------------------------------
    raw_model.train()
    last_log_time = time.perf_counter()
    last_metrics_time = last_log_time
    last_log_step = start_step
    last_completed = start_step
    interrupted = False

    try:
        for step in range(start_step, args.steps):
            tc_stop = os.environ.get("TC_STOP_FILE", "")
            local_stop = (
                stop_path.exists()
                or bool(tc_stop and Path(tc_stop).exists())
                or bool(probe is not None and probe.should_stop())
            )
            if is_distributed():
                stop_flag = torch.tensor(int(local_stop), device=device)
                dist.all_reduce(stop_flag, op=dist.ReduceOp.MAX)
                local_stop = bool(stop_flag.item())
            if local_stop:
                if main_process:
                    print("\nstop file detected")
                stop_path.unlink(missing_ok=True)
                interrupted = True
                break
            completed = step + 1
            if schedulers:
                lr = schedulers[0].get_last_lr()[0]
            else:
                lr = learning_rate(step, args)
                for group in optimizer.param_groups:
                    group["lr"] = lr * group.get("lr_scale", 1.0)

            for name, param in raw_model.named_parameters():
                if name.startswith("layer_router."):
                    param.requires_grad_(step >= args.router_freeze_steps)

            optimizer.zero_grad(set_to_none=True)
            ce_accum = aux_accum = 0.0
            route_sums: dict = {}
            numerical_failure = False

            for micro_step in range(args.grad_accum):
                offsets = sampler.batch(args.batch)
                ids, targets = train_stream.batch(offsets)
                ids = ids.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)

                sync_context = (
                    model.no_sync()
                    if is_distributed() and micro_step + 1 < args.grad_accum
                    else contextlib.nullcontext()
                )
                with sync_context:
                    with autocast(device, args.use_bf16):
                        loss, ce, aux, metrics = compute_model_loss(
                            model,
                            ids,
                            targets,
                            bytes_per_token=train_bytes_per_token,
                        )
                    if not bool(
                        torch.isfinite(loss)
                        & torch.isfinite(ce)
                        & torch.isfinite(aux)
                    ):
                        numerical_failure = True
                        break
                    (loss / args.grad_accum).backward()

                ce_accum += float(ce)
                aux_accum += float(aux)
                accumulate_route_metrics(route_sums, metrics)

            if is_distributed():
                failure_flag = torch.tensor(int(numerical_failure), device=device)
                dist.all_reduce(failure_flag, op=dist.ReduceOp.MAX)
                numerical_failure = bool(failure_flag.item())
            if numerical_failure:
                raise FloatingPointError(f"non-finite loss at step {completed}")

            grad_norm = torch.nn.utils.clip_grad_norm_(
                raw_model.parameters(), args.clip
            )
            if not all_reduce_bool(torch.isfinite(grad_norm), device):
                raise FloatingPointError(f"non-finite gradient norm at step {completed}")
            if probe is not None and completed % probe_grad_every == 0:
                probe.step(completed)
            optimizer.step()
            if completed < args.steps:
                for scheduler in schedulers:
                    scheduler.step()

            if completed % 1000 == 0:
                finite_parameters = all(
                    torch.isfinite(param).all() for param in raw_model.parameters()
                )
                if not all_reduce_bool(finite_parameters, device):
                    raise FloatingPointError(
                        f"non-finite model parameter after optimizer step {completed}"
                    )

            last_completed = completed
            ce_mean = ce_accum / args.grad_accum
            aux_mean = aux_accum / args.grad_accum
            route_mean = finalize_route_metrics(route_sums, args.grad_accum)
            sync_metrics = args.log_every > 0 and (
                completed % args.log_every == 0 or completed == args.steps
            )
            if sync_metrics:
                route_mean = all_reduce_route_metrics(route_mean)
                if is_distributed():
                    ce_tensor = torch.tensor(ce_mean, device=device)
                    aux_tensor = torch.tensor(aux_mean, device=device)
                    dist.all_reduce(ce_tensor, op=dist.ReduceOp.SUM)
                    dist.all_reduce(aux_tensor, op=dist.ReduceOp.SUM)
                    ce_mean = float(ce_tensor / args.world_size)
                    aux_mean = float(aux_tensor / args.world_size)

            if probe is not None:
                now_m = time.perf_counter()
                tps_m = tokens_per_step / max(now_m - last_metrics_time, 1e-9)
                last_metrics_time = now_m
                probe.metrics(
                    completed,
                    {
                        "loss": ce_mean + aux_mean,
                        "ce": ce_mean,
                        "aux": aux_mean,
                        "lr": lr,
                        "grad_norm": float(grad_norm),
                        "tps": tps_m,
                        **route_metrics_to_dict(route_mean),
                    },
                )

            if main_process and args.log_every > 0 and (
                completed % args.log_every == 0 or completed == args.steps
            ):
                now = time.perf_counter()
                elapsed = max(now - last_log_time, 1e-9)
                tok_s = (completed - last_log_step) * tokens_per_step / elapsed
                memory = (
                    torch.cuda.max_memory_allocated() / 2**20
                    if device.type == "cuda"
                    else 0.0
                )
                bpb_mean = float(route_mean.get("bpb", float("nan")))
                bpb_text = f" bpb {bpb_mean:.4f}" if math.isfinite(bpb_mean) else ""
                print(
                    f"step {completed:>6}/{args.steps} | lr {lr:.2e} | "
                    f"loss {ce_mean + aux_mean:.4f} ce {ce_mean:.4f} "
                    f"aux {aux_mean:.4f}{bpb_text} | gnorm {float(grad_norm):.2f} | "
                    f"{tok_s / 1000:.1f}k tok/s | {memory:.0f} MiB"
                )
                print(format_route_metrics(route_mean))
                if os.environ.get("MM_TCD_METRICS") == "1":
                    # TensorConsole's stdout parser expects this exact layout.
                    print(
                        f" step {completed} ce {ce_mean:.6f} aux {aux_mean:.6f} "
                        f"fm 0.0 lr {lr:.8e} |g| {float(grad_norm):.6f} "
                        f"train {n_params}/{n_params} {tok_s:.3f} tok/s nodes 0"
                    )
                last_log_time, last_log_step = now, completed

            if args.stop_at and completed >= args.stop_at:
                print(f"stop_at  : {args.stop_at} reached")
                interrupted = True
                break

            should_eval = completed == args.steps or (
                args.eval_every > 0 and completed % args.eval_every == 0
            )
            if not should_eval:
                continue

            if main_process:
                val_loss, val_ce, val_aux, val_route = evaluate(
                    model,
                    val_stream,
                    val_offsets,
                    args.batch,
                    device,
                    args.use_bf16,
                    bytes_per_token=val_bytes_per_token,
                )
            else:
                val_loss = None
            if is_distributed():
                val_box = [val_loss]
                dist.broadcast_object_list(val_box, src=0)
                val_loss = val_box[0]
            if not math.isfinite(val_loss):
                raise FloatingPointError(
                    f"non-finite validation loss at step {completed}"
                )
            if main_process:
                val_bpb = float(val_route.get("bpb", float("nan")))
                val_bpb_text = f" bpb {val_bpb:.4f}" if math.isfinite(val_bpb) else ""
                print(
                    f"eval  {completed:>6}/{args.steps} | loss {val_loss:.4f} "
                    f"ce {val_ce:.4f} aux {val_aux:.4f}{val_bpb_text}"
                )
                print(format_route_metrics(val_route))

            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(
                    paths["best"],
                    raw_model,
                    optimizer,
                    cfg,
                    args,
                    completed,
                    best_val,
                    sampler,
                    schedulers,
                )
                if main_process:
                    print(f"       saved best -> {paths['best']}")

            if completed < args.steps:
                save_checkpoint(
                    paths["last"],
                    raw_model,
                    optimizer,
                    cfg,
                    args,
                    completed,
                    best_val,
                    sampler,
                    schedulers,
                )
            last_log_time, last_log_step = time.perf_counter(), completed

    except FloatingPointError as exc:
        print(f"\nnumerical failure: {exc}; optimizer step skipped")
        save_checkpoint(
            paths["numerical_failure"],
            raw_model,
            optimizer,
            cfg,
            args,
            last_completed,
            best_val,
            sampler,
            schedulers,
        )
        if main_process:
            print(f"saved    : {paths['numerical_failure']}")
        if is_distributed():
            dist.destroy_process_group()
        return 1
    except KeyboardInterrupt:
        interrupted = True
        print("\ninterrupted: saving checkpoint ...")

    if probe is not None:
        probe.flush()

    # ---- final / interrupt checkpoint ----------------------------------
    if interrupted:
        save_checkpoint(
            paths["interrupt"],
            raw_model,
            optimizer,
            cfg,
            args,
            last_completed,
            best_val,
            sampler,
            schedulers,
        )
        if main_process:
            print(f"saved    : {paths['interrupt']}")
        if is_distributed():
            dist.destroy_process_group()
        return 130

    save_checkpoint(
        paths["last"],
        raw_model,
        optimizer,
        cfg,
        args,
        args.steps,
        best_val,
        sampler,
        schedulers,
    )
    if main_process:
        print(f"saved    : {paths['last']}")
        print(f"best val : {best_val:.4f} -> {paths['best']}")
    if is_distributed():
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
