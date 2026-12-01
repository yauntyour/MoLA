"""Load a MetaModel checkpoint and complete a text prompt.

Examples
--------
::

    python run.py --prompt "人工智能是"
    python run.py --prompt "def fib(n):" --temperature 0.2 --max_new_tokens 64
    python run.py --ckpt checkpoints/other.pt --prompt "..."
    python run.py                      # interactive prompt loop

The tokenizer is inferred from the checkpoint's training manifest (``args.meta``)
or from the model vocabulary size; override it with ``--tokenizer``.  Prompts
are prefixed with ``<|im_start|>`` unless ``--no_bos`` is given, matching the
document format used by the cache.  Generation stops at ``<|im_end|>`` and
``<|endoftext|>`` by default (``--stop`` overrides the list).

The model has no KV cache: every new token runs a full forward pass over the
current window.  Keep ``--max_new_tokens`` modest or lower ``--max_context``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path
from typing import Iterable, Optional

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from model import MetaModel, ModelConfig

ROOT = Path(__file__).resolve().parent
# train.py writes <out>.pt / <out>_best.pt, with out defaulting to
# checkpoints/Meta-V7.  Prefer the final layer-routed checkpoint, then its best
# snapshot; earlier fixed-order weights are not auto-loaded.
DEFAULT_CKPT = ROOT / "checkpoints/Meta-V7.pt"
DEFAULT_BEST_CKPT = ROOT / "checkpoints/Meta-V7_best.pt"
ARCHIVE_CKPT = ROOT / "checkpoints/archive/Meta-V7.pt"
ARCHIVE_BEST_CKPT = ROOT / "checkpoints/archive/Meta-V7_best.pt"


def find_default_checkpoint() -> Optional[Path]:
    """Return the layer-routed checkpoint, preferring the final snapshot."""
    for path in (
        DEFAULT_CKPT,
        DEFAULT_BEST_CKPT,
        ARCHIVE_CKPT,
        ARCHIVE_BEST_CKPT,
    ):
        if path.is_file():
            return path
    return None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--ckpt",
        type=Path,
        default=None,
        help="checkpoint to load (default: checkpoints/Meta-V7.pt, "
        "else its _best.pt, then checkpoints/archive/Meta-V7.pt)",
    )
    p.add_argument(
        "--tokenizer",
        type=Path,
        default=None,
        help="tokenizer directory (default: inferred from the checkpoint)",
    )
    p.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="prompt text; omit for interactive input (or stdin)",
    )
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument(
        "--max_context",
        type=int,
        default=0,
        help="tokens kept for prompt + completion (0 -> model max_seq_len)",
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="sampling temperature; 0 = greedy",
    )
    p.add_argument("--top_k", type=int, default=50, help="0 = disabled")
    p.add_argument("--top_p", type=float, default=0.9, help="1.0 = disabled")
    p.add_argument("--repetition_penalty", type=float, default=1.0)
    p.add_argument(
        "--stop",
        type=str,
        default="<|im_end|>,<|endoftext|>",
        help="comma-separated stop token strings (empty = none)",
    )
    p.add_argument(
        "--no_bos",
        action="store_true",
        help="do not prepend <|im_start|> to the prompt",
    )
    p.add_argument(
        "--show_special",
        action="store_true",
        help="keep special tokens in the decoded completion",
    )
    p.add_argument(
        "--completion_only",
        action="store_true",
        help="print only the generated continuation",
    )
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dtype", choices=("auto", "bf16", "fp32"), default="auto")
    p.add_argument("--seed", type=int, default=1337)
    return p


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.ckpt is None:
        args.ckpt = find_default_checkpoint()
        if args.ckpt is None:
            parser.error(
                "no retrained FFN checkpoint found; run `python train.py` "
                "or pass --ckpt <path>"
            )
    if args.max_new_tokens < 1:
        parser.error("--max_new_tokens must be >= 1")
    if args.max_context < 0:
        parser.error("--max_context must be >= 0")
    if args.temperature < 0:
        parser.error("--temperature must be >= 0")
    if args.top_k < 0:
        parser.error("--top_k must be >= 0")
    if not 0.0 <= args.top_p <= 1.0:
        parser.error("--top_p must be in [0, 1]")
    if args.repetition_penalty <= 0:
        parser.error("--repetition_penalty must be > 0")
    args.device = pick_device(args.device)
    args.use_bf16 = pick_bf16(args.dtype, args.device)
    return args


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is false")
    return device


def pick_bf16(name: str, device: torch.device) -> bool:
    if name == "fp32":
        return False
    if device.type != "cuda":
        if name == "bf16":
            print("note: bf16 autocast needs CUDA here; running fp32 on CPU")
        return False
    if name == "bf16":
        return True
    return torch.cuda.is_bf16_supported()


def autocast(device: torch.device, use_bf16: bool):
    if use_bf16 and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


# ---------------------------------------------------------------------------
# Checkpoint / tokenizer
# ---------------------------------------------------------------------------
def load_model(path: Path, device: torch.device) -> tuple[MetaModel, ModelConfig, dict]:
    if not path.is_file():
        raise SystemExit(f"checkpoint not found: {path}")

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if "config" not in ckpt or "model" not in ckpt:
        raise SystemExit(f"{path}: not a MetaModel checkpoint")
    if "sinkhorn_iters" in ckpt["config"] or any(
        key.startswith("mixer.") for key in ckpt["model"]
    ):
        raise SystemExit(
            "checkpoint uses the old sequential Birkhoff architecture; "
            "this model.py uses the current layer-routed decoder layout"
        )

    cfg = ModelConfig.from_dict(ckpt["config"])
    model = MetaModel(cfg)
    state = {
        key.removeprefix("_orig_mod."): value for key, value in ckpt["model"].items()
    }
    try:
        model.load_state_dict(state)
    except RuntimeError as exc:
        raise SystemExit(
            f"checkpoint does not match model.py: {exc}\n"
            "hint: older checkpoints can be converted by training from them "
            "with `train.py --base <ckpt>`"
        ) from exc
    model.to(device).eval()
    return model, cfg, ckpt


def _unwrap_preset(meta: dict, meta_path: Path) -> Optional[dict]:
    if "bins" in meta:
        return meta
    presets = meta.get("presets")
    if not isinstance(presets, dict) or not presets:
        return None
    for name in (meta_path.stem, meta_path.stem.removesuffix("_meta")):
        if name in presets:
            return presets[name]
    if len(presets) == 1:
        return next(iter(presets.values()))
    return None


def _tokenizer_candidates(ckpt: dict) -> Iterable[Path]:
    """Yield tokenizer directories recorded in the training manifest."""
    meta_arg = (ckpt.get("args") or {}).get("meta")
    if not meta_arg:
        return

    meta_path = Path(str(meta_arg).replace("\\", "/"))
    if not meta_path.is_absolute():
        meta_path = ROOT / meta_path
    if not meta_path.is_file():
        return

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    preset = _unwrap_preset(meta, meta_path)
    if preset is None:
        return

    tok_field = preset.get("tokenizer")
    if not tok_field:
        return
    tok_path = Path(str(tok_field).replace("\\", "/"))
    if tok_path.is_absolute():
        yield tok_path
        return
    yield ROOT / tok_path
    yield meta_path.parent / tok_path


def resolve_tokenizer(args: argparse.Namespace, ckpt: dict, cfg: ModelConfig) -> Path:
    if args.tokenizer is not None:
        path = args.tokenizer
        if not (path / "tokenizer.json").is_file():
            raise SystemExit(f"tokenizer not found: {path / 'tokenizer.json'}")
        return path

    candidates = list(_tokenizer_candidates(ckpt))
    if cfg.vocab_size <= 8192:
        candidates.append(ROOT / "tokenizer/Minimind")
    elif cfg.vocab_size >= 200_000:
        candidates.append(ROOT / "tokenizer/Qwen")

    for path in candidates:
        if (path / "tokenizer.json").is_file():
            return path
    raise SystemExit("could not resolve the tokenizer; pass --tokenizer <dir>")


def load_tokenizer(path: Path, cfg: ModelConfig) -> Tokenizer:
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()

    max_id = max(tok.get_vocab().values())
    if max_id >= cfg.vocab_size:
        raise SystemExit(
            f"tokenizer max id {max_id} >= model vocab {cfg.vocab_size}; "
            "pass the tokenizer used for this checkpoint"
        )
    return tok


# ---------------------------------------------------------------------------
# Prompt / sampling / generation
# ---------------------------------------------------------------------------
def encode_prompt(tok: Tokenizer, prompt: str, add_bos: bool) -> list[int]:
    ids = tok.encode(prompt, add_special_tokens=False).ids
    if add_bos:
        bos_id = tok.token_to_id("<|im_start|>")
        if bos_id is not None and (not ids or ids[0] != bos_id):
            ids.insert(0, bos_id)
    if not ids:
        raise SystemExit("prompt is empty after tokenization")
    return ids


def parse_stop_ids(tok: Tokenizer, spec: str) -> set[int]:
    ids: set[int] = set()
    for name in spec.split(","):
        name = name.strip()
        if not name:
            continue
        token_id = tok.token_to_id(name)
        if token_id is None:
            print(f"warning: stop token {name!r} is not in the tokenizer")
            continue
        ids.add(token_id)
    return ids


def sample_next(
    logits: torch.Tensor,
    generated: list[int],
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
) -> int:
    """Sample one token from ``logits`` shaped (1, vocab)."""
    logits = logits.float()

    if repetition_penalty != 1.0 and generated:
        ids = torch.tensor(generated, dtype=torch.long, device=logits.device)
        scores = logits[0, ids]
        scores = torch.where(
            scores < 0, scores * repetition_penalty, scores / repetition_penalty
        )
        logits[0, ids] = scores

    if temperature <= 0:
        return int(logits.argmax(dim=-1).item())

    logits = logits / temperature
    if top_k > 0:
        k = min(top_k, logits.size(-1))
        cutoff = torch.topk(logits, k, dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < cutoff, float("-inf"))

    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = probs.cumsum(dim=-1)
        remove = cumulative - probs > top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(
            -1, sorted_idx, sorted_logits
        )

    probs = torch.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


@torch.inference_mode()
def generate(
    model: MetaModel,
    cfg: ModelConfig,
    tok: Tokenizer,
    prompt: str,
    args: argparse.Namespace,
    stops: set[int],
) -> str:
    prompt_ids = encode_prompt(tok, prompt, add_bos=not args.no_bos)

    context_limit = args.max_context or cfg.max_seq_len
    if args.max_context and args.max_context > cfg.max_seq_len:
        print(f"note: --max_context clamped to model max_seq_len {cfg.max_seq_len}")
    context_limit = min(context_limit, cfg.max_seq_len)
    if args.max_new_tokens >= context_limit:
        raise SystemExit(f"--max_new_tokens must be < context limit {context_limit}")

    room = context_limit - args.max_new_tokens
    if len(prompt_ids) > room:
        print(
            f"warning: prompt has {len(prompt_ids)} tokens; " f"keeping the last {room}"
        )
        prompt_ids = prompt_ids[-room:]

    ids = torch.tensor([prompt_ids], dtype=torch.long, device=args.device)
    generated: list[int] = []

    for _ in range(args.max_new_tokens):
        with autocast(args.device, args.use_bf16):
            hidden, _ = model.forward_features(ids)
            logits = F.linear(hidden[:, -1, :], model.embedding.weight)

        next_id = sample_next(
            logits,
            generated,
            args.temperature,
            args.top_k,
            args.top_p,
            args.repetition_penalty,
        )
        generated.append(next_id)
        if next_id in stops:
            break

        next_token = torch.tensor([[next_id]], dtype=torch.long, device=args.device)
        ids = torch.cat((ids, next_token), dim=1)

    return tok.decode(generated, skip_special_tokens=not args.show_special)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)

    torch.manual_seed(args.seed)
    if args.device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    model, cfg, ckpt = load_model(args.ckpt, args.device)
    tokenizer_dir = resolve_tokenizer(args, ckpt, cfg)
    tok = load_tokenizer(tokenizer_dir, cfg)
    stops = parse_stop_ids(tok, args.stop)

    step = ckpt.get("step")
    best_val = ckpt.get("best_val")
    print(f"checkpoint: {args.ckpt}")
    print(f"tokenizer : {tokenizer_dir}")
    print(
        f"model     : {cfg.d_model}d x {cfg.n_layers} layers, "
        f"vocab {cfg.vocab_size}"
    )
    emb_params = model.embedding_parameters()
    total_params = model.num_parameters()
    print(
        f"embedding : {emb_params:,} params | "
        f"{emb_params / total_params:.2%} of model"
    )
    print(f"device    : {args.device} " f"({'bf16' if args.use_bf16 else 'fp32'})")
    if step is not None:
        best = f"  best val {float(best_val):.4f}" if best_val is not None else ""
        print(f"step      : {step}{best}")
    del ckpt  # drop the optimizer state; only the weights are needed now

    def run(prompt: str) -> None:
        completion = generate(model, cfg, tok, prompt, args, stops)
        if args.completion_only:
            print(completion)
        else:
            print(prompt + completion)

    if args.prompt is None and sys.stdin.isatty():
        print("Enter a prompt; Ctrl+C to quit.")
        while True:
            try:
                prompt = input("prompt> ")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not prompt.strip():
                continue
            run(prompt)
            print()
        return 0

    prompt = args.prompt
    if prompt is None:
        prompt = sys.stdin.read().rstrip("\n")
    if not prompt:
        raise SystemExit("empty prompt")

    run(prompt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
