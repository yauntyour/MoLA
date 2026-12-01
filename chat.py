#!/usr/bin/env python3
"""Interactive multi-turn chat for MetaModel V9 checkpoints."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

from model import MetaModel, ModelConfig

IM_START = 6
IM_END = 7
EOS = 2
SPECIAL_IDS = {
    "<|im_start|>": IM_START,
    "<|im_end|>": IM_END,
    "<|endoftext|>": EOS,
}
ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "archives/v9_sft_mix_v2_79k/v9_sft_mix_v2_best.pt"
DEFAULT_SYSTEM = "你是一个乐于助人的助手。"
EXIT_COMMANDS = {"exit", "quit", ":q", "/exit", "/quit"}
CLEAR_COMMANDS = {"/clear", "/reset", "/new"}
HELP_COMMANDS = {"/help", "?"}
HELP_TEXT = """命令:
  /help              显示帮助
  /exit  /quit       退出
  /clear /reset      清空对话上下文
  /system            查看当前 system prompt
  /system <文本>     修改 system prompt 并清空上下文
  /history           查看当前上下文

普通文本会作为 user 消息继续多轮对话。"""


def load_checkpoint(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"checkpoint not found: {path}")
    return torch.load(path, map_location="cpu", weights_only=False)


def load_model(path: Path, device: torch.device) -> MetaModel:
    ckpt = load_checkpoint(path)
    if "config" not in ckpt or "model" not in ckpt:
        raise SystemExit(f"{path}: not a MetaModel checkpoint")
    cfg = ModelConfig.from_dict(ckpt["config"])
    model = MetaModel(cfg)
    state = {
        k.removeprefix("_orig_mod.").removeprefix("module."): v
        for k, v in ckpt["model"].items()
    }
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


def load_tokenizer(path: Path) -> Tokenizer:
    tok = Tokenizer.from_file(str(path))
    for name, expected in SPECIAL_IDS.items():
        actual = tok.token_to_id(name)
        if actual != expected:
            raise SystemExit(f"{path}: {name} id {actual} != expected {expected}")
    return tok


def encode_segment(tok: Tokenizer, role: str, content: str) -> list[int]:
    return [IM_START] + tok.encode(f"{role}\n{content}", add_special_tokens=False).ids + [IM_END]


def build_prompt(tok: Tokenizer, messages: list[tuple[str, str]]) -> list[int]:
    ids: list[int] = []
    for role, content in messages:
        ids.extend(encode_segment(tok, role, content))
    ids.append(IM_START)
    return ids


def fit_context(
    tok: Tokenizer,
    messages: list[tuple[str, str]],
    max_len: int,
    reserve: int,
) -> tuple[list[tuple[str, str]], list[int]]:
    fitted = list(messages)
    while True:
        ids = build_prompt(tok, fitted)
        if len(ids) + reserve <= max_len:
            return fitted, ids
        start = 1 if fitted and fitted[0][0] == "system" else 0
        if start >= len(fitted) - 1:
            break
        del fitted[start]
        if start < len(fitted) and fitted[start][0] == "assistant":
            del fitted[start]
    raise SystemExit(
        "current message exceeds the model context window; shorten the prompt "
        "or clear the conversation"
    )


def apply_repetition_penalty(logits: torch.Tensor, token_ids: list[int], penalty: float) -> torch.Tensor:
    if penalty <= 1.0 or not token_ids:
        return logits
    ids = torch.tensor(sorted(set(token_ids)), dtype=torch.long, device=logits.device)
    selected = logits.index_select(0, ids)
    adjusted = torch.where(selected < 0, selected * penalty, selected / penalty)
    result = logits.clone()
    result.index_copy_(0, ids, adjusted)
    return result


@torch.inference_mode()
def generate(
    model: MetaModel,
    tok: Tokenizer,
    messages: list[tuple[str, str]],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
    device: torch.device,
) -> str:
    max_len = model.cfg.max_seq_len
    fitted, ids = fit_context(tok, messages, max_len, max_new_tokens)
    if fitted != messages:
        print("[context trimmed to fit model window]", file=sys.stderr)
    budget = min(max_new_tokens, max_len - len(ids))
    out: list[int] = []
    for _ in range(budget):
        x = torch.tensor([ids + out], dtype=torch.long, device=device)
        logits = model(x).logits[0, -1].float()
        logits = apply_repetition_penalty(logits, out, repetition_penalty)
        if temperature <= 0:
            nxt = int(logits.argmax())
        else:
            probs = torch.softmax(logits / temperature, dim=-1)
            if top_p < 1.0:
                sorted_probs, sorted_ids = torch.sort(probs, descending=True)
                cumulative = torch.cumsum(sorted_probs, dim=-1)
                keep = cumulative <= top_p
                keep[0] = True
                probs = torch.zeros_like(probs).scatter_(
                    0, sorted_ids[keep], sorted_probs[keep]
                )
                probs = probs / probs.sum()
            nxt = int(torch.multinomial(probs, 1))
        if nxt in (IM_END, EOS):
            break
        out.append(nxt)
    prefix = tok.encode("assistant\n", add_special_tokens=False).ids
    if out[: len(prefix)] == prefix:
        out = out[len(prefix) :]
    return tok.decode(out, skip_special_tokens=True).strip()


def format_history(messages: list[tuple[str, str]]) -> str:
    lines = []
    for role, content in messages:
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--tokenizer", type=Path, default=ROOT / "tokenizer/yi64k/tokenizer.json")
    p.add_argument("--system", default=DEFAULT_SYSTEM)
    p.add_argument("--no-system", action="store_true")
    p.add_argument("--prompt", default=None)
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--repetition_penalty", type=float, default=1.05)
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=0)
    args = p.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    model = load_model(args.model, device)
    tok = load_tokenizer(args.tokenizer)
    system = None if args.no_system else args.system
    history: list[tuple[str, str]] = [("system", system)] if system else []

    def answer(messages: list[tuple[str, str]]) -> str:
        return generate(
            model,
            tok,
            messages,
            args.max_new_tokens,
            args.temperature,
            args.top_p,
            args.repetition_penalty,
            device,
        )

    if args.prompt is not None:
        print(answer(history + [("user", args.prompt)]))
        return 0

    print(f"model={args.model} device={device}")
    print("type /help for commands, /exit to quit")
    while True:
        try:
            text = input("user> ").strip()
        except EOFError:
            print()
            break
        if not text:
            continue
        command = text.lower()
        if command in EXIT_COMMANDS:
            break
        if command in CLEAR_COMMANDS:
            history = [("system", system)] if system else []
            print("[context cleared]")
            continue
        if command in HELP_COMMANDS:
            print(HELP_TEXT)
            continue
        if command == "/system":
            print(f"system: {system!r}" if system else "system: <none>")
            continue
        if command.startswith("/system "):
            system = text[len("/system ") :].strip() or None
            history = [("system", system)] if system else []
            print(f"[system updated, context cleared] {system!r}")
            continue
        if command == "/history":
            print(format_history(history) if history else "<empty>")
            continue
        history.append(("user", text))
        reply = answer(history)
        print(f"assistant> {reply}")
        if reply:
            history.append(("assistant", reply))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
