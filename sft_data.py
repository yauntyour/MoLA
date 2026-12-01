"""Tokenization and label construction for MetaModel SFT."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

IM_START = 6
IM_END = 7
EOS = 2
IGNORE_INDEX = -100
SPECIAL_IDS = {
    "<|im_start|>": IM_START,
    "<|im_end|>": IM_END,
    "<|endoftext|>": EOS,
}


@dataclass
class SFTStats:
    chats: int
    tokens: int
    assistant_tokens: int
    max_chat_tokens: int


def load_tokenizer(path: Path):
    from tokenizers import Tokenizer

    if not path.exists():
        raise SystemExit(f"tokenizer not found: {path}")
    tok = Tokenizer.from_file(str(path))
    for name, expected in SPECIAL_IDS.items():
        actual = tok.token_to_id(name)
        if actual != expected:
            raise SystemExit(f"{path}: {name} id {actual} != expected {expected}")
    vocab = max(tok.get_vocab().values()) + 1
    return tok, vocab


def encode_chat(tok, record: dict) -> tuple[list[int], list[int]]:
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("chat has no messages")
    tokens: list[int] = []
    labels: list[int] = []
    last_role = None
    for i, message in enumerate(messages):
        role = message.get("role")
        content = message.get("content")
        if role not in ("system", "user", "assistant"):
            raise ValueError(f"unsupported role: {role!r}")
        if role == "system" and i != 0:
            raise ValueError("system message must be first")
        if not isinstance(content, str):
            raise ValueError(f"{role} content is not a string")
        segment = (
            [IM_START]
            + tok.encode(f"{role}\n{content}", add_special_tokens=False).ids
            + [IM_END]
        )
        tokens.extend(segment)
        labels.extend(segment if role == "assistant" else [IGNORE_INDEX] * len(segment))
        last_role = role
    tokens.append(EOS)
    labels.append(EOS if last_role == "assistant" else IGNORE_INDEX)
    if not any(label != IGNORE_INDEX for label in labels):
        raise ValueError("chat has no assistant tokens")
    return tokens, labels


def load_examples(
    path: Path, tok, shuffle_seed: Optional[int]
) -> tuple[list, SFTStats]:
    if not path.exists():
        raise SystemExit(f"SFT data not found: {path}")
    examples = []
    total_tokens = assistant_tokens = max_tokens = 0
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                tokens, labels = encode_chat(tok, record)
            except (json.JSONDecodeError, ValueError) as exc:
                raise SystemExit(f"{path}:{line_no}: {exc}") from exc
            examples.append(
                (
                    np.asarray(tokens, dtype=np.int32),
                    np.asarray(labels, dtype=np.int32),
                )
            )
            total_tokens += len(tokens)
            assistant_tokens += sum(label != IGNORE_INDEX for label in labels)
            max_tokens = max(max_tokens, len(tokens))
    if not examples:
        raise SystemExit(f"{path}: no chats")
    if shuffle_seed is not None:
        order = np.random.default_rng(shuffle_seed).permutation(len(examples))
        examples = [examples[int(i)] for i in order]
    return examples, SFTStats(
        chats=len(examples),
        tokens=total_tokens,
        assistant_tokens=assistant_tokens,
        max_chat_tokens=max_tokens,
    )


def pack_examples(examples: list) -> tuple[np.ndarray, np.ndarray]:
    ids = np.concatenate([ids for ids, _ in examples]).astype(np.int32, copy=False)
    labels = np.concatenate([labels for _, labels in examples]).astype(
        np.int32, copy=False
    )
    return ids, labels


def load_cache(path: Path) -> tuple[np.ndarray, np.ndarray, SFTStats, int]:
    if not path.exists():
        raise SystemExit(f"SFT cache not found: {path}")
    with np.load(path, allow_pickle=False) as data:
        ids = data["ids"]
        labels = data["labels"]
        stats = SFTStats(
            chats=int(data["chats"]),
            tokens=int(ids.size),
            assistant_tokens=int(np.count_nonzero(labels != IGNORE_INDEX)),
            max_chat_tokens=int(data["max_chat_tokens"]),
        )
        vocab = int(data["vocab_size"])
    return ids, labels, stats, vocab
