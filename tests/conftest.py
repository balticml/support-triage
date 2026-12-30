"""Shared fixtures: a tiny synthetic request cache (same schema as data.py) and a tiny model.

No network, no GPU: every test must run in CI on a CPU runner in seconds.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest
from datasets import ClassLabel, Dataset, Features, Value

from support_triage.train import TrainConfig

INTENTS = ["track_order", "cancel_order", "get_refund", "recover_password"]
DEPARTMENTS = ["ORDER", "ORDER", "REFUND", "ACCOUNT"]

UTTS = {
    "en": [
        ("where is my order 48213", 0),
        ("please cancel order 77102", 1),
        ("i want my money back", 2),
        ("i cannot log in to my account", 3),
    ],
    "pl": [
        ("gdzie jest moje zamówienie 48213", 0),
        ("proszę anulować zamówienie 77102", 1),
        ("chcę zwrot pieniędzy", 2),
        ("nie mogę się zalogować na konto", 3),
    ],
}

OOS_UTTS = {
    "en": ["The river froze in January.", "I think he was tired.", "Prices rose by 3%."],
    "pl": ["Rzeka zamarzła w styczniu.", "Chyba był zmęczony.", "Ceny wzrosły o 3%."],
}


def make_dataset(locale: str, split: str) -> Dataset:
    rows = UTTS[locale]
    feats = Features(
        {
            "id": Value("string"),
            "locale": Value("string"),
            "utt": Value("string"),
            "intent": ClassLabel(names=INTENTS),
            "category": Value("string"),
        }
    )
    return Dataset.from_dict(
        {
            "id": [f"{locale}-{split}-{i}" for i in range(len(rows))],
            "locale": [locale] * len(rows),
            "utt": [u for u, _ in rows],
            "intent": [i for _, i in rows],
            "category": [DEPARTMENTS[i] for _, i in rows],
        },
        features=feats,
    )


def build_cache(root: Path) -> Path:
    for loc in UTTS:
        for split in ("train", "validation", "test"):
            dst = root / loc / f"{split}.parquet"
            dst.parent.mkdir(parents=True, exist_ok=True)
            make_dataset(loc, split).to_parquet(str(dst))
    return root


def build_oos_cache(root: Path) -> Path:
    for loc, utts in OOS_UTTS.items():
        for split in ("train", "validation", "test"):
            dst = root / loc / f"{split}.parquet"
            dst.parent.mkdir(parents=True, exist_ok=True)
            Dataset.from_dict(
                {
                    "id": [f"oos-{loc}-{split}-{i}" for i in range(len(utts))],
                    "locale": [loc] * len(utts),
                    "utt": utts,
                    "source": ["flores"] * len(utts),
                }
            ).to_parquet(str(dst))
    return root


def tiny_config(model_dir: Path, cache_dir: Path, runs_dir: Path, **overrides: Any) -> TrainConfig:
    """A config that trains the tiny model for one epoch on the tiny cache, on a CPU."""
    base = TrainConfig(
        name="tiny",
        model=str(model_dir),
        train_locales="en",
        eval_locales="en",
        max_length=16,
        epochs=1,
        batch_size=4,
        eval_batch_size=4,
        bf16=False,
        cache_dir=str(cache_dir),
        runs_dir=str(runs_dir),
    )
    return dataclasses.replace(base, **overrides)


@pytest.fixture
def cache_dir(tmp_path: Path) -> Path:
    return build_cache(tmp_path / "triage")


@pytest.fixture(scope="session")
def session_cache_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_cache(tmp_path_factory.mktemp("triage"))


@pytest.fixture
def oos_cache_dir(tmp_path: Path) -> Path:
    return build_oos_cache(tmp_path / "oos")


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A randomly initialised 2-layer ModernBERT classifier with a tiny vocab, saved to disk."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        ModernBertConfig,
        ModernBertForSequenceClassification,
        PreTrainedTokenizerFast,
    )

    out = tmp_path_factory.mktemp("tiny-model")
    vocab = ["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"] + [
        w for rows in UTTS.values() for u, _ in rows for w in u.split()
    ]
    vocab = [*dict.fromkeys(vocab), "unused_a", "unused_b"]  # rows that pruning can drop
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(vocab)}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        pad_token="[PAD]",
        mask_token="[MASK]",
        model_max_length=32,
    )
    cfg = ModernBertConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=32,
        global_attn_every_n_layers=1,
        local_attention=8,
        pad_token_id=fast.pad_token_id,
        bos_token_id=fast.cls_token_id,
        eos_token_id=fast.sep_token_id,
        cls_token_id=fast.cls_token_id,
        sep_token_id=fast.sep_token_id,
        num_labels=len(INTENTS),
        id2label=dict(enumerate(INTENTS)),
        label2id={n: i for i, n in enumerate(INTENTS)},
        reference_compile=False,
    )
    model = ModernBertForSequenceClassification(cfg)
    model.save_pretrained(out)
    fast.save_pretrained(out)
    return out


@pytest.fixture
def realistic_path(tmp_path: Path) -> Path:
    """Three hand-written messages with the tiny label set plus out_of_scope."""
    rows = [
        {
            "id": "r-1",
            "locale": "en",
            "utt": "Hi, order 48213 is late. Tom",
            "intent": "track_order",
        },
        {"id": "r-2", "locale": "pl", "utt": "Proszę o zwrot pieniędzy.", "intent": "get_refund"},
        {"id": "r-3", "locale": "en", "utt": "The river froze.", "intent": "out_of_scope"},
    ]
    path = tmp_path / "messages.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path
