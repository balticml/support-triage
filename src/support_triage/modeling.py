"""PyTorch helpers shared by training, evaluation, export and the map: seeds, device, batches."""

from __future__ import annotations

import random
from collections.abc import Iterator

import numpy as np
import torch
from transformers import BatchEncoding, PreTrainedModel, PreTrainedTokenizerBase

from support_triage.text import normalise_text


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def count_params(model: PreTrainedModel) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    embeddings = sum(p.numel() for p in model.get_input_embeddings().parameters())
    return {"total": total, "embeddings": embeddings, "non_embedding": total - embeddings}


def encode_batches(
    tokenizer: PreTrainedTokenizerBase,
    texts: list[str],
    max_length: int,
    batch_size: int,
    device: torch.device,
) -> Iterator[BatchEncoding]:
    """Normalised, truncated, padded batches on `device`, in input order."""
    for i in range(0, len(texts), batch_size):
        yield tokenizer(
            [normalise_text(t) for t in texts[i : i + batch_size]],
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        ).to(device)
