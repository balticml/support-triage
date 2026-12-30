"""Export a run to ONNX for transformers.js: fp32, weight-only int8, optional vocabulary pruning.

    triage-export --run runs/<dir> --out artifacts/<name> --prune-vocab

Pruning keeps the embedding rows seen in train+validation (plus special tokens) and remaps ids
inside the graph, so the tokenizer is unchanged. Output layout follows transformers.js:
`<out>/config.json`, tokenizer files, `<out>/onnx/model.onnx`, `<out>/onnx/model_quantized.onnx`,
plus `<out>/export.json` with sizes, parity against PyTorch and ONNX Runtime latency. CPU only.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import numpy.typing as npt
import onnx
import onnxruntime as ort
import torch
from datasets import Dataset
from torch import nn
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BatchEncoding,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from support_triage import data, oos
from support_triage.cli import parser, prepare_console
from support_triage.files import JsonDict, read_json, write_json
from support_triage.latency import LATENCY_TEXT, median_ms
from support_triage.modeling import count_params
from support_triage.quantize import quantize_weight_only_int8
from support_triage.text import normalise_text

OPSET = 17
TOKENIZER_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)
TOKENIZE_CHUNK = 4096  # texts per tokenizer call while collecting the used ids

Logits = npt.NDArray[np.float32]


class ExportWrapper(nn.Module):
    """(input_ids, attention_mask) -> logits. Optionally remaps ids through a pruned vocabulary."""

    vocab_map: torch.Tensor | None

    def __init__(self, model: PreTrainedModel, vocab_map: torch.Tensor | None = None):
        super().__init__()
        self.model = model
        self.register_buffer("vocab_map", vocab_map)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.vocab_map is not None:
            input_ids = self.vocab_map[input_ids]
        logits: torch.Tensor = self.model(input_ids=input_ids, attention_mask=attention_mask).logits
        return logits


def used_token_ids(
    tokenizer: PreTrainedTokenizerBase,
    locales: str,
    cache_dir: Path,
    oos_cache_dir: Path | None = None,
) -> set[int]:
    """Every token id the tokenizer produces on the train and validation requests.

    With `oos_cache_dir`, the out-of-scope sentences of those splits count as well. The
    hand-written messages and the wrapping templates are not read.
    """
    ids: set[int] = set()
    for split in ("train", "validation"):
        utts = list(data.load_locales(locales, split, cache_dir)["utt"])
        if oos_cache_dir is not None:
            utts += list(oos.load_oos(locales, split, oos_cache_dir)["utt"])
        for start in range(0, len(utts), TOKENIZE_CHUNK):
            batch = [normalise_text(u) for u in utts[start : start + TOKENIZE_CHUNK]]
            for row in tokenizer(batch)["input_ids"]:
                ids.update(row)
    return ids


def build_vocab_map(
    keep: set[int], vocab_size: int, unk_id: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (old->new map of length vocab_size, kept old ids in new order). Unknown -> UNK."""
    kept = sorted(keep | {unk_id})
    new_of_old = {old: new for new, old in enumerate(kept)}
    vocab_map = torch.full((vocab_size,), new_of_old[unk_id], dtype=torch.long)
    for old, new in new_of_old.items():
        vocab_map[old] = new
    return vocab_map, torch.tensor(kept, dtype=torch.long)


def prune_embeddings(model: PreTrainedModel, kept_old_ids: torch.Tensor) -> None:
    """Replace the input embeddings with the rows of `kept_old_ids`, in that order."""
    old = model.get_input_embeddings()
    if not isinstance(old, nn.Embedding):
        raise TypeError(f"expected nn.Embedding input embeddings, got {type(old).__name__}")
    new = nn.Embedding(len(kept_old_ids), old.embedding_dim)
    new.weight.data = old.weight.data[kept_old_ids].clone()
    model.set_input_embeddings(new)
    model.config.vocab_size = len(kept_old_ids)


def prune_vocabulary(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    locales: str,
    cache_dir: Path,
    oos_cache_dir: Path,
) -> torch.Tensor:
    """Keep the embedding rows of the tokens seen in training text plus the special tokens.

    Returns the old -> new id map the graph applies.
    """
    has_oos = oos.OOS_LABEL in (model.config.label2id or {})
    keep = used_token_ids(
        tokenizer, locales, cache_dir, oos_cache_dir=oos_cache_dir if has_oos else None
    )
    special = {tokenizer.unk_token_id, tokenizer.pad_token_id, *tokenizer.all_special_ids}
    keep |= {i for i in special if i is not None}
    vocab_map, kept = build_vocab_map(keep, model.config.vocab_size, tokenizer.unk_token_id)
    prune_embeddings(model, kept)
    return vocab_map


def load_for_export(model_dir: Path) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """The model in fp32 with eager attention, which `torch.onnx.export` can trace."""
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, attn_implementation="eager", reference_compile=False, torch_dtype=torch.float32
    ).eval()
    return model, AutoTokenizer.from_pretrained(model_dir)


def export_fp32(wrapper: ExportWrapper, tokenizer: PreTrainedTokenizerBase, path: Path) -> None:
    sample = tokenizer(
        ["where is my order", "Chcę zwrócić czajnik"], padding=True, return_tensors="pt"
    )
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (sample["input_ids"], sample["attention_mask"]),
            str(path),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "sequence"},
                "attention_mask": {0: "batch", 1: "sequence"},
                "logits": {0: "batch"},
            },
            opset_version=OPSET,
            dynamo=False,
            do_constant_folding=True,
        )
    onnx.checker.check_model(str(path))


def export(  # noqa: PLR0913 (keyword options, one per CLI flag)
    run_dir: Path,
    out_dir: Path,
    *,
    prune_vocab: bool = False,
    cache_dir: Path = data.DEFAULT_CACHE,
    prune_locales: str = "all",
    parity_locales: str = "en,pl,de,fr",
    parity_per_locale: int = 100,
    oos_cache_dir: Path = oos.DEFAULT_CACHE,
) -> JsonDict:
    """Write the export of `run_dir` to `out_dir` and return what `export.json` records."""
    model_dir = run_dir / "model"
    model, tokenizer = load_for_export(model_dir)
    max_length = int(read_json(run_dir / "summary.json")["max_length"])
    stats: JsonDict = {"pruned": prune_vocab, "vocab_size_original": int(model.config.vocab_size)}

    vocab_map = None
    if prune_vocab:
        vocab_map = prune_vocabulary(model, tokenizer, prune_locales, cache_dir, oos_cache_dir)
        stats["vocab_size_pruned"] = int(model.config.vocab_size)
    stats["params"] = count_params(model)["total"]
    wrapper = ExportWrapper(model, vocab_map).eval()

    onnx_dir = out_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    for name in TOKENIZER_FILES:
        if (model_dir / name).exists():
            shutil.copy(model_dir / name, out_dir / name)
    if prune_vocab:
        # The tokenizer still emits ids up to the original size; the graph remaps them.
        cfg = read_json(out_dir / "config.json")
        cfg["vocab_size"] = stats["vocab_size_original"]
        cfg["pruned_vocab_size"] = stats["vocab_size_pruned"]
        write_json(out_dir / "config.json", cfg)

    files = {
        "model.onnx": onnx_dir / "model.onnx",
        "model_quantized.onnx": onnx_dir / "model_quantized.onnx",
    }
    export_fp32(wrapper, tokenizer, files["model.onnx"])
    stats["quantized"] = quantize_weight_only_int8(
        files["model.onnx"], files["model_quantized.onnx"]
    )
    stats["size_mb"] = {k: round(v.stat().st_size / 1e6, 1) for k, v in files.items()}
    parity_set = data.load_locales(parity_locales, "test", cache_dir, parity_per_locale, seed=0)
    stats["parity"] = parity_check(wrapper, tokenizer, files, parity_set, max_length)
    stats["latency_ms_cpu_bs1"] = {k: ort_latency_ms(v, tokenizer) for k, v in files.items()}
    write_json(out_dir / "export.json", stats)
    return stats


def ort_session(path: Path, threads: int = 4) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def ort_logits(session: ort.InferenceSession, enc: BatchEncoding) -> Logits:
    feed = {
        "input_ids": enc["input_ids"].numpy().astype(np.int64),
        "attention_mask": enc["attention_mask"].numpy().astype(np.int64),
    }
    logits: Logits = session.run(["logits"], feed)[0]
    return logits


@torch.no_grad()
def parity_check(
    wrapper: ExportWrapper,
    tokenizer: PreTrainedTokenizerBase,
    files: dict[str, Path],
    ds: Dataset,
    max_length: int,
) -> JsonDict:
    """Torch fp32 vs each ONNX file on `ds`: argmax agreement, max |Δlogit|, accuracy."""
    enc = tokenizer(
        [normalise_text(u) for u in ds["utt"]],
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    ref = wrapper(enc["input_ids"], enc["attention_mask"]).numpy()
    labels = np.asarray(ds["intent"])
    out: JsonDict = {
        "n": len(ds),
        "torch_accuracy": round(float((ref.argmax(-1) == labels).mean()), 4),
    }
    for name, path in files.items():
        got = ort_logits(ort_session(path), enc)
        out[name] = {
            "argmax_agreement": round(float((got.argmax(-1) == ref.argmax(-1)).mean()), 4),
            "max_abs_logit_diff": round(float(np.abs(got - ref).max()), 4),
            "accuracy": round(float((got.argmax(-1) == labels).mean()), 4),
        }
    return out


def ort_latency_ms(path: Path, tokenizer: PreTrainedTokenizerBase) -> float:
    session = ort_session(path)
    enc = tokenizer(LATENCY_TEXT, return_tensors="pt")
    return median_ms(lambda: ort_logits(session, enc))


def main(argv: list[str] | None = None) -> None:
    prepare_console()
    p = parser(__doc__)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--prune-vocab", action="store_true")
    p.add_argument("--cache-dir", type=Path, default=data.DEFAULT_CACHE)
    p.add_argument("--oos-cache-dir", type=Path, default=oos.DEFAULT_CACHE)
    a = p.parse_args(argv)
    stats = export(
        a.run,
        a.out,
        prune_vocab=a.prune_vocab,
        cache_dir=a.cache_dir,
        oos_cache_dir=a.oos_cache_dir,
    )
    print(
        f"params {stats['params'] / 1e6:.1f}M, sizes {stats['size_mb']}, "
        f"parity {stats['parity']}, latency {stats['latency_ms_cpu_bs1']}"
    )


if __name__ == "__main__":
    main()
