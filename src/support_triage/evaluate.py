"""Evaluate a fine-tuned run: accuracy, out-of-scope recall, hand-written messages, latency.

    triage-eval --run runs/20261101-120000-mmbert-small
    triage-eval --run runs/... --locales en,pl --limit-per-locale 500

Writes `<run>/eval/<split>.json`, `<run>/eval/<split>_errors.json` (every misclassified
utterance) and `<run>/eval/realistic.json`, so error analysis never needs the GPU again.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from support_triage import data, metrics, oos
from support_triage.cli import parser, prepare_console
from support_triage.files import JsonDict, label_names, read_json, write_json
from support_triage.latency import LATENCY_TEXT, median_ms
from support_triage.modeling import encode_batches, pick_device

Predictions = npt.NDArray[np.int64]


@torch.no_grad()
def predict(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    texts: list[str],
    max_length: int,
    batch_size: int,
) -> Predictions:
    """Argmax predictions, batched; bf16 autocast on CUDA. Keeps input order."""
    device = next(model.parameters()).device
    out = []
    for enc in encode_batches(tokenizer, texts, max_length, batch_size, device):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(**enc).logits
        out.append(logits.argmax(-1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)


@torch.no_grad()
def latency_ms(model: torch.nn.Module, tokenizer: PreTrainedTokenizerBase, device: str) -> float:
    """Median single-utterance latency in ms (batch size 1, fp32) on `device`."""
    model = model.to(device).float().eval()
    enc = tokenizer(LATENCY_TEXT, return_tensors="pt").to(device)
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    return median_ms(lambda: model(**enc), sync=sync)


def error_rows(ds: Dataset, preds: Predictions, names: list[str]) -> list[JsonDict]:
    """Every misclassified utterance with its gold and predicted label names."""
    columns = zip(ds["id"], ds["locale"], ds["utt"], ds["intent"], preds, strict=True)
    return [
        {"id": i, "locale": loc, "utt": utt, "label": names[gold], "pred": names[int(pred)]}
        for i, loc, utt, gold, pred in columns
        if gold != pred
    ]


def out_of_scope_result(
    preds: Predictions, oos_ds: Dataset, oos_preds: Predictions, oos_id: int, n_classes: int
) -> JsonDict:
    """Share of non-requests caught, and share of real requests (`preds`) wrongly rejected."""
    by_oos = metrics.per_locale(oos_ds["locale"], [oos_id] * len(oos_ds), oos_preds, n_classes)
    return {
        "n": len(oos_ds),
        "recall": round(float((oos_preds == oos_id).mean()), 4),
        "mean_locale_recall": metrics.summarize(by_oos)["mean_locale_accuracy"],
        "false_reject_rate": round(float((preds == oos_id).mean()), 4),
        "by_locale_recall": {k: v["accuracy"] for k, v in by_oos.items()},
    }


def realistic_result(run_dir: Path, ds: Dataset, preds: Predictions, names: list[str]) -> JsonDict:
    """Same schema as the test result, on the hand-written messages; errors listed inline."""
    by_locale = metrics.per_locale(ds["locale"], ds["intent"], preds, len(names))
    return {
        "run": run_dir.name,
        "split": "realistic",
        "overall": metrics.summarize(by_locale),
        "by_locale": by_locale,
        "errors": error_rows(ds, preds, names),
    }


def evaluate_run(  # noqa: PLR0913 (keyword options, one per CLI flag)
    run_dir: Path,
    locales: str = "all",
    split: str = "test",
    *,
    limit_per_locale: int | None = None,
    batch_size: int = 256,
    cache_dir: Path = data.DEFAULT_CACHE,
    measure_latency: bool = True,
    oos_cache_dir: Path = oos.DEFAULT_CACHE,
    realistic_path: Path | None = data.REALISTIC,
) -> JsonDict:
    """Evaluate `run_dir`'s model and write the results under `<run_dir>/eval/`.

    The out-of-scope sentences and the hand-written messages are scored only for a model that
    has the out_of_scope class; `realistic_path=None` skips the hand-written messages.
    """
    model_dir = run_dir / "model"
    summary = read_json(run_dir / "summary.json")
    max_length, seed = int(summary["max_length"]), int(summary["seed"])

    tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(model_dir)
    device = pick_device()
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    names = label_names(model_dir)

    def predict_all(texts: list[str]) -> Predictions:
        return predict(model, tokenizer, texts, max_length, batch_size)

    ds = data.load_locales(locales, split, cache_dir, limit_per_locale, seed)
    t0 = time.time()
    preds = predict_all(ds["utt"])
    wall = time.time() - t0

    by_locale = metrics.per_locale(ds["locale"], ds["intent"], preds, len(names))
    result: JsonDict = {
        "run": run_dir.name,
        "model": summary["model"],
        "split": split,
        "limit_per_locale": limit_per_locale,
        "device": device,
        "overall": metrics.summarize(by_locale),
        "by_locale": by_locale,
        "throughput_utt_per_s": round(len(ds) / wall, 1) if wall else None,
    }
    has_oos = oos.OOS_LABEL in names
    if has_oos:
        oos_ds = oos.load_oos(locales, split, oos_cache_dir, limit_per_locale, seed)
        oos_id = names.index(oos.OOS_LABEL)
        result["out_of_scope"] = out_of_scope_result(
            preds, oos_ds, predict_all(oos_ds["utt"]), oos_id, len(names)
        )
    out_dir = run_dir / "eval"
    if realistic_path is not None and realistic_path.exists():
        if has_oos:
            real = data.load_realistic(realistic_path, names)
            real_result = realistic_result(run_dir, real, predict_all(real["utt"]), names)
            write_json(out_dir / "realistic.json", real_result)
        else:
            print(f"skipping {realistic_path}: this model has no {oos.OOS_LABEL} class")
    if measure_latency:
        result["latency_ms"] = {"cpu_bs1_fp32": latency_ms(model, tokenizer, "cpu")}
        if device == "cuda":
            result["latency_ms"]["cuda_bs1_fp32"] = latency_ms(model, tokenizer, "cuda")
        model.to(device)
    write_json(out_dir / f"{split}.json", result)
    write_json(out_dir / f"{split}_errors.json", error_rows(ds, preds, names))
    return result


def main(argv: list[str] | None = None) -> None:
    prepare_console()
    p = parser(__doc__)
    p.add_argument("--run", required=True, type=Path, help="run directory with model/ inside")
    p.add_argument("--locales", default="all")
    p.add_argument("--split", default="test", choices=data.SPLITS)
    p.add_argument("--limit-per-locale", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--cache-dir", type=Path, default=data.DEFAULT_CACHE)
    p.add_argument("--no-latency", action="store_true")
    p.add_argument("--oos-cache-dir", type=Path, default=oos.DEFAULT_CACHE)
    p.add_argument("--realistic", type=Path, default=data.REALISTIC)
    a = p.parse_args(argv)
    result = evaluate_run(
        a.run,
        a.locales,
        a.split,
        limit_per_locale=a.limit_per_locale,
        batch_size=a.batch_size,
        cache_dir=a.cache_dir,
        measure_latency=not a.no_latency,
        oos_cache_dir=a.oos_cache_dir,
        realistic_path=a.realistic,
    )
    print(metrics.format_table(result))
    real_path = a.run / "eval" / "realistic.json"
    if real_path.exists():
        real = read_json(real_path)["overall"]
        print(f"realistic messages: {real['accuracy']:.4f} on {real['n']}")
    if "out_of_scope" in result:
        o = result["out_of_scope"]
        print(
            f"out of scope: recall {o['recall']:.4f} (mean of locales"
            f" {o['mean_locale_recall']:.4f}), false reject rate {o['false_reject_rate']:.4f}"
        )


if __name__ == "__main__":
    main()
