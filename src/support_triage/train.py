"""Fine-tune an mmBERT / ModernBERT encoder to classify customer-support requests.

    triage-train --config configs/mmbert-small.yaml
    triage-train --config configs/smoke.yaml --set epochs=1 --set limit_per_locale=256

Writes `runs/<timestamp>-<name>/` with `config.yaml`, `log_history.json`, `summary.json` and the
final model in `model/`. The run directory is the single source of truth for a result.
"""

from __future__ import annotations

import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import Dataset, concatenate_datasets
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BatchEncoding,
    DataCollatorWithPadding,
    EvalPrediction,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainingArguments,
)
from transformers.modeling_outputs import SequenceClassifierOutput

from support_triage import data, metrics, oos
from support_triage.cli import parser, prepare_console
from support_triage.config import MAX_LENGTH, SEED, YamlConfig
from support_triage.files import new_run_dir, write_json
from support_triage.modeling import count_params, pick_device, set_seed
from support_triage.templates import NAMES, ORDER_FORMATS, TEMPLATES
from support_triage.text import normalise_text


@dataclass
class TrainConfig(YamlConfig):
    """Everything a training run needs. Lives in `configs/*.yaml`; nothing is hard-coded."""

    name: str = "mmbert-small"
    model: str = "jhu-clsp/mmBERT-small"
    train_locales: str = "all"
    eval_locales: str = "all"
    limit_per_locale: int | None = None
    max_length: int = MAX_LENGTH
    epochs: float = 3.0
    learning_rate: float = 5e-5
    batch_size: int = 64
    eval_batch_size: int = 256
    warmup_ratio: float = 0.06
    weight_decay: float = 0.01
    lr_scheduler: str = "linear"
    label_smoothing: float = 0.0
    dropout: float = 0.0  # ModernBERT ships with every dropout at 0; applied to all four
    layers: int | None = None  # keep only the first n encoder layers (smaller, faster model)
    select_best: bool = False  # keep the epoch with the best validation accuracy
    oos: bool = False  # add the out_of_scope class from data/oos (see oos.py)
    oos_cache_dir: str = "data/oos"
    oos_limit_per_locale: int | None = None  # seeded subsample of the out-of-scope rows
    oos_weight: float = 1.0  # loss weight of the out_of_scope class (<1: reject less eagerly)
    augment: float = 0.0  # share of training utterances given a typo or a swapped word
    wrap: float = 0.0  # share of training rows wrapped into a message (greeting, detail, sign-off)
    distract: float = 0.0  # share of request rows that get an unrelated sentence attached
    realistic_train: str | None = None  # hand-written training messages (jsonl), see data.py
    realistic_repeat: int = 1  # how many times those rows are repeated in the training set
    bf16: bool = True
    seed: int = SEED
    logging_steps: int = 50
    cache_dir: str = "data/triage"
    runs_dir: str = "runs"


def augment(utt: str, rng: random.Random, pool: list[str]) -> str:
    """Give `utt` one typo (two characters swapped or one dropped) or one word from `pool`.

    The pool is every word of the training text, so that a single strange token never decides
    the class. Utterances under six characters keep their letters.
    """
    words = utt.split()
    if pool and len(words) > 2 and rng.random() < 0.4:
        words[rng.randrange(len(words))] = rng.choice(pool)
        return " ".join(words)
    if len(utt) < 6:
        return utt
    i = rng.randrange(1, len(utt) - 1)
    if rng.random() < 0.5:
        return utt[:i] + utt[i + 1] + utt[i] + utt[i + 2 :]
    return utt[:i] + utt[i + 1 :]


def wrap_message(utt: str, locale: str, rng: random.Random) -> str:
    """Turn a short request into a message the way people write to a shop.

    A greeting, the request as a sentence, maybe an order number or a name, a sign-off. Also
    applied to out-of-scope rows, so that boilerplate never tells the classes apart.
    """
    t = TEMPLATES[locale]
    name = rng.choice(NAMES[locale])
    order = rng.choice(ORDER_FORMATS).format(n=rng.randrange(10000, 999999))
    body = utt[:1].upper() + utt[1:]
    if body and body[-1] not in ".?!":
        body += rng.choice([".", ".", "?", ""])
    parts = [body]
    for _ in range(rng.choice((0, 1, 1, 2, 2, 3))):
        detail = rng.choice(t["details"]).format(order=order, name=name)
        parts.insert(0 if rng.random() < 0.3 else len(parts), detail)
    if rng.random() < 0.8:
        parts.insert(0, rng.choice(t["greetings"]))
    if rng.random() < 0.7:
        parts.append(rng.choice(t["signoffs"]).format(name=name))
    return " ".join(parts)


def with_noise(ds: Dataset, cfg: TrainConfig, distractors: dict[str, list[str]]) -> Dataset:
    """Add typos, message wrapping and, to request rows, an unrelated sentence from `distractors`.

    The shares come from `cfg` (`augment`, `wrap`, `distract`). The sentence is of the same
    locale and goes before or after the request: a request stays a request however much else
    the message says.
    """
    rng = random.Random(cfg.seed)
    pool = sorted({w for u in ds["utt"] for w in u.lower().split()})
    pool = rng.sample(pool, min(len(pool), 20000))
    names = data.intent_names(ds)
    oos_id = names.index(oos.OOS_LABEL) if oos.OOS_LABEL in names else -1

    def noisy(batch: dict[str, list[Any]]) -> dict[str, list[str]]:
        out = []
        for original, locale, intent in zip(
            batch["utt"], batch["locale"], batch["intent"], strict=True
        ):
            utt = original
            if rng.random() < cfg.augment:
                utt = augment(utt, rng, pool)
            extra = distractors.get(locale)
            if extra and intent != oos_id and rng.random() < cfg.distract:
                other = rng.choice(extra)
                utt = f"{other} {utt}" if rng.random() < 0.4 else f"{utt} {other}"
            if rng.random() < cfg.wrap:
                utt = wrap_message(utt, locale, rng)
            out.append(utt)
        return {"utt": out}

    return ds.map(noisy, batched=True)


def training_data(cfg: TrainConfig) -> tuple[Dataset, Dataset]:
    """Train and validation rows: requests, out-of-scope sentences, hand-written messages, noise."""
    cache, limit, seed = Path(cfg.cache_dir), cfg.limit_per_locale, cfg.seed
    train_ds = data.load_locales(cfg.train_locales, "train", cache, limit, seed)
    val_ds = data.load_locales(cfg.eval_locales, "validation", cache, limit, seed)
    distractors: dict[str, list[str]] = {}
    if cfg.oos:
        oos_cache = Path(cfg.oos_cache_dir)
        oos_limit = cfg.oos_limit_per_locale or limit
        oos_train = oos.load_oos(cfg.train_locales, "train", oos_cache, oos_limit, seed)
        oos_val = oos.load_oos(cfg.eval_locales, "validation", oos_cache, limit, seed)
        train_ds, val_ds = oos.add_oos(train_ds, oos_train), oos.add_oos(val_ds, oos_val)
        if cfg.distract:
            for utt, locale in zip(oos_train["utt"], oos_train["locale"], strict=True):
                distractors.setdefault(locale, []).append(utt)
    if cfg.realistic_train:
        real = data.load_realistic(Path(cfg.realistic_train), data.intent_names(train_ds))
        real = real.cast(train_ds.select_columns(real.column_names).features)
        train_ds = concatenate_datasets([train_ds, *([real] * cfg.realistic_repeat)])
    if cfg.augment or cfg.wrap or cfg.distract:
        train_ds = with_noise(train_ds, cfg, distractors)
    return train_ds, val_ds


def tokenize_dataset(ds: Dataset, tokenizer: PreTrainedTokenizerBase, max_length: int) -> Dataset:
    """Normalise and tokenise `utt`, rename `intent` -> `labels`, drop the other columns."""

    def encode(batch: dict[str, list[Any]]) -> BatchEncoding:
        texts = [normalise_text(u) for u in batch["utt"]]
        encoded: BatchEncoding = tokenizer(texts, truncation=True, max_length=max_length)
        return encoded

    keep = {"input_ids", "attention_mask", "labels"}
    out = ds.map(encode, batched=True).rename_column("intent", "labels")
    return out.remove_columns([c for c in out.column_names if c not in keep])


def build_model(
    model_name: str, names: list[str], dropout: float = 0.0, layers: int | None = None
) -> PreTrainedModel:
    """Load the encoder with a classifier head; label names go into the config for export.

    `layers` keeps only the first n encoder layers: the lower layers of a fine-tuned encoder
    carry most of what a classification head needs, at a fraction of the latency.
    """
    model: PreTrainedModel = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(names),
        id2label=dict(enumerate(names)),
        label2id={n: i for i, n in enumerate(names)},
        reference_compile=False,
        ignore_mismatched_sizes=True,  # a checkpoint that already has a head of another size
        classifier_dropout=dropout,
        mlp_dropout=dropout,
        attention_dropout=dropout,
        embedding_dropout=dropout,
    )
    if layers is not None and layers < model.config.num_hidden_layers:
        encoder = model.model
        encoder.layers = encoder.layers[:layers]
        model.config.num_hidden_layers = layers
    return model


class WeightedTrainer(Trainer):
    """Cross-entropy with a per-class weight (used to soften the out_of_scope class)."""

    def __init__(
        self, *args: Any, class_weight: torch.Tensor, label_smoothing: float, **kwargs: Any
    ) -> None:
        super().__init__(*args, **kwargs)
        self.class_weight = class_weight
        self.label_smoothing = label_smoothing

    def compute_loss(
        self,
        model: torch.nn.Module,
        inputs: dict[str, torch.Tensor | Any],
        return_outputs: bool = False,
        num_items_in_batch: torch.Tensor | None = None,  # noqa: ARG002 (part of the signature)
    ) -> torch.Tensor | tuple[torch.Tensor, SequenceClassifierOutput]:
        labels = inputs.pop("labels")
        outputs: SequenceClassifierOutput = model(**inputs)
        logits = outputs.logits
        assert logits is not None  # a classifier always returns logits
        loss = torch.nn.functional.cross_entropy(
            logits.float(),
            labels,
            weight=self.class_weight.to(logits.device),
            label_smoothing=self.label_smoothing,
        )
        return (loss, outputs) if return_outputs else loss


def accuracy_metric(eval_pred: EvalPrediction) -> dict[str, float]:
    logits, labels = eval_pred
    return {"accuracy": metrics.accuracy(np.asarray(labels), np.asarray(logits).argmax(-1))}


def make_trainer(
    cfg: TrainConfig,
    run_dir: Path,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    tokenized: tuple[Dataset, Dataset],
) -> Trainer:
    """Hugging Face `Trainer`, or a `WeightedTrainer` when the out_of_scope class is reweighted.

    `tokenized` is the (train, validation) pair from `tokenize_dataset`.
    """
    train_tok, val_tok = tokenized
    device = pick_device()
    # WeightedTrainer computes the loss itself, label smoothing included; the plain Trainer
    # gets the smoothing as an argument.
    weighted = cfg.oos_weight != 1.0
    args = TrainingArguments(
        output_dir=str(run_dir / "trainer"),
        num_train_epochs=cfg.epochs,
        learning_rate=cfg.learning_rate,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.eval_batch_size,
        warmup_ratio=cfg.warmup_ratio,
        weight_decay=cfg.weight_decay,
        lr_scheduler_type=cfg.lr_scheduler,
        label_smoothing_factor=0.0 if weighted else cfg.label_smoothing,
        bf16=cfg.bf16 and device == "cuda",
        eval_strategy="epoch",
        save_strategy="epoch" if cfg.select_best else "no",
        save_total_limit=1,
        load_best_model_at_end=cfg.select_best,
        metric_for_best_model="accuracy",
        logging_steps=cfg.logging_steps,
        report_to="none",
        seed=cfg.seed,
        data_seed=cfg.seed,
        dataloader_num_workers=0,
        use_cpu=device == "cpu",
    )
    kwargs: dict[str, Any] = {
        "model": model,
        "args": args,
        "train_dataset": train_tok,
        "eval_dataset": val_tok,
        "data_collator": DataCollatorWithPadding(tokenizer),
        "compute_metrics": accuracy_metric,
    }
    if not weighted:
        trainer: Trainer = Trainer(**kwargs)
        return trainer
    names = train_tok.features["labels"].names
    weight = torch.ones(len(names))
    weight[names.index(oos.OOS_LABEL)] = cfg.oos_weight
    return WeightedTrainer(**kwargs, class_weight=weight, label_smoothing=cfg.label_smoothing)


def run(cfg: TrainConfig, run_dir: Path | None = None) -> Path:
    """Train one model and write its run directory, which is returned."""
    set_seed(cfg.seed)
    run_dir = run_dir or new_run_dir(cfg.runs_dir, cfg.name)
    cfg.save(run_dir / "config.yaml")

    train_ds, val_ds = training_data(cfg)
    names = data.intent_names(train_ds)
    print(f"train={len(train_ds)} validation={len(val_ds)} intents={len(names)} model={cfg.model}")

    tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(cfg.model)
    train_tok = tokenize_dataset(train_ds, tokenizer, cfg.max_length)
    val_tok = tokenize_dataset(val_ds, tokenizer, cfg.max_length)

    model = build_model(cfg.model, names, cfg.dropout, cfg.layers)
    params = count_params(model)
    print(f"params: {params['total'] / 1e6:.1f}M, embeddings {params['embeddings'] / 1e6:.1f}M")

    trainer = make_trainer(cfg, run_dir, model, tokenizer, (train_tok, val_tok))
    t0 = time.time()
    trainer.train()
    train_seconds = time.time() - t0
    final = trainer.evaluate()

    model_dir = run_dir / "model"
    trainer.save_model(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))
    shutil.rmtree(run_dir / "trainer", ignore_errors=True)

    write_json(run_dir / "log_history.json", trainer.state.log_history)
    summary = {
        **cfg.to_dict(),
        "n_train": len(train_ds),
        "n_validation": len(val_ds),
        "n_intents": len(names),
        "device": pick_device(),
        "params": params,
        "train_seconds": round(train_seconds, 1),
        "validation_accuracy": round(final["eval_accuracy"], 4),
        "validation_loss": round(final["eval_loss"], 4),
    }
    write_json(run_dir / "summary.json", summary)
    print(f"done: validation accuracy {summary['validation_accuracy']:.4f} -> {run_dir}")
    return run_dir


def main(argv: list[str] | None = None) -> None:
    prepare_console()
    p = parser(__doc__)
    p.add_argument("--config", required=True, help="YAML file, see configs/")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a key")
    a = p.parse_args(argv)
    run(TrainConfig.load(a.config, a.set))


if __name__ == "__main__":
    main()
