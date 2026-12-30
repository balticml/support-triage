"""Machine-translate the English splits into the other locales with MADLAD-400 (Apache-2.0).

    triage-translate                      # every locale, default sample sizes
    triage-translate --locales pl,de --test-per-intent 40

A seeded, intent-stratified sample of each English split is translated and written to
`data/triage/<locale>/<split>.parquet`. Existing files are kept, so an interrupted run resumes
at the next split. Translations are machine output: the per-locale test numbers measure the
model on translated text, which README and the model card say explicitly.
"""

from __future__ import annotations

import random
import time
from pathlib import Path

import torch
from datasets import Dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, PreTrainedTokenizerBase

from support_triage import data
from support_triage.cli import parser, prepare_console
from support_triage.config import SEED
from support_triage.modeling import pick_device

MODEL = "google/madlad400-3b-mt"
PER_INTENT = {"train": 300, "validation": 40, "test": 40}


def sample_per_intent(ds: Dataset, per_intent: int, seed: int) -> list[tuple[str, str]]:
    """Up to `per_intent` seeded (utterance, intent name) pairs of every intent."""
    rng = random.Random(seed)
    names = data.intent_names(ds)
    by_intent: dict[str, list[str]] = {n: [] for n in names}
    for utt, intent in zip(ds["utt"], ds["intent"], strict=True):
        by_intent[names[intent]].append(utt)
    rows: list[tuple[str, str]] = []
    for name in names:
        items = by_intent[name]
        rng.shuffle(items)
        rows += [(u, name) for u in items[:per_intent]]
    return rows


class Translator:
    """MADLAD-400 on the GPU when there is one; `translator(texts, lang)` keeps input order."""

    def __init__(self, model_name: str = MODEL, batch_size: int = 48, max_new_tokens: int = 96):
        self.device = pick_device()
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name, torch_dtype=dtype)
        self.model = self.model.to(self.device).eval()
        self.batch_size, self.max_new_tokens = batch_size, max_new_tokens

    @torch.no_grad()
    def __call__(self, texts: list[str], lang: str) -> list[str]:
        """Greedy decoding, batched by length; output order matches the input."""
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = [""] * len(texts)
        for start in range(0, len(order), self.batch_size):
            idx = order[start : start + self.batch_size]
            enc = self.tokenizer(
                [f"<2{lang}> {texts[i]}" for i in idx], return_tensors="pt", padding=True
            ).to(self.device)
            gen = self.model.generate(
                **enc, max_new_tokens=self.max_new_tokens, num_beams=1, do_sample=False
            )
            decoded: list[str] = self.tokenizer.batch_decode(gen, skip_special_tokens=True)
            for i, text in zip(idx, decoded, strict=True):
                out[i] = " ".join(text.split())
        return out


def translate_locale(
    translator: Translator,
    locale: str,
    cache_dir: Path,
    per_intent: dict[str, int],
    seed: int,
) -> None:
    """Translate the English splits into `locale`, skipping splits already on disk."""
    for split, n in per_intent.items():
        dst = data.cache_path(locale, split, cache_dir)
        if dst.exists():
            continue
        rows = sample_per_intent(data.load_split("en", split, cache_dir), n, seed)
        t0 = time.time()
        translated = translator([u for u, _ in rows], locale)
        pairs = [(t, intent) for t, (_, intent) in zip(translated, rows, strict=True) if t]
        dst.parent.mkdir(parents=True, exist_ok=True)
        data.make_dataset(locale, split, pairs).to_parquet(str(dst))
        print(f"{locale}/{split}: {len(pairs)} rows in {time.time() - t0:.0f}s")


def main(argv: list[str] | None = None) -> None:
    prepare_console()
    p = parser(__doc__)
    p.add_argument("--locales", default=",".join(loc for loc in data.LOCALES if loc != "en"))
    p.add_argument("--cache-dir", type=Path, default=data.DEFAULT_CACHE)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--seed", type=int, default=SEED)
    for split, n in PER_INTENT.items():
        p.add_argument(f"--{split}-per-intent", type=int, default=n)
    a = p.parse_args(argv)
    per_intent = {s: getattr(a, f"{s}_per_intent") for s in PER_INTENT}
    translator = Translator(a.model, a.batch_size)
    for locale in data.resolve_locales(a.locales):
        if locale == "en":
            continue
        translate_locale(translator, locale, a.cache_dir, per_intent, a.seed)


if __name__ == "__main__":
    main()
