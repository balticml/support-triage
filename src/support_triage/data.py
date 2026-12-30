"""Customer-support requests: Bitext (English, 27 intents) plus machine translations per language.

    triage-data            # download the Bitext CSV, fill placeholders, split, write data/triage/en

Every language lives in `data/triage/<locale>/{train,validation,test}.parquet` with the columns
id, locale, utt, intent (ClassLabel), category. English comes straight from Bitext; the other
locales are written by `translate.py`. The English splits are stratified by intent on text
de-duplicated without regard to case, so no English utterance is in two splits. A translated
split is the translation of a sample of the same English split; two English utterances can
translate to one sentence, so a translated test row can equal a training row.
"""

from __future__ import annotations

import csv
import random
import re
from pathlib import Path

from datasets import ClassLabel, Dataset, Features, Value, concatenate_datasets
from huggingface_hub import hf_hub_download

from support_triage.cli import parser, prepare_console
from support_triage.config import SEED
from support_triage.files import read_jsonl
from support_triage.templates import NAMES, ORDER_FORMATS

REPO_ID = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
CSV_NAME = "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
SPLITS = ("train", "validation", "test")
LOCALES: tuple[str, ...] = ("en", "pl", "de", "fr", "es", "it", "nl", "pt", "cs", "sv")
DEFAULT_CACHE = Path("data/triage")
REALISTIC = Path("data/realistic/messages.jsonl")  # hand-written, never trained on
REALISTIC_TRAIN = Path("data/realistic/train.jsonl")  # hand-written, disjoint from REALISTIC

# intent -> department, in the order Bitext uses; the ClassLabel follows this order.
# The dataset column keeps Bitext's name for it, `category`.
DEPARTMENTS: dict[str, str] = {
    "create_account": "ACCOUNT", "delete_account": "ACCOUNT", "edit_account": "ACCOUNT",
    "recover_password": "ACCOUNT", "registration_problems": "ACCOUNT", "switch_account": "ACCOUNT",
    "check_cancellation_fee": "CANCEL",
    "contact_customer_service": "CONTACT", "contact_human_agent": "CONTACT",
    "delivery_options": "DELIVERY", "delivery_period": "DELIVERY",
    "complaint": "FEEDBACK", "review": "FEEDBACK",
    "check_invoice": "INVOICE", "get_invoice": "INVOICE",
    "cancel_order": "ORDER", "change_order": "ORDER", "place_order": "ORDER",
    "track_order": "ORDER",
    "check_payment_methods": "PAYMENT", "payment_issue": "PAYMENT",
    "check_refund_policy": "REFUND", "get_refund": "REFUND", "track_refund": "REFUND",
    "change_shipping_address": "SHIPPING", "set_up_shipping_address": "SHIPPING",
    "newsletter_subscription": "SUBSCRIPTION",
}  # fmt: skip
INTENTS: tuple[str, ...] = tuple(DEPARTMENTS)

_PLACEHOLDER = re.compile(r"\{\{([^}]+)\}\}")
_ACCOUNT_TYPES = ["premium", "standard", "free", "gold", "pro", "business"]
_FILLERS: dict[str, list[str]] = {
    "Account Type": _ACCOUNT_TYPES,
    "Account Category": _ACCOUNT_TYPES,
    "Refund Amount": ["45", "120", "89.99", "250", "19", "1,200"],
    "Currency Symbol": ["€", "$", "£", "zł", "Kč", "kr"],
    "Delivery City": ["Berlin", "Gdańsk", "Lyon", "Madrid", "Milan", "Utrecht", "Porto", "Brno"],
    "Delivery Country": ["Germany", "Poland", "France", "Spain", "Italy", "Netherlands", "Sweden"],
    "Invoice Number": ["#37777", "#12588", "INV-2026-0419", "#90412"],
}


def fill_placeholders(text: str, rng: random.Random) -> str:
    """`{{Order Number}}` and friends become plausible values; the model never sees braces."""

    def fill(m: re.Match[str]) -> str:
        key: str = m.group(1).strip()
        if key == "Order Number":
            return rng.choice(ORDER_FORMATS).format(n=rng.randrange(10000, 999999))
        if key == "Person Name":
            return rng.choice(NAMES["en"])
        return rng.choice(_FILLERS.get(key, [key.lower()]))

    return _PLACEHOLDER.sub(fill, text)


def request_features() -> Features:
    """The schema of every request split."""
    return Features(
        {
            "id": Value("string"),
            "locale": Value("string"),
            "utt": Value("string"),
            "intent": ClassLabel(names=list(INTENTS)),
            "category": Value("string"),
        }
    )


def make_dataset(locale: str, split: str, rows: list[tuple[str, str]]) -> Dataset:
    """rows: (utt, intent name) -> Dataset with our fixed schema and deterministic ids."""
    return Dataset.from_dict(
        {
            "id": [f"{locale}-{split}-{i}" for i in range(len(rows))],
            "locale": [locale] * len(rows),
            "utt": [u for u, _ in rows],
            "intent": [INTENTS.index(it) for _, it in rows],
            "category": [DEPARTMENTS[it] for _, it in rows],
        },
        features=request_features(),
    )


def stratified_split(
    rows: list[tuple[str, str]], seed: int, validation: float = 0.1, test: float = 0.1
) -> dict[str, list[tuple[str, str]]]:
    """Per intent, shuffled: the first `validation` share, then `test`, the rest is train."""
    rng = random.Random(seed)
    out: dict[str, list[tuple[str, str]]] = {s: [] for s in SPLITS}
    for intent in INTENTS:
        items = [r for r in rows if r[1] == intent]
        rng.shuffle(items)
        n_val, n_test = int(len(items) * validation), int(len(items) * test)
        out["validation"] += items[:n_val]
        out["test"] += items[n_val : n_val + n_test]
        out["train"] += items[n_val + n_test :]
    return out


def read_bitext(csv_path: Path, seed: int) -> list[tuple[str, str]]:
    """Unique (utterance, intent) pairs with placeholders filled, in file order."""
    rng = random.Random(seed)
    seen: set[str] = set()
    rows: list[tuple[str, str]] = []
    with csv_path.open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            utt = " ".join(fill_placeholders(r["instruction"], rng).split())
            key = utt.lower()
            if key in seen or r["intent"] not in DEPARTMENTS:
                continue
            seen.add(key)
            rows.append((utt, r["intent"]))
    return rows


def cache_path(locale: str, split: str, cache_dir: Path = DEFAULT_CACHE) -> Path:
    return Path(cache_dir) / locale / f"{split}.parquet"


def build_english(cache_dir: Path = DEFAULT_CACHE, seed: int = SEED) -> dict[str, int]:
    """Download the Bitext CSV, split it and write the English parquet files; rows per split."""
    src = Path(hf_hub_download(REPO_ID, CSV_NAME, repo_type="dataset"))
    splits = stratified_split(read_bitext(src, seed), seed)
    for split, rows in splits.items():
        dst = cache_path("en", split, cache_dir)
        dst.parent.mkdir(parents=True, exist_ok=True)
        make_dataset("en", split, rows).to_parquet(str(dst))
    return {s: len(r) for s, r in splits.items()}


def resolve_locales(spec: str | list[str]) -> list[str]:
    """Locales from "all", a comma-separated string or a list, validated against LOCALES."""
    if isinstance(spec, str):
        items = list(LOCALES) if spec.strip() == "all" else spec.split(",")
    else:
        items = list(spec)
    locales = [x.strip() for x in items if x.strip()]
    unknown = sorted(set(locales) - set(LOCALES))
    if unknown:
        raise ValueError(f"unknown locale(s): {unknown}")
    if not locales:
        raise ValueError("no locales given")
    return locales


def load_split(locale: str, split: str, cache_dir: Path = DEFAULT_CACHE) -> Dataset:
    path = cache_path(locale, split, cache_dir)
    if not path.exists():
        hint = "triage-data" if locale == "en" else f"triage-translate --locales {locale}"
        raise FileNotFoundError(f"{path} is missing; run `{hint}` first")
    return Dataset.from_parquet(str(path))


def subsample(ds: Dataset, limit: int | None, seed: int) -> Dataset:
    """A seeded subsample of `limit` rows; the whole set when it is no larger."""
    if limit is not None and limit < len(ds):
        return ds.shuffle(seed=seed).select(range(limit))
    return ds


def concat(parts: list[Dataset]) -> Dataset:
    return parts[0] if len(parts) == 1 else concatenate_datasets(parts)


def load_locales(
    locales: str | list[str],
    split: str,
    cache_dir: Path = DEFAULT_CACHE,
    limit_per_locale: int | None = None,
    seed: int = SEED,
) -> Dataset:
    """Concatenate several locales for one split. `limit_per_locale` takes a seeded subsample."""
    return concat(
        [
            subsample(load_split(loc, split, cache_dir), limit_per_locale, seed)
            for loc in resolve_locales(locales)
        ]
    )


def intent_names(ds: Dataset) -> list[str]:
    return list(ds.features["intent"].names)


def load_realistic(path: Path, names: list[str]) -> Dataset:
    """Load hand-written messages, one `{"id", "locale", "utt", "intent"}` object per line.

    `names` is the label set to encode `intent` with; it may include `out_of_scope`.
    """
    rows = read_jsonl(path)
    feats = Features(
        {
            "id": Value("string"),
            "locale": Value("string"),
            "utt": Value("string"),
            "intent": ClassLabel(names=names),
        }
    )
    return Dataset.from_dict(
        {
            "id": [r["id"] for r in rows],
            "locale": [r["locale"] for r in rows],
            "utt": [r["utt"] for r in rows],
            "intent": [names.index(r["intent"]) for r in rows],
        },
        features=feats,
    )


def main(argv: list[str] | None = None) -> None:
    prepare_console()
    p = parser(__doc__)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--seed", type=int, default=SEED)
    a = p.parse_args(argv)
    sizes = build_english(a.cache_dir, a.seed)
    print("en: " + " ".join(f"{k}={v}" for k, v in sizes.items()) + f", {len(INTENTS)} intents")


if __name__ == "__main__":
    main()
