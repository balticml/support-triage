"""Out-of-scope sentences for the 28th class: text that is not a customer-support request.

    triage-oos                       # download FLORES-200 + Tatoeba, write data/oos/<locale>/

FLORES-200 (CC BY-SA 4.0): Wikipedia/news sentences, the same 2,009 for every language.
Tatoeba (CC BY 2.0): short everyday sentences, up to `per_locale` sampled per language.
Per locale: FLORES dev + 80% of Tatoeba -> train; FLORES devtest split 300/712 + 10%/10% of
Tatoeba -> validation/test. None of these sentences is a support request, so the test split is
a real out-of-scope recall measurement.
"""

from __future__ import annotations

import io
import random
import tarfile
from pathlib import Path
from typing import IO

import httpx
from datasets import ClassLabel, Dataset, Features, concatenate_datasets

from support_triage import data
from support_triage.cli import parser, prepare_console
from support_triage.config import SEED

OOS_LABEL = "out_of_scope"
FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
TATOEBA_URL = "https://downloads.tatoeba.org/exports/sentences.tar.bz2"
DEFAULT_CACHE = Path("data/oos")
DEFAULT_RAW = DEFAULT_CACHE / "raw"

# locale -> (FLORES-200 code, Tatoeba ISO 639-3 code)
SOURCES: dict[str, tuple[str, str]] = {
    "en": ("eng_Latn", "eng"), "pl": ("pol_Latn", "pol"), "de": ("deu_Latn", "deu"),
    "fr": ("fra_Latn", "fra"), "es": ("spa_Latn", "spa"), "it": ("ita_Latn", "ita"),
    "nl": ("nld_Latn", "nld"), "pt": ("por_Latn", "por"), "cs": ("ces_Latn", "ces"),
    "sv": ("swe_Latn", "swe"),
}  # fmt: skip

FLORES_VALIDATION = 300  # first devtest sentences; the remaining 712 are test


def _open_member(tar: tarfile.TarFile, name: str) -> IO[bytes]:
    member = tar.extractfile(name)
    if member is None:
        raise ValueError(f"{name} is not a regular file in the archive")
    return member


def download(url: str, dst: Path) -> Path:
    """Stream `url` to `dst` once; an existing file is kept."""
    if dst.exists():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    with httpx.stream("GET", url, follow_redirects=True, timeout=120) as r, dst.open("wb") as fh:
        r.raise_for_status()
        for chunk in r.iter_bytes(1 << 20):
            fh.write(chunk)
    return dst


def clean(lines: list[str]) -> list[str]:
    """Whitespace collapsed, 2 to 200 characters, first occurrence only, in input order."""
    seen: set[str] = set()
    out: list[str] = []
    for line in lines:
        s = " ".join(line.split())
        if 2 <= len(s) <= 200 and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def flores_sentences(tar_path: Path, code: str, split: str) -> list[str]:
    with tarfile.open(tar_path, "r:gz") as tar:
        member = _open_member(tar, f"./flores200_dataset/{split}/{code}.{split}")
        return clean(member.read().decode("utf-8").splitlines())


def tatoeba_sentences(
    tar_path: Path, codes: set[str], per_code: int, seed: int
) -> dict[str, list[str]]:
    """One pass over the 12M-line export with a seeded reservoir sample per language."""
    rng = random.Random(seed)
    sample: dict[str, list[str]] = {c: [] for c in codes}
    seen: dict[str, int] = dict.fromkeys(codes, 0)
    with tarfile.open(tar_path, "r:bz2") as tar:
        member = _open_member(tar, "sentences.csv")
        for line in io.TextIOWrapper(member, encoding="utf-8", errors="replace"):
            _, lang, text = line.rstrip("\n").split("\t", 2)
            if lang not in sample:
                continue
            seen[lang] += 1
            if len(sample[lang]) < per_code:
                sample[lang].append(text)
            else:
                j = rng.randrange(seen[lang])
                if j < per_code:
                    sample[lang][j] = text
    return {c: clean(s) for c, s in sample.items()}


def split_80_10_10(items: list[str], seed: int) -> tuple[list[str], list[str], list[str]]:
    """Shuffled (train, validation, test) with a tenth each for validation and test."""
    items = list(items)
    random.Random(seed).shuffle(items)
    n_val = n_test = len(items) // 10
    return items[n_val + n_test :], items[:n_val], items[n_val : n_val + n_test]


def build(
    cache_dir: Path = DEFAULT_CACHE,
    raw_dir: Path = DEFAULT_RAW,
    per_locale: int = 3000,
    seed: int = SEED,
) -> None:
    """Download both sources and write `<cache_dir>/<locale>/<split>.parquet` for every locale."""
    flores = download(FLORES_URL, raw_dir / "flores200_dataset.tar.gz")
    tatoeba = download(TATOEBA_URL, raw_dir / "sentences.tar.bz2")
    codes = {t for _, t in SOURCES.values()}
    everyday = tatoeba_sentences(tatoeba, codes, per_locale, seed)
    for locale, (flores_code, tatoeba_code) in SOURCES.items():
        dev = flores_sentences(flores, flores_code, "dev")
        devtest = flores_sentences(flores, flores_code, "devtest")
        tt_train, tt_val, tt_test = split_80_10_10(everyday[tatoeba_code], seed)
        splits = {
            "train": [(s, "flores") for s in dev] + [(s, "tatoeba") for s in tt_train],
            "validation": [(s, "flores") for s in devtest[:FLORES_VALIDATION]]
            + [(s, "tatoeba") for s in tt_val],
            "test": [(s, "flores") for s in devtest[FLORES_VALIDATION:]]
            + [(s, "tatoeba") for s in tt_test],
        }
        for split, rows in splits.items():
            ds = Dataset.from_dict(
                {
                    "id": [f"oos-{locale}-{split}-{i}" for i in range(len(rows))],
                    "locale": [locale] * len(rows),
                    "utt": [s for s, _ in rows],
                    "source": [src for _, src in rows],
                }
            )
            dst = data.cache_path(locale, split, cache_dir)
            dst.parent.mkdir(parents=True, exist_ok=True)
            ds.to_parquet(str(dst))
        print(
            f"{locale}: "
            + " ".join(f"{k}={len(v)}" for k, v in splits.items())
            + f" (tatoeba {len(everyday[tatoeba_code])})"
        )


def load_oos(
    locales: str | list[str],
    split: str,
    cache_dir: Path = DEFAULT_CACHE,
    limit_per_locale: int | None = None,
    seed: int = SEED,
) -> Dataset:
    """Like `data.load_locales`, for the out-of-scope sentences."""
    parts = []
    for loc in data.resolve_locales(locales):
        path = data.cache_path(loc, split, cache_dir)
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run `triage-oos` first")
        parts.append(data.subsample(Dataset.from_parquet(str(path)), limit_per_locale, seed))
    return data.concat(parts)


def add_oos(requests: Dataset, oos: Dataset) -> Dataset:
    """Request rows plus OOS rows labelled with a new last class; ClassLabel extended."""
    names = [*data.intent_names(requests), OOS_LABEL]
    oos_id = len(names) - 1
    features = requests.features.copy()
    features["intent"] = ClassLabel(names=names)
    keep = [c for c in requests.column_names if c in oos.column_names] + ["intent"]
    oos = oos.add_column("intent", [oos_id] * len(oos))
    oos = oos.remove_columns([c for c in oos.column_names if c not in keep])
    requests = requests.remove_columns([c for c in requests.column_names if c not in keep])
    features = Features({k: v for k, v in features.items() if k in keep})
    return concatenate_datasets([requests.cast(features), oos.cast(features)])


def main(argv: list[str] | None = None) -> None:
    prepare_console()
    p = parser(__doc__)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    p.add_argument("--per-locale", type=int, default=3000, help="Tatoeba sentences per language")
    p.add_argument("--seed", type=int, default=SEED)
    a = p.parse_args(argv)
    build(a.cache_dir, a.raw_dir, a.per_locale, a.seed)


if __name__ == "__main__":
    main()
