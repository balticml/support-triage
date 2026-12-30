"""A smaller tokenizer.json for an export with a pruned vocabulary, token ids unchanged.

    triage-prune-tokenizer --model artifacts/mmbert-small-support-triage-extra-light

The full mmBERT tokenizer holds 256,000 tokens and 580,604 BPE merges; the browser builds them
into about 90 MB of objects. A pruned export only knows the tokens it kept (every other id is
mapped to UNK inside the graph, see export_onnx.py), so the tokenizer can drop what can never
reach the model as anything but UNK.

Kept: the export's tokens, every token BPE passes through on the way to one of them (its
derivation from single characters with the full merge list), the 256 byte-fallback tokens and
the special tokens; merges whose result is kept. Ids stay as they are, so the same ONNX graph
serves both tokenizers.

Exact for every text whose full tokenization uses only kept tokens: at each step full BPE
applies the lowest-ranked merge among adjacent pairs; on such a text every merge it applies
builds a kept token (a final one or an intermediate on the way to one), so the pruned list
holds it, and as the pruned list is a subset, it is also the lowest-ranked one there. By
induction both produce the same pieces. A text with a token outside the export (UNK to the
model with the full tokenizer) is split into smaller pieces instead; `--verify` measures what
that costs.
"""

from __future__ import annotations

import copy
import itertools
import json
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper
from tokenizers import Tokenizer

from support_triage import data, oos
from support_triage.cli import parser, prepare_console
from support_triage.config import MAX_LENGTH
from support_triage.files import JsonDict, label_names, read_json, read_jsonl, write_json
from support_triage.text import normalise_text

Merge = tuple[str, str]


def kept_ids(onnx_path: Path, vocab_size: int, unk_id: int) -> set[int]:
    """Ids the graph does not send to UNK, read off its vocabulary map initializer."""
    graph = onnx.load(str(onnx_path), load_external_data=False).graph
    maps = [
        numpy_helper.to_array(t)
        for t in graph.initializer
        if t.data_type == onnx.TensorProto.INT64 and list(t.dims) == [vocab_size]
    ]
    if len(maps) != 1:
        raise ValueError(f"expected one vocabulary map of length {vocab_size}, found {len(maps)}")
    vocab_map = maps[0]
    return {int(i) for i in np.flatnonzero(vocab_map != vocab_map[unk_id])} | {unk_id}


def derivation(token: str, ranks: dict[Merge, int]) -> list[str]:
    """Every token BPE forms while building `token` from its characters (the result last)."""
    parts = list(token)
    seen = list(parts)
    while len(parts) > 1:
        pairs = [(ranks.get(pair), i) for i, pair in enumerate(itertools.pairwise(parts))]
        pairs = [(r, i) for r, i in pairs if r is not None]
        if not pairs:
            break
        _, i = min(pairs)
        parts[i : i + 2] = [parts[i] + parts[i + 1]]
        seen.append(parts[i])
    return seen


def _as_pair(merge: str | list[str]) -> Merge:
    """A merge as tokenizer.json stores it, `"a b"` (older format) or `["a", "b"]`."""
    a, b = merge.split(" ", 1) if isinstance(merge, str) else merge
    return a, b


def prune(tokenizer: JsonDict, keep: set[int]) -> tuple[JsonDict, JsonDict]:
    """The tokenizer.json content without what cannot lead to a kept id, and the counts."""
    model = tokenizer["model"]
    vocab: dict[str, int] = model["vocab"]
    merges = [_as_pair(m) for m in model["merges"]]
    ranks = {pair: r for r, pair in enumerate(merges)}
    by_id = {i: t for t, i in vocab.items()}
    needed: set[str] = set()
    for i in keep:
        token = by_id.get(i)
        if token is not None:
            needed.add(token)
            needed.update(derivation(token, ranks))
    needed.update(t for t in vocab if t.startswith("<0x") and t.endswith(">") and len(t) == 6)
    needed.update(a["content"] for a in tokenizer.get("added_tokens", []) if a["content"] in vocab)
    if model.get("unk_token"):
        needed.add(model["unk_token"])
    new_vocab = {t: i for t, i in vocab.items() if t in needed}
    new_merges = [m for m in merges if m[0] in needed and m[1] in needed and m[0] + m[1] in needed]
    out = copy.deepcopy(tokenizer)
    out["model"]["vocab"] = new_vocab
    plain = isinstance(model["merges"][0], str)
    out["model"]["merges"] = [" ".join(m) if plain else list(m) for m in new_merges]
    stats: JsonDict = {
        "vocab": [len(vocab), len(new_vocab)],
        "merges": [len(merges), len(new_merges)],
        "kept_by_export": len(keep),
    }
    return out, stats


def random_texts(texts: list[str], n: int, seed: int = 0) -> list[str]:
    """Make up `n` strings from pieces of the words in `texts` and characters of other scripts.

    The check then also covers words nobody wrote, in alphabets the shop's languages do not use.
    """
    rng = random.Random(seed)
    words = sorted({w for t in texts for w in normalise_text(t).split()})
    alphabet = sorted({c for w in words for c in w}) + list("東京日本語한국어ابجدहिन्दी🙂ß€")
    out = []
    for _ in range(n):
        parts: list[str] = []
        for _ in range(rng.randint(1, 12)):
            if rng.random() < 0.15:
                parts.append("".join(rng.choice(alphabet) for _ in range(rng.randint(1, 8))))
            else:
                w = rng.choice(words)
                i = rng.randrange(len(w))
                parts.append(
                    w[i : i + rng.randint(1, len(w))] + rng.choice(["", "", rng.choice(words)])
                )
        out.append(" ".join(parts))
    return out


def compare(full: Tokenizer, pruned: Tokenizer, keep: set[int], texts: list[str]) -> JsonDict:
    """Count the texts both tokenizers split identically.

    `in_vocab` are the texts whose full tokenization uses only kept ids; every one of them must
    come out identical. `other` are the rest, where the pruned tokenizer may differ.
    """
    n_in = same_in = same_out = 0
    for text in texts:
        a = full.encode(normalise_text(text)).ids
        b = pruned.encode(normalise_text(text)).ids
        if all(i in keep for i in a):
            n_in += 1
            same_in += a == b
        else:
            same_out += a == b
    n_out = len(texts) - n_in
    return {
        "n": len(texts),
        "in_vocab": n_in,
        "in_vocab_identical": same_in,
        "other": n_out,
        "other_identical": same_out,
    }


def onnx_accuracy(
    session: ort.InferenceSession, tok: Tokenizer, texts: list[str], labels: list[int]
) -> float:
    """Accuracy of the ONNX model on `texts`, one at a time, tokenized with `tok`."""
    hits = 0
    for text, label in zip(texts, labels, strict=True):
        ids = np.array([tok.encode(normalise_text(text)).ids[:MAX_LENGTH]], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
        logits: Any = session.run(["logits"], feed)[0]
        hits += int(logits.argmax(-1)[0] == label)
    return round(hits / len(texts), 4)


def verify_tokenizers(model_dir: Path, keep: set[int], per_locale: int = 500) -> JsonDict:
    """Run both tokenizers on every evaluation set.

    Reports where their output is identical and the int8 model's accuracy with each.
    """
    full = Tokenizer.from_file(str(model_dir / "tokenizer.full.json"))
    pruned = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    names = label_names(model_dir)
    test = data.load_locales("all", "test", data.DEFAULT_CACHE, per_locale, seed=0)
    real = data.load_realistic(data.REALISTIC, names)
    oos_test = oos.load_oos("all", "test", oos.DEFAULT_CACHE, per_locale, seed=0)
    sets = {
        "test": list(test["utt"]),
        "out_of_scope_test": list(oos_test["utt"]),
        "hand_written_test": list(real["utt"]),
        "hand_written_train": [r["utt"] for r in read_jsonl(data.REALISTIC_TRAIN)],
    }
    sets["random"] = random_texts([t for v in sets.values() for t in v], 5000)
    out: JsonDict = {name: compare(full, pruned, keep, texts) for name, texts in sets.items()}

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    session = ort.InferenceSession(
        str(model_dir / "onnx" / "model_quantized.onnx"),
        options,
        providers=["CPUExecutionProvider"],
    )
    oos_id = names.index(oos.OOS_LABEL)
    for name, labels in [
        ("test", list(test["intent"])),
        ("hand_written_test", list(real["intent"])),
        ("out_of_scope_test", [oos_id] * len(oos_test)),
    ]:
        texts = sets[name]
        out[name]["accuracy_full_tokenizer"] = onnx_accuracy(session, full, texts, labels)
        out[name]["accuracy_pruned_tokenizer"] = onnx_accuracy(session, pruned, texts, labels)
    return out


def prune_model_dir(model_dir: Path, *, verify: bool = False) -> JsonDict:
    """Replace `tokenizer.json` with the pruned one and record the counts in `export.json`.

    The original is kept as `tokenizer.full.json`, and later runs prune from it.
    """
    path = model_dir / "tokenizer.json"
    backup = model_dir / "tokenizer.full.json"
    if not backup.exists():
        shutil.copyfile(path, backup)
    full = json.loads(backup.read_text(encoding="utf-8"))
    vocab = full["model"]["vocab"]
    keep = kept_ids(model_dir / "onnx" / "model_quantized.onnx", len(vocab), vocab["<unk>"])
    pruned, stats = prune(full, keep)
    compact = json.dumps(pruned, ensure_ascii=False, separators=(",", ":"))
    path.write_text(compact, encoding="utf-8", newline="\n")
    stats["bytes"] = [backup.stat().st_size, path.stat().st_size]
    if verify:
        stats["check"] = verify_tokenizers(model_dir, keep)
    export = read_json(model_dir / "export.json")
    export["tokenizer_pruned"] = stats
    write_json(model_dir / "export.json", export)
    return stats


def main(argv: list[str] | None = None) -> None:
    prepare_console()
    p = parser(__doc__)
    p.add_argument("--model", type=Path, required=True, help="an export made with --prune-vocab")
    p.add_argument("--verify", action="store_true", help="compare both tokenizers on the eval sets")
    a = p.parse_args(argv)
    stats = prune_model_dir(a.model, verify=a.verify)
    print(f"{a.model / 'tokenizer.json'}: {stats}")


if __name__ == "__main__":
    main()
