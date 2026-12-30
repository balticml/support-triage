"""A ring of the request types for the web widget, ordered by meaning.

    triage-map --run runs/20261103-114307-mmbert-small --out web/map.json

The 27 requests sit on a circle, each department's requests side by side, "Unrelated"
(out_of_scope) at the top. The order comes from the base model the run was fine-tuned from:
every validation message is mean-pooled, the common direction removed, the vectors L2-normalised
and averaged per class; classical MDS of the cosine distances between these centroids gives each
class an angle. Departments follow the circular mean of their requests' angles, requests inside
a department their own. Deterministic. README explains why the base model and not the
fine-tuned one.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
from transformers import AutoModel, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from support_triage import data, oos
from support_triage.cli import parser, prepare_console
from support_triage.files import JsonDict, label_names, read_json, write_json
from support_triage.modeling import encode_batches, pick_device

DEPARTMENT_GAP = 1.5  # space between departments on the ring, in request widths

Matrix = npt.NDArray[np.float64]


@torch.no_grad()
def embed(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    texts: list[str],
    max_length: int,
    batch_size: int,
) -> Matrix:
    """Mean-pooled last hidden state per text, centred over the batch and L2-normalised."""
    device = next(model.parameters()).device
    out = []
    for enc in encode_batches(tokenizer, texts, max_length, batch_size, device):
        hidden = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
        hidden = hidden.last_hidden_state.float()
        mask = enc["attention_mask"].unsqueeze(-1).float()
        out.append(((hidden * mask).sum(1) / mask.sum(1)).cpu().numpy())
    vecs = np.concatenate(out).astype(np.float64)
    vecs -= vecs.mean(0)  # the shared direction every sentence has would swamp the differences
    normalised: Matrix = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
    return normalised


def centroids(vectors: Matrix, labels: list[int], classes: list[int]) -> Matrix:
    """Mean vector of each of `classes`, L2-normalised; a class without examples raises."""
    labels_arr = np.asarray(labels)
    out = np.zeros((len(classes), vectors.shape[1]))
    for row, c in enumerate(classes):
        rows = vectors[labels_arr == c]
        if not len(rows):
            raise ValueError(f"class {c} has no examples")
        out[row] = rows.mean(0)
    normalised: Matrix = out / np.linalg.norm(out, axis=1, keepdims=True)
    return normalised


def classical_mds(dist: Matrix, dims: int = 2) -> Matrix:
    """Torgerson MDS. Signs are fixed so that each axis's largest coordinate is positive."""
    n = len(dist)
    j = np.eye(n) - np.ones((n, n)) / n
    b = -0.5 * j @ (dist**2) @ j
    vals, vecs = np.linalg.eigh(b)
    order = np.argsort(vals)[::-1][:dims]
    xy: Matrix = vecs[:, order] * np.sqrt(np.maximum(vals[order], 0))
    for k in range(dims):
        if xy[np.argmax(np.abs(xy[:, k])), k] < 0:
            xy[:, k] *= -1
    return xy


def _from_top(angle: float) -> float:
    """Clockwise distance from 12 o'clock, in radians."""
    return float((np.pi / 2 - angle) % (2 * np.pi))


def ring(angles: Matrix, groups: list[str], gap: float = DEPARTMENT_GAP) -> Matrix:
    """Place items on the unit circle, clockwise from the top.

    One slot per item, `gap` slots between groups, and one slot with a gap on each side kept
    free at the top for "Unrelated". Groups follow the circular mean of their items' `angles`,
    items inside a group their own angle.
    """
    members = {g: [i for i, x in enumerate(groups) if x == g] for g in set(groups)}

    def group_angle(g: str) -> float:
        return _from_top(float(np.angle(np.exp(1j * angles[members[g]]).sum())))

    order = sorted(members, key=group_angle)
    total = len(groups) + gap * (len(order) - 1) + 1 + 2 * gap
    xy = np.zeros((len(groups), 2))
    cursor = 0.5 + gap
    for k, g in enumerate(order):
        cursor += gap if k else 0
        for i in sorted(members[g], key=lambda i: _from_top(float(angles[i]))):
            a = np.pi / 2 - 2 * np.pi * (cursor + 0.5) / total
            xy[i] = (np.cos(a), np.sin(a))
            cursor += 1
    return xy


def layout(class_vectors: Matrix, groups: list[str]) -> Matrix:
    """Ring positions of the classes from their centroid vectors (one row per class)."""
    dist = np.clip(1 - class_vectors @ class_vectors.T, 0, 2)
    np.fill_diagonal(dist, 0)
    xy = classical_mds(dist)
    return ring(np.arctan2(xy[:, 1], xy[:, 0]), groups)


def build_map(vecs: Matrix, labels: list[int], names: list[str]) -> JsonDict:
    """The content of map.json from one embedding per message (`embed`) and its class id.

    Every class gets its department and its place on the ring.
    """
    requests = [i for i, n in enumerate(names) if n != oos.OOS_LABEL]
    groups = [data.DEPARTMENTS[names[i]] for i in requests]
    places = layout(centroids(vecs, list(labels), requests), groups)
    xy = {names[i]: p for i, p in zip(requests, places, strict=True)}
    if oos.OOS_LABEL in names:
        xy[oos.OOS_LABEL] = np.array([0.0, 1.0])
    return {
        "method": "ring ordered by classical MDS of base-model class centroids (cosine)",
        "n": len(labels),
        "classes": [
            {
                "label": n,
                "department": data.DEPARTMENTS.get(n, ""),
                "x": round(float(xy[n][0]), 4),
                "y": round(float(xy[n][1]), 4),
            }
            for n in names
        ],
    }


def main(argv: list[str] | None = None) -> None:
    prepare_console()
    p = parser(__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("web/map.json"))
    p.add_argument("--split", default="validation")
    p.add_argument("--limit-per-locale", type=int, default=300)
    p.add_argument("--cache-dir", type=Path, default=data.DEFAULT_CACHE)
    a = p.parse_args(argv)

    summary = read_json(a.run / "summary.json")
    names = label_names(a.run / "model")
    base = summary["model"]  # the checkpoint the run was fine-tuned from
    tokenizer = AutoTokenizer.from_pretrained(base)
    model = AutoModel.from_pretrained(base).to(pick_device()).eval()

    ds = data.load_locales("all", a.split, a.cache_dir, a.limit_per_locale, int(summary["seed"]))
    vecs = embed(model, tokenizer, list(ds["utt"]), int(summary["max_length"]), batch_size=128)
    result = {
        "run": a.run.name,
        "base_model": base,
        "split": a.split,
        **build_map(vecs, list(ds["intent"]), names),
    }
    write_json(a.out, result)
    print(f"{a.out}: {len(names)} classes from {result['n']} messages")


if __name__ == "__main__":
    main()
