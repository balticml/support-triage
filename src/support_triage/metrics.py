"""Metric helpers shared by the fine-tuned model and the LLM baseline evaluations."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypedDict

import numpy as np
import numpy.typing as npt
from sklearn.metrics import f1_score

from support_triage.files import JsonDict

Labels = Sequence[int] | npt.NDArray[np.integer]


class LocaleScores(TypedDict):
    n: int
    accuracy: float
    macro_f1: float


class Summary(TypedDict):
    n: int
    n_locales: int
    accuracy: float
    macro_f1: float
    mean_locale_accuracy: float


def accuracy(y_true: Labels, y_pred: Labels) -> float:
    t, p = np.asarray(y_true), np.asarray(y_pred)
    return float((t == p).mean()) if len(t) else 0.0


def macro_f1(y_true: Labels, y_pred: Labels, n_classes: int) -> float:
    """Macro-F1 over the classes that occur in `y_true` or `y_pred`.

    A label outside 0..n_classes-1 (e.g. -1 = unparsable) is no class of its own: it counts as
    a wrong answer for the true class.
    """
    if not len(y_true):
        return 0.0
    seen = set(np.asarray(y_true).tolist()) | set(np.asarray(y_pred).tolist())
    labels = [c for c in range(n_classes) if c in seen]
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def per_locale(
    locales: Sequence[str], y_true: Labels, y_pred: Labels, n_classes: int
) -> dict[str, LocaleScores]:
    """Count, accuracy and macro-F1 for every locale present, in sorted order."""
    locs, t, p = np.asarray(locales), np.asarray(y_true), np.asarray(y_pred)
    out: dict[str, LocaleScores] = {}
    for loc in sorted(set(locs.tolist())):
        m = locs == loc
        out[loc] = {
            "n": int(m.sum()),
            "accuracy": round(accuracy(t[m], p[m]), 4),
            "macro_f1": round(macro_f1(t[m], p[m], n_classes), 4),
        }
    return out


def summarize(by_locale: dict[str, LocaleScores]) -> Summary:
    """Micro accuracy over all utterances plus the unweighted mean of per-locale accuracies."""
    n = sum(v["n"] for v in by_locale.values())
    if n == 0:
        return {
            "n": 0,
            "n_locales": 0,
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "mean_locale_accuracy": 0.0,
        }
    acc = sum(v["accuracy"] * v["n"] for v in by_locale.values()) / n
    f1 = sum(v["macro_f1"] * v["n"] for v in by_locale.values()) / n
    mean_loc = sum(v["accuracy"] for v in by_locale.values()) / len(by_locale)
    return {
        "n": n,
        "n_locales": len(by_locale),
        "accuracy": round(acc, 4),
        "macro_f1": round(f1, 4),
        "mean_locale_accuracy": round(mean_loc, 4),
    }


def format_table(result: JsonDict) -> str:
    """Plain-text per-locale table for the terminal (shared by `triage-eval` and the baseline)."""
    lines = [f"{'locale':8} {'n':>6} {'acc':>7} {'f1':>7}"]
    for loc, m in result["by_locale"].items():
        lines.append(f"{loc:8} {m['n']:>6} {m['accuracy']:>7.4f} {m['macro_f1']:>7.4f}")
    o = result["overall"]
    lines.append(f"{'ALL':8} {o['n']:>6} {o['accuracy']:>7.4f} {o['macro_f1']:>7.4f}")
    if "latency_ms" in result:
        lines.append(f"latency ms (bs=1): {result['latency_ms']}")
    return "\n".join(lines)
