"""JSON and JSONL files, run directories, and the label names a saved model carries."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

# A JSON object as read or written: results, summaries, configs of saved models.
JsonDict = dict[str, Any]


def new_run_dir(root: str | Path, name: str) -> Path:
    """`<root>/<YYYYmmdd-HHMMSS>-<name>/`, created; refuses to reuse an existing directory."""
    run = Path(root) / f"{time.strftime('%Y%m%d-%H%M%S')}-{name}"
    run.mkdir(parents=True, exist_ok=False)
    return run


def write_json(path: str | Path, obj: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: str | Path) -> list[Any]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line]


def label_names(model_dir: Path) -> list[str]:
    """Class names in id order, from a saved model's config.json."""
    id2label = read_json(model_dir / "config.json")["id2label"]
    return [id2label[str(i)] for i in range(len(id2label))]
