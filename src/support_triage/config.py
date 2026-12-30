"""YAML configs for the commands that take `--config`, and the defaults they share."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Self

import yaml

SEED = 42
MAX_LENGTH = 96  # tokens; the messages are short, and the widget cuts at 600 characters


@dataclass
class YamlConfig:
    """Base of the config dataclasses that live in `configs/*.yaml`."""

    @classmethod
    def load(cls, path: str | Path, overrides: list[str] | None = None) -> Self:
        """Read the YAML file plus `key=value` overrides (values parsed as YAML).

        Unknown keys raise, so that a typo in a config never silently falls back to a default.
        """
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        for item in overrides or []:
            key, sep, value = item.partition("=")
            if not sep:
                raise ValueError(f"override must look like key=value, got {item!r}")
            raw[key.strip()] = yaml.safe_load(value)
        unknown = sorted(set(raw) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"unknown config key(s): {unknown}")
        return cls(**raw)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.write_text(yaml.safe_dump(self.to_dict()), encoding="utf-8", newline="\n")
