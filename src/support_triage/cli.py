"""What every command does before its work: the argument parser and the console."""

from __future__ import annotations

import argparse
import os
import sys


def parser(doc: str | None) -> argparse.ArgumentParser:
    """An argument parser whose help is the module docstring, line breaks kept."""
    return argparse.ArgumentParser(
        description=doc, formatter_class=argparse.RawDescriptionHelpFormatter
    )


def prepare_console() -> None:
    """UTF-8 output and quiet tokenizers; called first in every `main`.

    The data is not ASCII and Windows consoles default to a legacy code page. Hugging Face
    tokenizers warn about parallelism after a fork unless told how to behave.
    """
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
