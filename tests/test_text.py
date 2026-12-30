import json
from pathlib import Path

import pytest

from support_triage.text import normalise_text

# Shared with web/text.test.js: the widget must prepare text exactly as training did.
CASES = json.loads((Path(__file__).parent / "normalise_cases.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", CASES, ids=[c["text"][:30] or "empty" for c in CASES])
def test_normalise_text_matches_the_shared_cases(case: dict[str, str]) -> None:
    assert normalise_text(case["text"]) == case["normalised"]


def test_normalise_text_keeps_straight_apostrophes_and_drops_all_other_punctuation() -> None:
    assert normalise_text("What's «this» — (really)?") == "what's this really"


def test_normalise_text_is_idempotent() -> None:
    for case in CASES:
        assert normalise_text(case["normalised"]) == case["normalised"]
