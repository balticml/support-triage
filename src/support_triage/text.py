"""The one text transformation the model knows; `web/text.js` has the same in JavaScript."""

from __future__ import annotations

import unicodedata


def normalise_text(text: str) -> str:
    """Lower-case, no punctuation except apostrophes, single spaces.

    Applied to every input, in training and in the widget, so that casing and punctuation
    can never become the feature that separates requests from everything else.
    """
    chars = (c for c in text.lower() if c == "'" or not unicodedata.category(c).startswith("P"))
    return " ".join("".join(chars).split())
