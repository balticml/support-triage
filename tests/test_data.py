import random
from pathlib import Path

import pytest

from support_triage import data


def test_locales_come_from_all_a_comma_list_or_a_list_and_are_validated() -> None:
    assert data.resolve_locales("all") == list(data.LOCALES)
    assert data.resolve_locales(" en, pl ") == ["en", "pl"]
    assert data.resolve_locales(["de"]) == ["de"]
    with pytest.raises(ValueError, match="unknown"):
        data.resolve_locales("en,xx")
    with pytest.raises(ValueError, match="no locales"):
        data.resolve_locales("")


def test_placeholders_become_values_and_unknown_ones_their_lower_cased_name() -> None:
    rng = random.Random(0)
    text = "cancel order {{Order Number}} for {{Person Name}}, {{Account Type}} account"
    out = data.fill_placeholders(text, rng)
    assert "{" not in out
    assert out.startswith("cancel order ")
    assert data.fill_placeholders("ship to {{Store Location}}", rng) == "ship to store location"
    assert data.fill_placeholders("plain text", rng) == "plain text"


def test_the_split_keeps_every_intent_in_every_split_and_is_seeded() -> None:
    rows = [(f"utt {i} {intent}", intent) for intent in data.INTENTS for i in range(20)]
    splits = data.stratified_split(rows, seed=1)
    assert {len(s) for s in splits.values()} == {27 * 16, 27 * 2}
    for split in splits.values():
        assert {intent for _, intent in split} == set(data.INTENTS)
    assert not set(splits["train"]) & set(splits["test"])
    assert splits == data.stratified_split(rows, seed=1)
    assert splits != data.stratified_split(rows, seed=2)


def test_a_dataset_has_the_fixed_schema_and_deterministic_ids() -> None:
    ds = data.make_dataset("pl", "test", [("gdzie jest moje zamówienie", "track_order")])
    assert ds.column_names == ["id", "locale", "utt", "intent", "category"]
    assert ds[0] == {
        "id": "pl-test-0",
        "locale": "pl",
        "utt": "gdzie jest moje zamówienie",
        "intent": data.INTENTS.index("track_order"),
        "category": "ORDER",
    }
    assert data.intent_names(ds) == list(data.INTENTS)


def test_a_missing_split_names_the_command_that_writes_it(cache_dir: Path) -> None:
    with pytest.raises(FileNotFoundError, match="triage-translate --locales de"):
        data.load_split("de", "test", cache_dir)
    with pytest.raises(FileNotFoundError, match="triage-data"):
        data.load_split("en", "test", cache_dir / "empty")


def test_locales_concatenate_and_subsample_with_a_seed(cache_dir: Path) -> None:
    assert len(data.load_split("en", "test", cache_dir)) == 4
    assert len(data.load_locales("en,pl", "train", cache_dir)) == 8
    sub = data.load_locales(["en", "pl"], "train", cache_dir, limit_per_locale=2, seed=1)
    again = data.load_locales(["en", "pl"], "train", cache_dir, limit_per_locale=2, seed=1)
    assert len(sub) == 4
    assert sub["id"] == again["id"]
    whole = data.load_locales("en", "train", cache_dir, limit_per_locale=100, seed=1)
    assert whole["id"] == data.load_split("en", "train", cache_dir)["id"]


def test_hand_written_messages_are_encoded_with_the_given_label_set(realistic_path: Path) -> None:
    names = ["track_order", "cancel_order", "get_refund", "recover_password", "out_of_scope"]
    ds = data.load_realistic(realistic_path, names)
    assert data.intent_names(ds) == names
    assert ds["intent"] == [0, 2, 4]
    assert ds["locale"] == ["en", "pl", "en"]


def test_hand_written_messages_with_a_label_outside_the_set_are_rejected(
    realistic_path: Path,
) -> None:
    with pytest.raises(ValueError, match="out_of_scope"):
        data.load_realistic(realistic_path, ["track_order", "get_refund"])
