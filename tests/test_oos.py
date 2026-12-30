from pathlib import Path

from support_triage import data, oos


def test_sentences_are_trimmed_deduplicated_and_kept_between_2_and_200_characters() -> None:
    assert oos.clean(["  a  b ", "a b", "x", "", "y" * 201, "ok"]) == ["a b", "ok"]


def test_the_split_is_80_10_10_and_loses_nothing() -> None:
    items = [str(i) for i in range(20)]
    train, val, test = oos.split_80_10_10(items, seed=1)
    assert (len(train), len(val), len(test)) == (16, 2, 2)
    assert sorted(train + val + test) == sorted(items)


def test_every_locale_has_a_flores_and_a_tatoeba_source() -> None:
    assert set(oos.SOURCES) == set(data.LOCALES)


def test_out_of_scope_rows_become_a_new_last_class(cache_dir: Path, oos_cache_dir: Path) -> None:
    requests = data.load_locales("en,pl", "train", cache_dir)
    extra = oos.load_oos("en,pl", "train", oos_cache_dir)
    ds = oos.add_oos(requests, extra)
    names = data.intent_names(ds)
    assert names == [*data.intent_names(requests), oos.OOS_LABEL]
    assert len(ds) == len(requests) + len(extra) == 14
    assert ds["intent"].count(len(names) - 1) == 6
    assert set(ds.column_names) == {"id", "locale", "utt", "intent"}
