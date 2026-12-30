import pytest

from support_triage import metrics


def test_accuracy_is_the_share_of_exact_matches_and_zero_for_no_rows() -> None:
    assert metrics.accuracy([0, 1, 2], [0, 1, 1]) == pytest.approx(2 / 3)
    assert metrics.accuracy([], []) == 0.0


def test_an_unparsable_prediction_counts_as_wrong_in_macro_f1() -> None:
    assert metrics.macro_f1([0, 1], [0, 1], 2) == 1.0
    assert metrics.macro_f1([0, 1], [0, -1], 2) == 0.5
    assert metrics.macro_f1([], [], 2) == 0.0


def test_macro_f1_averages_over_the_classes_that_occur_as_truth_or_prediction() -> None:
    assert metrics.macro_f1([0, 0], [0, 0], 3) == 1.0  # classes 1 and 2 never occur
    assert metrics.macro_f1([0, 0], [0, 1], 3) == pytest.approx(1 / 3)  # F1 2/3 and 0


def test_per_locale_scores_every_locale_in_sorted_order() -> None:
    by = metrics.per_locale(["pl", "en", "pl", "en"], [0, 0, 1, 1], [0, 0, 0, 1], 2)
    assert list(by) == ["en", "pl"]
    assert by["en"] == {"n": 2, "accuracy": 1.0, "macro_f1": 1.0}
    assert by["pl"]["accuracy"] == 0.5


def test_summary_weights_accuracy_by_rows_but_averages_locales_equally() -> None:
    locales = ["en"] * 3 + ["pl"]
    by = metrics.per_locale(locales, [0, 0, 0, 0], [0, 0, 0, 1], 2)
    summary = metrics.summarize(by)
    assert summary["n"] == 4
    assert summary["n_locales"] == 2
    assert summary["accuracy"] == 0.75  # 3 of 4 rows
    assert summary["mean_locale_accuracy"] == 0.5  # (1.0 + 0.0) / 2


def test_an_empty_summary_has_the_same_keys_as_a_full_one() -> None:
    full = metrics.summarize(metrics.per_locale(["en"], [0], [0], 1))
    assert metrics.summarize({}).keys() == full.keys()
