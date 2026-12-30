from pathlib import Path

import pytest

from conftest import tiny_config
from support_triage.evaluate import evaluate_run
from support_triage.files import read_json
from support_triage.train import run


@pytest.fixture(scope="module")
def plain_run(
    tmp_path_factory: pytest.TempPathFactory, session_cache_dir: Path, tiny_model_dir: Path
) -> Path:
    """A run without the out_of_scope class."""
    return run(tiny_config(tiny_model_dir, session_cache_dir, tmp_path_factory.mktemp("runs")))


def test_results_cover_every_locale_and_are_saved_with_every_error(
    plain_run: Path, session_cache_dir: Path
) -> None:
    result = evaluate_run(
        plain_run, "en,pl", "test", cache_dir=session_cache_dir, batch_size=3, realistic_path=None
    )
    assert set(result["by_locale"]) == {"en", "pl"}
    assert result["overall"]["n"] == 8
    assert "cpu_bs1_fp32" in result["latency_ms"]
    assert read_json(plain_run / "eval" / "test.json")["overall"] == result["overall"]
    errors = read_json(plain_run / "eval" / "test_errors.json")
    assert len(errors) == round(8 * (1 - result["overall"]["accuracy"]))
    assert all({"id", "locale", "utt", "label", "pred"} <= set(e) for e in errors)


def test_a_model_without_out_of_scope_skips_the_hand_written_messages(
    plain_run: Path, session_cache_dir: Path, realistic_path: Path
) -> None:
    result = evaluate_run(
        plain_run,
        "en",
        cache_dir=session_cache_dir,
        measure_latency=False,
        realistic_path=realistic_path,
    )
    assert "out_of_scope" not in result
    assert "latency_ms" not in result
    assert not (plain_run / "eval" / "realistic.json").exists()


def test_out_of_scope_recall_and_the_hand_written_messages_are_scored(
    tmp_path: Path, cache_dir: Path, oos_cache_dir: Path, tiny_model_dir: Path, realistic_path: Path
) -> None:
    cfg = tiny_config(
        tiny_model_dir,
        cache_dir,
        tmp_path / "runs",
        train_locales="en,pl",
        oos=True,
        oos_cache_dir=str(oos_cache_dir),
        oos_weight=0.3,
        augment=0.5,
        wrap=0.5,
        distract=0.5,
    )
    run_dir = run(cfg)
    result = evaluate_run(
        run_dir,
        "en,pl",
        cache_dir=cache_dir,
        oos_cache_dir=oos_cache_dir,
        measure_latency=False,
        realistic_path=realistic_path,
    )
    o = result["out_of_scope"]
    assert o["n"] == 6
    assert 0.0 <= o["recall"] <= 1.0
    assert 0.0 <= o["false_reject_rate"] <= 1.0
    assert set(o["by_locale_recall"]) == {"en", "pl"}
    real = read_json(run_dir / "eval" / "realistic.json")
    assert real["overall"]["n"] == 3
    assert len(real["errors"]) == round(3 * (1 - real["overall"]["accuracy"]))
