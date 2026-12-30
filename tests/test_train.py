import random
from pathlib import Path

from conftest import tiny_config
from support_triage import data
from support_triage.files import read_json
from support_triage.train import augment, build_model, run, training_data, wrap_message


def test_augment_makes_one_typo_or_swaps_one_word() -> None:
    rng = random.Random(0)
    typos = {augment("where is my order", rng, []) for _ in range(50)}
    assert "where is my order" not in typos
    assert {len(t) for t in typos} == {16, 17}  # one character dropped, or two swapped
    swapped = {augment("where is my order", random.Random(i), ["zzz"]) for i in range(50)}
    assert any("zzz" in s and len(s.split()) == 4 for s in swapped)


def test_augment_leaves_very_short_text_alone() -> None:
    assert augment("hi", random.Random(0), []) == "hi"


def test_a_wrapped_message_still_contains_the_request() -> None:
    rng = random.Random(0)
    for locale in data.LOCALES:
        for _ in range(20):
            assert "where is my order" in wrap_message("where is my order", locale, rng).lower()


def test_noise_is_seeded(tmp_path: Path, cache_dir: Path, tiny_model_dir: Path) -> None:
    cfg = tiny_config(tiny_model_dir, cache_dir, tmp_path, augment=0.5, wrap=0.5)
    first, _ = training_data(cfg)
    second, _ = training_data(cfg)
    assert first["utt"] == second["utt"]
    assert first["utt"] != data.load_locales("en", "train", cache_dir)["utt"]


def test_a_run_writes_its_model_summary_and_no_checkpoints(
    tmp_path: Path, cache_dir: Path, tiny_model_dir: Path
) -> None:
    cfg = tiny_config(
        tiny_model_dir,
        cache_dir,
        tmp_path / "runs",
        train_locales="en,pl",
        dropout=0.1,
        select_best=True,
        logging_steps=1,
    )
    run_dir = run(cfg)
    assert (run_dir / "model" / "config.json").exists()
    assert (run_dir / "model" / "tokenizer.json").exists()
    assert not (run_dir / "trainer").exists()
    summary = read_json(run_dir / "summary.json")
    assert summary["n_train"] == 8
    assert summary["n_intents"] == 4
    assert 0.0 <= summary["validation_accuracy"] <= 1.0


def test_out_of_scope_and_hand_written_rows_are_added_to_the_training_set(
    tmp_path: Path, cache_dir: Path, oos_cache_dir: Path, tiny_model_dir: Path, realistic_path: Path
) -> None:
    cfg = tiny_config(
        tiny_model_dir,
        cache_dir,
        tmp_path / "runs",
        train_locales="en,pl",
        oos=True,
        oos_cache_dir=str(oos_cache_dir),
        oos_limit_per_locale=2,
        oos_weight=0.3,
        realistic_train=str(realistic_path),
        realistic_repeat=2,
    )
    train_ds, _ = training_data(cfg)
    assert len(train_ds) == 8 + 2 * 2 + 2 * 3  # requests, out-of-scope, hand-written twice
    assert data.intent_names(train_ds)[-1] == "out_of_scope"


def test_layers_keeps_only_the_first_encoder_layers(tiny_model_dir: Path) -> None:
    model = build_model(str(tiny_model_dir), ["a", "b"], layers=1)
    assert model.config.num_hidden_layers == 1
    assert len(model.model.layers) == 1
