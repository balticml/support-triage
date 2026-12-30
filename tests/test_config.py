from pathlib import Path

import pytest

from support_triage.baseline_llm import BaselineConfig
from support_triage.train import TrainConfig

CONFIGS = Path(__file__).parents[1] / "configs"


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "c.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_overrides_are_parsed_as_yaml_and_win_over_the_file(tmp_path: Path) -> None:
    path = write(tmp_path, "name: x\nepochs: 2\nlearning_rate: 1.0e-4\n")
    cfg = TrainConfig.load(path, ["epochs=1", "limit_per_locale=8", "bf16=false"])
    assert (cfg.name, cfg.epochs, cfg.limit_per_locale, cfg.bf16) == ("x", 1, 8, False)
    assert cfg.learning_rate == 1e-4


def test_an_empty_file_gives_the_defaults(tmp_path: Path) -> None:
    assert TrainConfig.load(write(tmp_path, "")) == TrainConfig()


def test_an_unknown_key_is_an_error_not_a_silent_default(tmp_path: Path) -> None:
    path = write(tmp_path, "name: x\n")
    with pytest.raises(ValueError, match="unknown config key"):
        TrainConfig.load(path, ["nope=1"])
    with pytest.raises(ValueError, match="key=value"):
        TrainConfig.load(path, ["epochs"])


def test_a_config_round_trips_through_its_saved_yaml(tmp_path: Path) -> None:
    cfg = TrainConfig(name="x", layers=12, oos=True)
    cfg.save(tmp_path / "saved.yaml")
    assert TrainConfig.load(tmp_path / "saved.yaml") == cfg


def test_a_baseline_rejects_an_unknown_backend_or_split(tmp_path: Path) -> None:
    path = write(tmp_path, "name: b\n")
    with pytest.raises(ValueError, match="backend"):
        BaselineConfig.load(path, ["backend=openai"])
    with pytest.raises(ValueError, match="split"):
        BaselineConfig.load(path, ["split=dev"])


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")), ids=lambda p: p.name)
def test_every_shipped_config_loads(path: Path) -> None:
    if path.name.startswith("baseline"):
        assert BaselineConfig.load(path).model
    else:
        assert TrainConfig.load(path).model.startswith("jhu-clsp/")
