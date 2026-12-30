from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import tiny_config
from support_triage import export_onnx as ex
from support_triage.files import JsonDict, read_json
from support_triage.train import run


def test_the_vocabulary_map_keeps_ids_in_order_and_sends_the_rest_to_unk() -> None:
    vocab_map, kept = ex.build_vocab_map({3, 7}, vocab_size=10, unk_id=0)
    assert kept.tolist() == [0, 3, 7]
    assert vocab_map.tolist() == [0, 0, 0, 1, 0, 0, 0, 2, 0, 0]


@pytest.fixture(scope="module")
def tiny_run(
    tmp_path_factory: pytest.TempPathFactory, tiny_model_dir: Path, session_cache_dir: Path
) -> Path:
    runs = tmp_path_factory.mktemp("runs")
    return run(tiny_config(tiny_model_dir, session_cache_dir, runs, train_locales="en,pl"))


def export(run_dir: Path, out: Path, cache: Path, *, prune: bool) -> JsonDict:
    return ex.export(
        run_dir,
        out,
        prune_vocab=prune,
        cache_dir=cache,
        prune_locales="en,pl",
        parity_locales="en,pl",
        parity_per_locale=4,
    )


@pytest.mark.parametrize("prune", [False, True], ids=["full", "pruned"])
def test_the_onnx_files_agree_with_pytorch(
    tmp_path: Path, tiny_run: Path, session_cache_dir: Path, prune: bool
) -> None:
    out = tmp_path / "export"
    stats = export(tiny_run, out, session_cache_dir, prune=prune)
    for name in ("onnx/model.onnx", "onnx/model_quantized.onnx", "tokenizer.json"):
        assert (out / name).exists(), name
    assert stats["parity"]["n"] == 8
    assert stats["parity"]["model.onnx"]["argmax_agreement"] == 1.0
    assert stats["parity"]["model.onnx"]["max_abs_logit_diff"] < 1e-3
    assert "model_quantized.onnx" in stats["latency_ms_cpu_bs1"]
    assert read_json(out / "export.json") == stats


def test_a_pruned_export_records_both_vocabulary_sizes(
    tmp_path: Path, tiny_run: Path, session_cache_dir: Path
) -> None:
    stats = export(tiny_run, tmp_path / "export", session_cache_dir, prune=True)
    assert stats["vocab_size_pruned"] < stats["vocab_size_original"]
    config = read_json(tmp_path / "export" / "config.json")
    assert config["vocab_size"] == stats["vocab_size_original"]  # what the tokenizer emits
    assert config["pruned_vocab_size"] == stats["vocab_size_pruned"]


def test_a_token_outside_the_pruned_vocabulary_reads_as_unk(
    tiny_run: Path, session_cache_dir: Path
) -> None:
    model, tok = ex.load_for_export(tiny_run / "model")
    keep = ex.used_token_ids(tok, "en", session_cache_dir)  # English only: Polish becomes UNK
    vocab_map, kept = ex.build_vocab_map(keep, model.config.vocab_size, tok.unk_token_id)
    ex.prune_embeddings(model, kept)
    wrapper = ex.ExportWrapper(model, vocab_map).eval()
    polish = tok("gdzie jest", return_tensors="pt")
    unk_only = tok("[UNK] [UNK]", return_tensors="pt")
    with torch.no_grad():
        a = wrapper(polish["input_ids"], polish["attention_mask"]).numpy()
        b = wrapper(unk_only["input_ids"], unk_only["attention_mask"]).numpy()
    np.testing.assert_allclose(a, b, atol=1e-5)
