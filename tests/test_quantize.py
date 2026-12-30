from pathlib import Path

import numpy as np
import onnx
import torch

from support_triage import export_onnx as ex
from support_triage.quantize import quantize_weight_only_int8, symmetric_int8


def test_int8_round_trip_error_is_within_half_a_step_per_column() -> None:
    w = np.random.default_rng(0).normal(size=(16, 8)).astype(np.float32)
    q, scale = symmetric_int8(w, axis=0)
    assert q.dtype == np.int8
    assert scale.shape == (8,)
    assert np.all(np.abs(q.astype(np.float32) * scale - w) <= scale / 2 + 1e-6)


def test_an_all_zero_column_quantises_without_dividing_by_zero() -> None:
    q, scale = symmetric_int8(np.zeros((4, 2), dtype=np.float32), axis=0)
    assert np.all(q == 0)
    assert np.all(scale > 0)


def test_weight_only_int8_uses_standard_ops_and_stays_close_to_fp32(
    tmp_path: Path, tiny_model_dir: Path
) -> None:
    model, tok = ex.load_for_export(tiny_model_dir)
    wrapper = ex.ExportWrapper(model).eval()
    enc = tok(["where is my order", "i want my money back"], padding=True, return_tensors="pt")
    fp32 = tmp_path / "m.onnx"
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (enc["input_ids"], enc["attention_mask"]),
            str(fp32),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={"input_ids": {0: "b", 1: "s"}, "attention_mask": {0: "b", 1: "s"}},
            opset_version=ex.OPSET,
            dynamo=False,
        )
    q = tmp_path / "q.onnx"
    stats = quantize_weight_only_int8(fp32, q)
    assert stats["matmul"] > 0
    assert stats["gather"] == 1  # the embedding table
    ops = {n.op_type for n in onnx.load(str(q)).graph.node}
    assert "DequantizeLinear" in ops
    assert "MatMulInteger" not in ops  # activations stay fp32
    assert q.stat().st_size < fp32.stat().st_size

    ref = ex.ort_logits(ex.ort_session(fp32), enc)
    got = ex.ort_logits(ex.ort_session(q), enc)
    assert got.shape == ref.shape
    assert np.abs(got - ref).max() < 0.1 * (np.abs(ref).max() + 1e-6) + 1e-3
