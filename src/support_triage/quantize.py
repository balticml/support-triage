"""Weight-only int8 for an ONNX graph, standard ops only (DequantizeLinear, Gather, Cast, Mul).

MatMul weights get one scale per output column, the embedding table one scale per row and is
dequantised after the lookup. Activations stay fp32.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import NodeProto, TensorProto, helper, numpy_helper


def symmetric_int8(w: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric int8 with one scale per slice along `axis`; returns (q, scale)."""
    amax = np.abs(w).max(axis=axis, keepdims=True)
    scale = np.maximum(amax, 1e-8) / 127.0
    q = np.clip(np.rint(w / scale), -127, 127).astype(np.int8)
    return q, scale.astype(np.float32).reshape(-1)


def quantize_weight_only_int8(src: str | Path, dst: str | Path) -> dict[str, int]:
    """Rewrite `src` into `dst`. Returns counts of converted MatMul weights and Gather tables."""
    model = onnx.load(str(src))
    graph = model.graph
    initializers = {t.name: t for t in graph.initializer}
    new_initializers: list[TensorProto] = []
    replaced: set[str] = set()  # fp32 initializers no longer referenced
    dequantized: dict[str, str] = {}  # weight name -> dequantised tensor name (shared weights)
    nodes: list[NodeProto] = []
    stats = {"matmul": 0, "gather": 0}

    def is_float_matrix(name: str) -> bool:
        t = initializers.get(name)
        return t is not None and t.data_type == TensorProto.FLOAT and len(t.dims) == 2

    for node in graph.node:
        if node.op_type == "MatMul" and is_float_matrix(node.input[1]):
            name = node.input[1]
            if name not in dequantized:
                q, scale = symmetric_int8(numpy_helper.to_array(initializers[name]), axis=0)
                new_initializers += [
                    numpy_helper.from_array(q, name + "_q8"),
                    numpy_helper.from_array(scale, name + "_scale"),
                ]
                nodes.append(
                    helper.make_node(
                        "DequantizeLinear", [name + "_q8", name + "_scale"], [name + "_dq"], axis=1
                    )
                )
                dequantized[name] = name + "_dq"
                replaced.add(name)
                stats["matmul"] += 1
            node.input[1] = dequantized[name]
            nodes.append(node)
        elif node.op_type == "Gather" and is_float_matrix(node.input[0]):
            name, ids, out = node.input[0], node.input[1], node.output[0]
            q, scale = symmetric_int8(numpy_helper.to_array(initializers[name]), axis=1)
            new_initializers += [
                numpy_helper.from_array(q, name + "_q8"),
                numpy_helper.from_array(scale, name + "_scale"),
                numpy_helper.from_array(np.array([-1], dtype=np.int64), name + "_last_axis"),
            ]
            nodes += [
                helper.make_node("Gather", [name + "_q8", ids], [out + "_q8"], axis=0),
                helper.make_node("Cast", [out + "_q8"], [out + "_f32"], to=TensorProto.FLOAT),
                helper.make_node("Gather", [name + "_scale", ids], [out + "_scale"], axis=0),
                helper.make_node("Unsqueeze", [out + "_scale", name + "_last_axis"], [out + "_s"]),
                helper.make_node("Mul", [out + "_f32", out + "_s"], [out]),
            ]
            replaced.add(name)
            stats["gather"] += 1
        else:
            nodes.append(node)

    still_used = {i for n in nodes for i in n.input}
    kept = [t for t in graph.initializer if t.name not in replaced or t.name in still_used]
    del graph.node[:]
    graph.node.extend(nodes)
    del graph.initializer[:]
    graph.initializer.extend(kept + new_initializers)
    onnx.checker.check_model(model)
    onnx.save(model, str(dst))
    return stats
