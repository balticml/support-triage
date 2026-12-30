from pathlib import Path

import numpy as np
from transformers import AutoModel, AutoTokenizer

from support_triage import intent_map as im


def test_classical_mds_recovers_planar_distances() -> None:
    pts = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 4.0], [3.0, 4.0], [1.0, 1.0]])
    dist = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    xy = im.classical_mds(dist)
    got = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    np.testing.assert_allclose(got, dist, atol=1e-9)


def test_the_ring_keeps_departments_together_and_the_top_free() -> None:
    groups = ["A", "B", "A", "C", "B", "A"]
    angles = np.array([0.1, 2.0, 0.3, 4.0, 2.2, 0.2])
    xy = im.ring(angles, groups)
    np.testing.assert_allclose(np.hypot(xy[:, 0], xy[:, 1]), 1)
    assert np.array_equal(xy, im.ring(angles, groups))
    order = np.argsort((np.pi / 2 - np.arctan2(xy[:, 1], xy[:, 0])) % (2 * np.pi))
    walk = [groups[i] for i in order]
    assert walk == sorted(walk, key=walk.index)  # each group in one run around the circle
    assert np.max(xy[:, 1]) < np.cos(2 * np.pi / (len(groups) + 1))  # nothing at 12 o'clock


def test_the_map_places_every_class_and_unrelated_at_the_top(tiny_model_dir: Path) -> None:
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_dir)
    model = AutoModel.from_pretrained(tiny_model_dir).eval()
    rows = [
        ("where is my order 48213", 0),
        ("please cancel order 77102", 1),
        ("i want my money back", 2),
        ("i cannot log in to my account", 3),
        ("gdzie jest moje zamówienie", 0),
        ("chcę zwrot pieniędzy", 2),
    ]
    texts, labels = [u for u, _ in rows], [i for _, i in rows]
    names = ["track_order", "cancel_order", "get_refund", "recover_password", "out_of_scope"]
    vecs = im.embed(model, tokenizer, texts, max_length=16, batch_size=4)
    out = im.build_map(vecs, labels, names)
    assert [c["label"] for c in out["classes"]] == names
    assert out["n"] == len(rows)
    unrelated = out["classes"][-1]
    assert (unrelated["x"], unrelated["y"]) == (0.0, 1.0)
    again = im.embed(model, tokenizer, texts, max_length=16, batch_size=4)
    assert out == im.build_map(again, labels, names)
