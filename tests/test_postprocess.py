"""Inference post-processing: merge rule, upsample-then-binarise, chunked == unchunked, PNG round trip.

Constructed logits and instances; no data access.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from frozen_backbones.eval.postprocess import (
    Instance,
    filter_by_score,
    instances_from_outputs,
    merge_to_phakir_png,
    read_png,
    write_png,
)


# ---------------------------------------------------------------------------
# instances_from_outputs — top-k ueber (Query,Klasse), Reihenfolge Hochskalieren->Binarisieren
# ---------------------------------------------------------------------------


def test_topk_over_query_class_pairs_same_query_two_classes():
    """The same query may appear with two classes in the top-k: top-k runs over (query, class) pairs."""
    q, k = 2, 3  # 2 Queries, 3 Klassen (+1 No-Object)
    class_logits = torch.zeros(q, k + 1)
    # Query 0: hohe Wahrscheinlichkeit fuer Klasse 0 UND Klasse 1.
    class_logits[0, 0] = 5.0
    class_logits[0, 1] = 4.0
    class_logits[0, 2] = -5.0
    class_logits[0, 3] = -5.0  # No-Object niedrig
    # Query 1: niedrige Werte ueberall.
    class_logits[1, :] = -1.0

    mask_logits = torch.full((q, 4, 4), 2.0)  # komplett positive Maske

    instances = instances_from_outputs(
        class_logits, mask_logits, top_k=2, out_hw=(4, 4), chunk=8,
        upsample_dtype="float32", num_classes=k,
    )
    assert len(instances) == 2
    query_idxs = sorted(inst.query_idx for inst in instances)
    cls_idxs = sorted(inst.cls for inst in instances)
    assert query_idxs == [0, 0]  # Query 0 zweimal, mit unterschiedlicher Klasse
    assert cls_idxs == [0, 1]


def test_binarize_after_upsample_differs_from_binarize_before_upsample():
    """A constructed logit where upsample-then-binarise differs from binarise-then-upsample, so the two orders are not equivalent."""
    # 2x2-Logit-Gitter: drei negative Werte, eine schwach positive Ecke.
    native = torch.tensor([[[-5.0, -5.0], [-5.0, 0.5]]])  # [1,2,2]

    # Reihenfolge A (B.1, in instances_from_outputs verwendet): bilinear
    # hochskalieren, DANACH > 0.
    up_logits = torch.nn.functional.interpolate(
        native.unsqueeze(1), size=(8, 8), mode="bilinear", align_corners=False
    ).squeeze(1)
    bin_after = (up_logits > 0)

    # Reihenfolge B (verworfene HF-Reihenfolge): erst binarisieren (nearest-
    # Charakter durch direktes bool-Casting), DANACH hochskalieren mit
    # NEAREST.
    bin_native = (native > 0).float()
    bin_before = torch.nn.functional.interpolate(
        bin_native.unsqueeze(1), size=(8, 8), mode="nearest"
    ).squeeze(1).bool()

    assert not torch.equal(bin_after, bin_before)
    # Reihenfolge A traegt echte Zwischenwerte am Rand (weiche Kante durch
    # bilineare Interpolation vor der Schwelle) — mehr True-Pixel als B, weil
    # die schwache positive Ecke (0.5) durch Interpolation benachbarte
    # Null-Regionen ueber die 0-Schwelle heben kann.
    assert bin_after.sum().item() != bin_before.sum().item()


def test_chunked_equals_unchunked():
    torch.manual_seed(0)
    q, k = 20, 5
    class_logits = torch.randn(q, k + 1)
    mask_logits = torch.randn(q, 6, 8)

    out_chunk1 = instances_from_outputs(
        class_logits, mask_logits, top_k=15, out_hw=(24, 32), chunk=1,
        upsample_dtype="float32", num_classes=k,
    )
    out_chunk_big = instances_from_outputs(
        class_logits, mask_logits, top_k=15, out_hw=(24, 32), chunk=64,
        upsample_dtype="float32", num_classes=k,
    )
    assert len(out_chunk1) == len(out_chunk_big)
    for a, b in zip(out_chunk1, out_chunk_big):
        assert a.query_idx == b.query_idx
        assert a.cls == b.cls
        assert a.score == pytest.approx(b.score)
        assert torch.equal(a.mask, b.mask)


def test_num_classes_mismatch_raises():
    class_logits = torch.zeros(2, 4)  # 3 Klassen + No-Object
    mask_logits = torch.zeros(2, 4, 4)
    with pytest.raises(ValueError):
        instances_from_outputs(
            class_logits, mask_logits, top_k=1, out_hw=(4, 4), chunk=4,
            upsample_dtype="float32", num_classes=5,
        )


# ---------------------------------------------------------------------------
# merge_to_phakir_png — Verschmelzungsregel
# ---------------------------------------------------------------------------


def _inst(score, cls, query_idx, mask):
    return Instance(score=score, cls=cls, query_idx=query_idx, mask=torch.as_tensor(mask, dtype=torch.bool))


def test_merge_higher_score_wins_pixel():
    m1 = np.zeros((4, 4), dtype=bool)
    m1[0:2, 0:2] = True
    m2 = np.zeros((4, 4), dtype=bool)
    m2[0:2, 0:2] = True  # komplett ueberlappend mit m1

    low = _inst(0.3, cls=0, query_idx=5, mask=m1)
    high = _inst(0.9, cls=1, query_idx=1, mask=m2)
    palette = {0: (60, 50), 1: (89, 134)}

    canvas = merge_to_phakir_png([low, high], out_hw=(4, 4), palette=palette)
    assert tuple(canvas[0, 0, :2]) == (89, 134)  # high (Score 0.9) gewinnt


def test_merge_tie_break_smaller_query_index_wins():
    """On equal scores the instance with the smaller query index wins, regardless of input order."""
    m = np.ones((2, 2), dtype=bool)
    inst_query5 = _inst(0.5, cls=0, query_idx=5, mask=m)
    inst_query1 = _inst(0.5, cls=1, query_idx=1, mask=m)
    palette = {0: (60, 50), 1: (89, 134)}

    # Eingabereihenfolge: query5 VOR query1 -> darf das Ergebnis NICHT
    # bestimmen.
    canvas_a = merge_to_phakir_png([inst_query5, inst_query1], out_hw=(2, 2), palette=palette)
    canvas_b = merge_to_phakir_png([inst_query1, inst_query5], out_hw=(2, 2), palette=palette)
    assert np.array_equal(canvas_a, canvas_b)
    assert tuple(canvas_a[0, 0, :2]) == (89, 134)  # query_idx=1 gewinnt


def test_merge_only_unoccupied_pixels_painted_second_instance():
    m1 = np.zeros((1, 4), dtype=bool)
    m1[0, 0:3] = True
    m2 = np.zeros((1, 4), dtype=bool)
    m2[0, 1:4] = True  # ueberlappt m1 in Spalte 1-2

    high = _inst(0.9, cls=0, query_idx=0, mask=m1)
    low = _inst(0.1, cls=1, query_idx=1, mask=m2)
    palette = {0: (60, 50), 1: (89, 134)}

    canvas = merge_to_phakir_png([high, low], out_hw=(1, 4), palette=palette)
    assert tuple(canvas[0, 0, :2]) == (60, 50)
    assert tuple(canvas[0, 1, :2]) == (60, 50)
    assert tuple(canvas[0, 2, :2]) == (60, 50)
    assert tuple(canvas[0, 3, :2]) == (89, 134)  # einziges unbelegtes Pixel von low


def test_merge_b_ids_1_to_n_per_class():
    palette = {0: (60, 50)}
    m_a = np.zeros((4, 4), dtype=bool)
    m_a[0, 0] = True
    m_b = np.zeros((4, 4), dtype=bool)
    m_b[1, 1] = True
    m_c = np.zeros((4, 4), dtype=bool)
    m_c[2, 2] = True

    insts = [
        _inst(0.9, cls=0, query_idx=0, mask=m_a),
        _inst(0.8, cls=0, query_idx=1, mask=m_b),
        _inst(0.7, cls=0, query_idx=2, mask=m_c),
    ]
    canvas = merge_to_phakir_png(insts, out_hw=(4, 4), palette=palette)
    b_ids = sorted(int(canvas[y, x, 2]) for y, x in [(0, 0), (1, 1), (2, 2)])
    assert b_ids == [1, 2, 3]


def test_merge_instance_fully_occluded_gets_no_b_id():
    palette = {0: (60, 50)}
    m_full = np.ones((2, 2), dtype=bool)
    m_occluded = np.ones((2, 2), dtype=bool)  # identische Flaeche, niedrigerer Score

    winner = _inst(0.9, cls=0, query_idx=0, mask=m_full)
    loser = _inst(0.1, cls=0, query_idx=1, mask=m_occluded)
    canvas = merge_to_phakir_png([winner, loser], out_hw=(2, 2), palette=palette)
    # Nur EINE Instanz bekam Pixel -> Zaehler steht bei 1, nicht 2.
    assert canvas[0, 0, 2] == 1
    assert np.all(canvas[:, :, 2] == 1)


def test_merge_unknown_class_raises():
    m = np.ones((2, 2), dtype=bool)
    inst = _inst(0.5, cls=99, query_idx=0, mask=m)
    with pytest.raises(ValueError):
        merge_to_phakir_png([inst], out_hw=(2, 2), palette={0: (60, 50)})


# ---------------------------------------------------------------------------
# PNG-Round-Trip
# ---------------------------------------------------------------------------


def test_png_round_trip_identical_bytes_after_write_read(tmp_path):
    rng = np.random.default_rng(20260909)
    rgb = np.zeros((16, 20, 3), dtype=np.uint8)
    rgb[..., 0] = rng.integers(0, 256, size=(16, 20))
    rgb[..., 1] = rng.integers(0, 256, size=(16, 20))
    rgb[..., 2] = rng.integers(0, 256, size=(16, 20))

    path = tmp_path / "roundtrip.png"
    write_png(str(path), rgb)
    read_back = read_png(str(path))
    assert np.array_equal(rgb, read_back)


# ---------------------------------------------------------------------------
# filter_by_score — eval.merge_score_min
# ---------------------------------------------------------------------------


def test_filter_by_score_none_returns_same_object():
    m = np.zeros((2, 2), dtype=bool)
    insts = [_inst(0.01, cls=0, query_idx=0, mask=m), _inst(0.9, cls=1, query_idx=1, mask=m)]
    assert filter_by_score(insts, None) is insts  # registrierte B.1-Regel: unveraendert


def test_filter_by_score_keeps_only_at_or_above_threshold():
    m = np.zeros((2, 2), dtype=bool)
    insts = [
        _inst(0.01, cls=0, query_idx=0, mask=m),
        _inst(0.5, cls=1, query_idx=1, mask=m),
        _inst(0.9, cls=2, query_idx=2, mask=m),
    ]
    kept = filter_by_score(insts, 0.5)
    assert [i.query_idx for i in kept] == [1, 2]  # >= Schwelle, Reihenfolge erhalten
    assert [i.query_idx for i in filter_by_score(insts, 0.0)] == [0, 1, 2]
    assert filter_by_score(insts, 1.0) == []
