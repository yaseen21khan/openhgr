"""Unit tests for label handling, subset masking, aliases and smoothing.

The recogniser tests need the MediaPipe hand-landmark model; it is downloaded
once into the per-user cache on the first run.
"""
import csv

import numpy as np
import pytest

from openhgr import GestureRecognizer, load_all_labels, resolve_gesture_subset

LABELS = load_all_labels()
BLANK = np.zeros((480, 640, 3), np.uint8)


# ---------------------------------------------------------------- labels
def test_default_table_has_30_ordered_labels():
    assert len(LABELS) == 30
    assert [g.class_index for g in LABELS] == list(range(30))
    assert LABELS[26].name == "G06"
    assert sorted(g.name for g in LABELS) == [f"G{i:02d}" for i in range(1, 31)]


def test_none_selects_all():
    assert len(resolve_gesture_subset(None, LABELS)) == 30


def test_names_are_case_and_whitespace_insensitive():
    sub = resolve_gesture_subset(["g06", "  G07 ", "g11"], LABELS)
    assert [g.class_index for g in sub] == [26, 27, 2]


def test_unknown_name_is_rejected_and_listed():
    with pytest.raises(ValueError, match="'fly'"):
        resolve_gesture_subset(["G06", "fly"], LABELS)


def test_empty_subset_is_rejected():
    with pytest.raises(ValueError):
        resolve_gesture_subset([], LABELS)


def _write_table(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["class_index", "gesture_name", "original_id"])
        w.writerows(rows)
    return path


def test_label_table_with_gap_is_rejected(tmp_path):
    p = _write_table(tmp_path / "bad.csv", [[0, "a", 1], [2, "b", 2]])
    with pytest.raises(ValueError, match="no gaps"):
        load_all_labels(p)


def test_label_table_with_duplicate_names_is_rejected(tmp_path):
    p = _write_table(tmp_path / "dup.csv", [[0, "a", 1], [1, "A", 2]])
    with pytest.raises(ValueError, match="duplicate"):
        load_all_labels(p)


# ---------------------------------------------------------------- recogniser
@pytest.fixture(scope="module")
def gr():
    r = GestureRecognizer(
        gestures=["G06", "G07", "G11"],
        label_aliases={"g06": "start", "G07": "stop"},
    )
    yield r
    r.close()


def test_aliases_change_returned_names(gr):
    assert gr.active_gestures == ["start", "stop", "G11"]
    assert gr.all_gestures[26] == "start" and len(gr.all_gestures) == 30


def test_unknown_alias_key_is_rejected():
    with pytest.raises(ValueError, match="fly"):
        GestureRecognizer(label_aliases={"fly": "x"})


def test_clashing_aliases_are_rejected():
    with pytest.raises(ValueError, match="same name"):
        GestureRecognizer(label_aliases={"G06": "go", "G07": "go"})


def test_missing_model_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        GestureRecognizer(onnx_model_path=tmp_path / "nope.onnx")


def test_label_table_must_match_model_outputs(tmp_path):
    p = _write_table(tmp_path / "short.csv", [[0, "a", 1], [1, "b", 2]])
    with pytest.raises(ValueError, match="outputs"):
        GestureRecognizer(labels_path=p)


def test_custom_label_table_renames_and_selects(tmp_path):
    rows = [[g.class_index, "start" if g.name == "G06" else g.name, g.original_id] for g in LABELS]
    p = _write_table(tmp_path / "my_labels.csv", rows)
    r = GestureRecognizer(gestures=["start"], labels_path=p)
    assert r.active_gestures == ["start"]
    r.close()


def test_blank_frame_gives_no_prediction(gr):
    assert gr.predict(BLANK) == (None, 0.0)


def test_non_contiguous_frame_is_accepted(gr):
    # Regression: a reversed-stride view used to crash MediaPipe.
    view = np.zeros((480, 640, 3), np.uint8)[:, ::-1, :]
    assert gr.predict(view) == (None, 0.0)


def test_masked_argmax_and_confidence():
    rng = np.random.default_rng(1)
    names_all = [g.name for g in LABELS]
    r = GestureRecognizer()
    for k in [1, 2, 3, 5, 10, 20, 30]:
        for _ in range(20):
            names = list(rng.choice(names_all, size=k, replace=False))
            idx = sorted(names_all.index(n) for n in names)
            r._active_labels = [LABELS[i] for i in idx]
            r._active_indices = np.array(idx)
            vec = (r._mean + r._scale * rng.standard_normal(126)).astype(np.float32)
            r._extract_landmarks = lambda _rgb, v=vec: v
            label, conf = r.predict(BLANK)
            p = r._session.run(None, {r._input_name: ((vec - r._mean) / r._scale).reshape(1, -1)})[0][0]
            expected = names_all[idx[int(np.argmax(p[idx]))]]
            assert label == expected
            assert conf == pytest.approx(p[idx].max() / (p[idx].sum() + 1e-9), abs=1e-5)
    r.close()


def test_consensus_label(gr):
    gr.reset()
    for lab in ["a", "b", "a"]:
        gr._label_window.append(lab)
    assert gr.consensus_label() == ("a", 2)
    gr.reset()
    assert gr.consensus_label() == (None, 0)
