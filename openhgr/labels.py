"""
Label loading and gesture-subset selection.

The classifier outputs one probability per class. `class_index` is the
position in that output vector and must match the order the model was trained
with (row order in the label table), NOT the "original_id" column, which is
only a bookkeeping ID from the original dataset.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

DEFAULT_LABELS_PATH = Path(__file__).parent / "models" / "labels_30.csv"


@dataclass(frozen=True)
class GestureLabel:
    class_index: int    # index into the classifier's output vector
    name: str           # gesture name, e.g. "G06"
    original_id: str    # original dataset id (not used for inference)


def load_all_labels(path: Path | str = DEFAULT_LABELS_PATH) -> list[GestureLabel]:
    """
    Load a label table, in model output order.

    The CSV needs the columns class_index, gesture_name and original_id.
    class_index values must be exactly 0..N-1 (one row per model output) and
    gesture names must be unique (case-insensitive); otherwise ValueError.
    """
    path = Path(path)
    labels: list[GestureLabel] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = {"class_index", "gesture_name", "original_id"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing column(s) {sorted(missing)}")
        for row in reader:
            labels.append(
                GestureLabel(
                    class_index=int(row["class_index"]),
                    name=row["gesture_name"].strip(),
                    original_id=row["original_id"].strip(),
                )
            )
    labels.sort(key=lambda g: g.class_index)

    if [g.class_index for g in labels] != list(range(len(labels))):
        raise ValueError(
            f"{path}: class_index values must be 0..{len(labels) - 1} with no gaps "
            "or duplicates (one row per classifier output)."
        )
    lowered = [g.name.lower() for g in labels]
    dupes = sorted({n for n in lowered if lowered.count(n) > 1})
    if dupes:
        raise ValueError(f"{path}: duplicate gesture name(s): {dupes}")
    return labels


def resolve_gesture_subset(
    gestures: list[str] | None,
    all_labels: list[GestureLabel] | None = None,
) -> list[GestureLabel]:
    """
    Resolve a list of gesture names (case- and whitespace-insensitive) to their
    GestureLabel entries, keeping the model's class_index.

    gestures=None selects all gestures. An empty list, or any name not in the
    label table, raises ValueError, so typos fail loudly instead of silently
    recognising the wrong gesture.
    """
    all_labels = all_labels or load_all_labels()
    if gestures is None:
        return all_labels
    if len(gestures) == 0:
        raise ValueError("gestures must contain at least one name (or be None for all).")

    by_lower_name = {g.name.lower(): g for g in all_labels}
    resolved: list[GestureLabel] = []
    unknown: list[str] = []
    for name in gestures:
        match = by_lower_name.get(name.strip().lower())
        if match is None:
            unknown.append(name)
        elif match not in resolved:
            resolved.append(match)

    if unknown:
        valid = ", ".join(g.name for g in all_labels)
        raise ValueError(
            f"Unknown gesture name(s): {unknown}. Valid gesture names are: {valid}"
        )
    return resolved
