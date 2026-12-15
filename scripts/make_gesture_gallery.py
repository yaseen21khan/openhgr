"""
Draw a reference sheet of the bundled gestures (G01-G30) as hand-landmark
skeletons, from a demonstration video in which the gestures are performed in
order G01..G30 and each one is preceded by a black title card.

Only landmark skeletons are drawn: no image of the performer is stored.
For each gesture one representative frame is drawn: the medoid (most typical
pose) of the frames in the middle half of the gesture, in which both hands
are visible. Each hand is centred in its own half of the panel; both hands of
a panel share one scale. Bones are coloured by finger.

Usage:
    pip install matplotlib
    python scripts/make_gesture_gallery.py demo.mp4 docs/gesture_gallery.png
"""
import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
from matplotlib.lines import Line2D
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

from openhgr import ensure_hand_landmarker_model

PALM = [(0, 1), (0, 5), (5, 9), (9, 13), (13, 17), (0, 17)]
FINGERS = {
    "Thumb":  [(1, 2), (2, 3), (3, 4)],
    "Index":  [(5, 6), (6, 7), (7, 8)],
    "Middle": [(9, 10), (10, 11), (11, 12)],
    "Ring":   [(13, 14), (14, 15), (15, 16)],
    "Little": [(17, 18), (18, 19), (19, 20)],
}
FINGER_COLORS = {
    "Thumb": "#d1495b", "Index": "#edae49", "Middle": "#00798c",
    "Ring": "#30638e", "Little": "#7b4b94",
}
PALM_COLOR = "#4a4a4a"


def collect(video):
    """Return {segment_number: [(21,2) array of image-left hand, (21,2) image-right hand], ...}."""
    opts = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ensure_hand_landmarker_model())),
        running_mode=RunningMode.VIDEO, num_hands=2,
    )
    det = HandLandmarker.create_from_options(opts)
    cap = cv2.VideoCapture(str(video))
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    seg, in_card, t, out = 0, False, 0, {}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t += 40
        is_card = (cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) < 15).mean() > 0.9
        if is_card and not in_card:
            seg += 1
        in_card = is_card
        if is_card:
            continue
        rgb = np.ascontiguousarray(frame[:, :, ::-1])
        res = det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), t)
        hands = [np.array([[p.x * w, p.y * h] for p in lms]) for lms in res.hand_landmarks]
        if len(hands) == 2:
            hands.sort(key=lambda p: p[:, 0].mean())        # image-left hand first
            out.setdefault(max(seg, 1), []).append(hands)
    det.close()
    return out


def _normalise(p):
    p = p - p[0]
    return p / (np.linalg.norm(p[9]) + 1e-9)            # wrist -> middle-finger base = 1


def representative(frames):
    """Medoid of the middle half of the frames, in hand-normalised coordinates."""
    n = len(frames)
    mid = frames[n // 4: max(n // 4 + 1, 3 * n // 4)]
    feats = np.array([np.concatenate([_normalise(a).ravel(), _normalise(b).ravel()]) for a, b in mid])
    d = np.linalg.norm(feats[:, None] - feats[None], axis=-1).sum(1)
    return mid[int(d.argmin())]


def draw_hand(ax, p, ms):
    for a, b in PALM:
        ax.plot(p[[a, b], 0], p[[a, b], 1], color=PALM_COLOR, lw=1.1, solid_capstyle="round", zorder=2)
    for name, bones in FINGERS.items():
        for a, b in bones:
            ax.plot(p[[a, b], 0], p[[a, b], 1], color=FINGER_COLORS[name], lw=1.6,
                    solid_capstyle="round", zorder=3)
    ax.scatter(p[:, 0], p[:, 1], s=ms, c="white", edgecolors="#222222", linewidths=0.4, zorder=4)


def draw(segments, out_path, n=30, cols=6):
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.25, rows * 0.82 + 0.35))
    for i, ax in enumerate(axes.flat):
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#bfbfbf"); s.set_linewidth(0.6)
        ax.set_facecolor("#fafafa")
        if i >= n:
            ax.axis("off")
            continue
        ax.set_title(f"G{i + 1:02d}", fontsize=8, fontweight="bold", pad=2.5)
        frames = segments.get(i + 1, [])
        if not frames:
            continue
        left, right = representative(frames)
        # each hand centred in its own unit cell, shared scale
        scale = max(np.ptp(left, 0).max(), np.ptp(right, 0).max())
        for k, p in enumerate((left, right)):
            c = (p.max(0) + p.min(0)) / 2
            q = (p - c) / scale * 0.82
            q[:, 0] += 0.5 + k            # cells centred at x = 0.5 and 1.5
            q[:, 1] += 0.5
            draw_hand(ax, q, ms=3)
        ax.axvline(1.0, color="#e2e2e2", lw=0.5, zorder=1)
        ax.set_xlim(0, 2); ax.set_ylim(1, 0)                  # image y axis points down
        ax.set_aspect("equal", adjustable="box")
    handles = [Line2D([], [], color=c, lw=2, label=f) for f, c in FINGER_COLORS.items()]
    handles.append(Line2D([], [], color=PALM_COLOR, lw=1.2, label="Palm"))
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=7,
               handlelength=1.6, columnspacing=1.4, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(pad=0.3, h_pad=0.5, w_pad=0.25, rect=(0, 0.04, 1, 1))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    for ext in (".png", ".pdf"):
        fig.savefig(Path(out_path).with_suffix(ext), dpi=300, bbox_inches="tight")
    print("saved", Path(out_path).with_suffix(".png"), "and .pdf")


def main():
    ap = argparse.ArgumentParser(description="Draw the gesture reference sheet.")
    ap.add_argument("video")
    ap.add_argument("out", nargs="?", default="docs/gesture_gallery.png")
    args = ap.parse_args()
    segments = collect(args.video)
    print("segments with two-hand frames:", len(segments))
    draw(segments, args.out)


if __name__ == "__main__":
    main()
