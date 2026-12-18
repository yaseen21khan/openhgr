"""
OpenHGR desktop demo (also distributed as a stand-alone executable).

  1. A Tkinter checklist lets the user pick which gestures to enable and the
     camera to use. Enter starts, Escape cancels.
  2. A webcam window shows the recognised gesture and its confidence.
  3. ESC (or closing the window) quits.

Usage:  openhgr-demo [--camera INDEX_OR_VIDEO_FILE]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import tkinter as tk
from tkinter import messagebox

# Windows Media Foundation: hardware transforms make some webcams very slow to
# open or stop them delivering frames. Must be set before cv2 is imported.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2  # noqa: E402

from openhgr import GestureRecognizer, load_all_labels  # noqa: E402

APP_TITLE = "OpenHGR"
FIRST_FRAME_TIMEOUT_S = 6.0
BLACK_LEVEL = 3.0          # mean pixel value below which a frame counts as black

CAMERA_HELP = (
    "Check that:\n"
    " - no other program (Teams, Zoom, WhatsApp, the Camera app...) is using the camera,\n"
    " - the camera's privacy shutter or keyboard camera switch is open,\n"
    " - Windows Settings > Privacy & security > Camera allows desktop apps,\n"
    " - the camera works in the Windows Camera app.\n"
    "If you have several cameras, choose another camera number."
)


def _error(message: str) -> None:
    """Show an error both on the console and in a dialog (the executable has no console)."""
    print("ERROR:", message, file=sys.stderr)
    root = tk.Tk()
    root.withdraw()
    messagebox.showerror(APP_TITLE, message)
    root.destroy()


def pick_gestures(default_camera: int = 0) -> tuple[list[str], int] | None:
    """Tkinter checklist. Returns (chosen gesture names, camera index), or None if cancelled."""
    all_labels = load_all_labels()

    root = tk.Tk()
    root.title(f"{APP_TITLE} - select gestures")
    root.geometry("360x600")

    result: dict = {}
    vars_by_name: dict[str, tk.BooleanVar] = {}

    def set_all(value: bool) -> None:
        for v in vars_by_name.values():
            v.set(value)

    def on_start(_event=None) -> None:
        chosen = [name for name, v in vars_by_name.items() if v.get()]
        if not chosen:
            messagebox.showwarning(APP_TITLE, "Select at least one gesture.")
            return
        try:
            cam = int(camera_var.get())
        except (tk.TclError, ValueError):
            messagebox.showwarning(APP_TITLE, "The camera number must be 0, 1, 2, ...")
            return
        result["gestures"], result["camera"] = chosen, cam
        root.destroy()

    # Pack the bottom widgets FIRST so the expanding list cannot push them off-screen.
    tk.Button(
        root, text="Start Live Recognition  (Enter)", command=on_start, bg="#2e7d32", fg="white"
    ).pack(side="bottom", fill="x", padx=10, pady=10)
    cam_row = tk.Frame(root)
    cam_row.pack(side="bottom", fill="x", padx=10)
    tk.Label(cam_row, text="Camera number:").pack(side="left")
    camera_var = tk.StringVar(value=str(default_camera))
    tk.Spinbox(cam_row, from_=0, to=9, width=4, textvariable=camera_var).pack(side="left", padx=6)
    buttons = tk.Frame(root)
    buttons.pack(side="bottom", fill="x", padx=10, pady=(0, 6))
    tk.Button(buttons, text="Select all", command=lambda: set_all(True)).pack(side="left")
    tk.Button(buttons, text="Clear all", command=lambda: set_all(False)).pack(side="left", padx=6)

    tk.Label(
        root, text="Select the gestures to enable:", font=("Segoe UI", 11, "bold")
    ).pack(side="top", pady=(10, 4))

    canvas = tk.Canvas(root, borderwidth=0)
    frame = tk.Frame(canvas)
    scrollbar = tk.Scrollbar(root, orient="vertical", command=canvas.yview)
    canvas.configure(yscrollcommand=scrollbar.set)
    scrollbar.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True, padx=10)
    canvas.create_window((0, 0), window=frame, anchor="nw")
    frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))

    for label in sorted(all_labels, key=lambda g: g.name):
        var = tk.BooleanVar(value=True)
        tk.Checkbutton(frame, text=label.name, variable=var, anchor="w").pack(
            fill="x", anchor="w"
        )
        vars_by_name[label.name] = var

    root.bind("<Return>", on_start)
    root.bind("<KP_Enter>", on_start)
    root.bind("<Escape>", lambda e: root.destroy())
    root.mainloop()
    if not result:
        return None
    return result["gestures"], result["camera"]


def _first_frame(cap: cv2.VideoCapture, timeout_s: float):
    """Read until the first frame arrives (webcams often need a moment to warm up)."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        ok, frame = cap.read()
        if ok and frame is not None:
            return frame
        time.sleep(0.05)
    return None


def open_camera(source: int | str):
    """Open a webcam (trying the other Windows backend if needed) or a video file.

    Returns (capture, first_frame), or (None, None) if no frame could be read.
    """
    if isinstance(source, str):  # video file, useful for testing
        cap = cv2.VideoCapture(source)
        frame = _first_frame(cap, 2.0) if cap.isOpened() else None
        return (cap, frame) if frame is not None else (None, None)

    # (backend, FOURCC, width, height). Many webcams crop 640x480 from the centre of
    # the sensor (a zoomed-in picture), so ask for a wide mode. Under DirectShow some
    # webcams stream 1280x720 at about 1 fps but 1920x1080 MJPG at full speed; large
    # frames are scaled down for display.
    modes = [(cv2.CAP_ANY, None, 1280, 720)]
    if sys.platform == "win32":
        modes = [(cv2.CAP_MSMF, None, 1280, 720), (cv2.CAP_DSHOW, "MJPG", 1920, 1080)]
    for api, fourcc, width, height in modes:
        cap = cv2.VideoCapture(source, api)
        if not cap.isOpened():
            cap.release()
            continue
        if fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        frame = _first_frame(cap, FIRST_FRAME_TIMEOUT_S)
        if frame is not None:
            print(f"Camera {source} opened with backend {cap.getBackendName()} "
                  f"at {frame.shape[1]}x{frame.shape[0]}")
            return cap, frame
        cap.release()
    return None, None


def run_live_recognition(gestures: list[str], camera: int | str = 0) -> None:
    print("Loading model and starting camera... (the first run downloads the")
    print("MediaPipe hand-landmark model, about 8 MB, once)")
    try:
        recognizer = GestureRecognizer(gestures=gestures)
    except Exception as exc:  # e.g. no internet on first run
        _error(f"Could not start the recognizer:\n{exc}")
        return
    print("Active gestures:", recognizer.active_gestures)

    cap, frame = open_camera(camera)
    if cap is None:
        recognizer.close()
        _error(f"Camera {camera} opened no picture: it sent no images.\n\n{CAMERA_HELP}")
        return

    window_name = f"{APP_TITLE} live recognition - ESC to quit"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    black_since = None
    try:
        while True:
            label, confidence = recognizer.predict(frame)
            text = f"{label} ({confidence:.0%})" if label else "No gesture detected"
            if frame.mean() < BLACK_LEVEL:
                black_since = black_since or time.monotonic()
            else:
                black_since = None
            if black_since and time.monotonic() - black_since > 2.0:
                text = "Camera image is black: privacy shutter closed or camera in use?"
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 60), (30, 30, 30), -1)
            cv2.putText(frame, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            if frame.shape[1] > 1280:  # keep the window on screen for 1080p cameras
                scale = 1280 / frame.shape[1]
                frame = cv2.resize(frame, (1280, int(frame.shape[0] * scale)))
            cv2.imshow(window_name, frame)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC
                break
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break  # window closed
            ok, frame = cap.read()
            if not ok or frame is None:
                frame = _first_frame(cap, 3.0)  # tolerate a short hiccup
                if frame is None:
                    _error(f"Camera {camera} stopped sending images.\n\n{CAMERA_HELP}")
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        recognizer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenHGR live gesture-recognition demo")
    parser.add_argument("--camera", default="0",
                        help="webcam number (default 0) or a video file to test with")
    args, _ = parser.parse_known_args()
    source: int | str = int(args.camera) if args.camera.isdigit() else args.camera

    picked = pick_gestures(source if isinstance(source, int) else 0)
    if picked is None:
        print("No gestures selected, exiting.")
        return
    gestures, camera = picked
    run_live_recognition(gestures, source if isinstance(source, str) else camera)


if __name__ == "__main__":
    main()
