"""
OpenHGR desktop demo (also distributed as a stand-alone executable).

  1. A Tkinter checklist lets the user pick which gestures to enable.
  2. A webcam window shows the recognised gesture and its confidence.
  3. ESC (or closing the window) quits.

Usage:  openhgr-demo [--camera INDEX]
"""
from __future__ import annotations

import argparse
import sys
import tkinter as tk
from tkinter import messagebox

import cv2

from openhgr import GestureRecognizer, load_all_labels

APP_TITLE = "OpenHGR"


def _error(message: str) -> None:
    """Show an error both on the console and in a dialog (the executable has no console)."""
    print("ERROR:", message, file=sys.stderr)
    root = tk.Tk()
    root.withdraw()
    messagebox.showerror(APP_TITLE, message)
    root.destroy()


def pick_gestures() -> list[str] | None:
    """Tkinter checklist. Returns the chosen gesture names, or None if cancelled."""
    all_labels = load_all_labels()

    root = tk.Tk()
    root.title(f"{APP_TITLE} - select gestures")
    root.geometry("360x560")

    selected: list[str] = []
    vars_by_name: dict[str, tk.BooleanVar] = {}

    def set_all(value: bool) -> None:
        for v in vars_by_name.values():
            v.set(value)

    def on_start() -> None:
        chosen = [name for name, v in vars_by_name.items() if v.get()]
        if not chosen:
            messagebox.showwarning(APP_TITLE, "Select at least one gesture.")
            return
        selected.extend(chosen)
        root.destroy()

    # Pack the bottom widgets FIRST so the expanding list cannot push them off-screen.
    tk.Button(
        root, text="Start Live Recognition", command=on_start, bg="#2e7d32", fg="white"
    ).pack(side="bottom", fill="x", padx=10, pady=10)
    buttons = tk.Frame(root)
    buttons.pack(side="bottom", fill="x", padx=10)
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

    root.mainloop()
    return selected or None


def run_live_recognition(gestures: list[str], camera: int = 0) -> None:
    print("Loading model and starting camera... (the first run downloads the")
    print("MediaPipe hand-landmark model, about 8 MB, once)")
    try:
        recognizer = GestureRecognizer(gestures=gestures)
    except Exception as exc:  # e.g. no internet on first run
        _error(f"Could not start the recognizer:\n{exc}")
        return
    print("Active gestures:", recognizer.active_gestures)

    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        recognizer.close()
        _error(f"Could not open webcam {camera}.")
        return

    window_name = f"{APP_TITLE} live recognition - ESC to quit"
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            label, confidence = recognizer.predict(frame)
            text = f"{label} ({confidence:.0%})" if label else "No gesture detected"
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 60), (30, 30, 30), -1)
            cv2.putText(frame, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow(window_name, frame)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC
                break
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break  # window closed
    finally:
        cap.release()
        cv2.destroyAllWindows()
        recognizer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenHGR live gesture-recognition demo")
    parser.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    args, _ = parser.parse_known_args()

    gestures = pick_gestures()
    if gestures is None:
        print("No gestures selected, exiting.")
        return
    run_live_recognition(gestures, args.camera)


if __name__ == "__main__":
    main()
