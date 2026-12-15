# OpenHGR

[![PyPI](https://img.shields.io/pypi/v/openhgr.svg)](https://pypi.org/project/openhgr/) [![Tests](https://github.com/yaseen21khan/openhgr/actions/workflows/tests.yml/badge.svg)](https://github.com/yaseen21khan/openhgr/actions/workflows/tests.yml) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25236023.svg)](https://doi.org/10.5281/zenodo.25236023) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**A flexible, cross-platform framework for dual-hand gesture recognition, with
run-time configurable command vocabularies.**

OpenHGR recognises two-handed hand gestures from an ordinary webcam or video.
Your application chooses which gestures are active (any subset, from one to
all) and what they are called, without retraining the model. Use it for
touch-free control of robots, vehicles, assistive interfaces, presentations,
AR/VR scenes, or anything else that needs a small set of hand commands.

- **Pick the gestures you need** at start-up; the others can never be returned.
- **Rename them** to your own command names (`"G06"` -> `"start"`), or load your own label table.
- **Light inference stack:** MediaPipe Tasks + ONNX Runtime + NumPy + OpenCV. No TensorFlow, no scikit-learn, no pickled objects.
- **Bring your own model:** any 126-feature ONNX classifier with its scaler and label table.
- **No Python needed** for the demo: stand-alone executables for Windows, macOS and Linux.

The bundled model recognises 30 two-handed gestures with neutral names,
**G01 to G30**. Give them your own names with `label_aliases` or a label
table. The gesture key below shows what each one looks like (hand-landmark
skeletons; faint to solid shows the motion):

![Gesture key G01-G30](docs/gesture_gallery.png)

The model was trained on a dataset that is described in a separate
publication and is not included in this repository. G01-G30 follow that
dataset's gesture numbering.

## Install

```bash
pip install openhgr
```

Python 3.10 to 3.12 on Windows, macOS or Linux. On Linux, MediaPipe also needs
the OpenGL ES/EGL system libraries (Debian/Ubuntu:
`sudo apt-get install libgles2 libegl1 libgl1`). On first use, OpenHGR downloads
the MediaPipe hand-landmark model (about 8 MB) once into a per-user cache
folder (`%LOCALAPPDATA%\openhgr`, `~/Library/Caches/openhgr` or
`~/.cache/openhgr`; override with the `OPENHGR_CACHE_DIR` environment variable).

## Use it as a library

```python
import cv2
from openhgr import GestureRecognizer

with GestureRecognizer(
        gestures=["G13", "G14", "G15", "G16"],                 # active subset
        label_aliases={"G13": "forward", "G14": "back",        # your names
                       "G15": "left", "G16": "right"},
        smoothing_window=15) as gr:
    print(gr.active_gestures)          # ['forward', 'back', 'left', 'right']
    cap = cv2.VideoCapture(0)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        label, confidence = gr.push_frame(frame)    # per-frame result
        command, votes = gr.consensus_label()        # majority over the last 15
        if command is not None and votes >= 10 and confidence >= 0.9:
            print(command)                           # act on the command here
    cap.release()
```

| Option | Meaning |
|---|---|
| `gestures=[...]` | Active gestures, by name (`"G06"`, case-insensitive). `None` = all. Unknown names raise `ValueError`. |
| `label_aliases={...}` | Map gesture names to the names your application receives. |
| `labels_path="my_labels.csv"` | Your own label table (`class_index,gesture_name,original_id`, one row per model output, in output order). |
| `onnx_model_path`, `scaler_path` | Your own 126-feature classifier and its standardisation (`{"mean": [...], "scale": [...]}`). |
| `hand_landmarker_path` | Use a local copy of `hand_landmarker.task` (offline use). |
| `smoothing_window` | Number of recent predictions used by `consensus_label()` (default 15). |

`predict(frame)` returns `(label, confidence)` or `(None, 0.0)` when both
hands are not visible. The confidence is the probability of the best active
gesture divided by the total probability of the active gestures.

**Important:** OpenHGR always maps a two-handed pose to one of the *active*
gestures, even when the user performs a gesture outside the subset. Combine
`consensus_label()` with a confidence threshold, as in the example above.

## Use the desktop demo

```bash
openhgr-demo                # or: openhgr-demo --camera 1
```

Or, without Python, download the executable for your system from the
[latest release](../../releases/latest) (or run `openhgr-download-demo`). Tick
the gestures you want, press **Start Live Recognition**, and a webcam window
shows the recognised gesture. ESC quits. The executables are unsigned, so your
operating system may ask for confirmation the first time.

## Train or convert your own model

OpenHGR expects a classifier that takes the 126-value vector
`[left hand 21 x (x, y, z), right hand 21 x (x, y, z)]` (MediaPipe normalised
image coordinates), standardised with your scaler, and outputs one
probability per class.

- Keras MLP without TensorFlow: `python scripts/hdf5_to_onnx.py model.hdf5 model.onnx`
- Any Keras model with TensorFlow: `pip install "openhgr[convert]"` then
  `python scripts/convert_to_onnx.py --hdf5 model.hdf5 --out model.onnx`

## Development

```bash
pip install -e ".[test]"
pytest
```

```
openhgr/            library: GestureRecognizer, label handling, bundled model
openhgr_app/        desktop demo (openhgr-demo, built into the executables)
scripts/            model conversion, executable build, gesture-key figure
docs/               gesture key (docs/gesture_gallery.png)
tests/              unit tests
.github/workflows/  tests on every push; release (executables + PyPI) on version tags
```

Releasing: `git tag v0.1.0 && git push origin v0.1.0`. The release workflow
builds the executables, creates the GitHub Release and publishes to PyPI.

## Citation

If you use OpenHGR (the code, the bundled model or the executables), please
cite the software paper:

> Y. Khan, S. Jamil, O.-J. Kwon, J. Kim, "OpenHGR: A Flexible and Cross-Platform
> Framework for Dual-Hand Gesture Recognition", *SoftwareX* (under review), 2026.

Software archive (v0.1.0): https://doi.org/10.5281/zenodo.25236023

Machine-readable citation data is in [CITATION.cff](CITATION.cff); GitHub shows
it as "Cite this repository".

## License

MIT (see [LICENSE](LICENSE)), copyright (c) 2026 Yaseen Khan. This covers the
code and the trained model weights. You may use, modify and redistribute them,
including commercially, as long as the copyright and licence notice are kept.
We kindly ask that you cite the paper above when OpenHGR contributes to
published work.
