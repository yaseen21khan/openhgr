"""
Build a single-file executable of the OpenHGR demo for the CURRENT operating
system. PyInstaller does not cross-compile; the GitHub Actions workflow
(.github/workflows/release.yml) runs this on Windows, macOS and Linux.

The MediaPipe hand-landmark model is downloaded first and bundled, so the
executable works offline.

Usage:
    pip install -e ".[build]"
    python scripts/build_exe.py
"""
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUTPUT_NAME = {
    "Windows": "OpenHGR_Demo.exe",
    "Darwin": "OpenHGR_Demo_macos",
    "Linux": "OpenHGR_Demo_linux",
}[platform.system()]


def main():
    from openhgr.recognizer import HAND_LANDMARKER_FILENAME, MODELS_DIR, ensure_hand_landmarker_model

    bundled = MODELS_DIR / HAND_LANDMARKER_FILENAME
    if not bundled.exists():
        shutil.copy(ensure_hand_landmarker_model(), bundled)

    sep = ";" if platform.system() == "Windows" else ":"
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--onefile", "--windowed", "--noconfirm",
        "--name", OUTPUT_NAME.rsplit(".", 1)[0] if OUTPUT_NAME.endswith(".exe") else OUTPUT_NAME,
        "--add-data", f"{ROOT / 'openhgr' / 'models'}{sep}openhgr/models",
        "--collect-data", "mediapipe",
        "--collect-binaries", "mediapipe",
        "--hidden-import", "mediapipe",
        str(ROOT / "openhgr_app" / "live_demo.py"),
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=ROOT)
    print(f"\nDone. Executable: dist/{OUTPUT_NAME}")


if __name__ == "__main__":
    main()
