"""Download versioned public inputs explicitly; only verified files are promoted."""

import argparse, hashlib, json, os, tempfile, urllib.request
from pathlib import Path
from app.audio import ROOT

FILES = {
    "speech": (
        "https://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip",
        "speech.zip",
        "49650f2341b26d886b46b3f4fb8fed59e30300b17550f1ee4a768b3106cf93a0",
    ),
    "thumb": (
        "https://storage.googleapis.com/mediapipe-tasks/gesture_recognizer/thumbs_up.jpg",
        "thumb.jpg",
        "2aee0e3a69ba5f0d3287597e61d265f4f3ac2a44ccec198dddd2639b0c8ef7ba",
    ),
    "libras": (
        "https://archive.ics.uci.edu/static/public/181/libras+movement.zip",
        "libras.zip",
        "486f22f63919002a991be4042d7c7489a56cbd5f40f2930a24f80744c93e7105",
    ),
    "amrita": (
        "https://data.mendeley.com/public-api/datasets/dtg9s785v8/files/e575af73-1d81-44ff-82ec-07786b5e5d19/file_downloaded",
        "amrita.zip",
        "663997e687fd0beccfe3102fa93864df1e18ac4109c74b4ee71de601eb135f53",
    ),
    "vision": (
        "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task",
        "gesture_recognizer.task",
        "97952348cf6a6a4915c2ea1496b4b37ebabc50cbbf80571435643c455f2b0482",
    ),
}


def fetch(key):
    url, name, sha = FILES[key]
    folder = ROOT / ("models" if key == "vision" else "data")
    folder.mkdir(exist_ok=True)
    dest = folder / name
    if dest.exists():
        with dest.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() == sha:
                return dest
        raise ValueError(f"Existing file failed checksum: {dest}")
    if key == "amrita":
        with urllib.request.urlopen(url, timeout=60) as r:
            url = json.load(r)["url"]
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
            tmp = Path(f.name)
            h = hashlib.sha256()
            with urllib.request.urlopen(url, timeout=90) as r:
                while chunk := r.read(1024 * 1024):
                    f.write(chunk)
                    h.update(chunk)
        if h.hexdigest() != sha:
            raise ValueError("Download checksum mismatch")
        os.replace(tmp, dest)
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)
    return dest


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("resources", choices=FILES, nargs="+")
    for k in a.parse_args().resources:
        print(fetch(k))
