"""配布重みをSDKとは独立に識別し、確認したGCS世代とSHAへ固定する。"""

import hashlib
import urllib.request
from pathlib import Path

from scene_io import require
from scene_output import staged_outputs

MODELS = {
    "pose": {
        "file": "pose-full-4eaa5eb7.task",
        "url": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task?generation=1682642787774579",
        "sha256": "4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad",
        "bytes": 9398198,
        "generation": "1682642787774579",
        "license": "Apache-2.0",
        "card": "https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Full/blob/main/Model%20Card%20BlazePose%20GHUM%203D.pdf",
        "cardSha256": "e982460cedece5ad9a46aa8f13523328e9ab95d7d5b2b8c99b33f13f6a79ca86",
    },
    "hand": {
        "file": "hand-full-fbc2a300.task",
        "url": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task?generation=1682480005356399",
        "sha256": "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
        "bytes": 7819105,
        "generation": "1682480005356399",
        "license": "Apache-2.0",
        "card": "https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/blob/main/Model%20Card%20Hand%20Tracking%20%28Lite_Full%29%20with%20Fairness%20Oct%202021.pdf",
        "cardSha256": "43127ff8a92e22717f0d8c30dab3efef4641a29cbf50b15ae3de001be94ab76b",
    },
}
DEFAULT_DIR = Path.home() / ".cache/cpu-render/mediapipe"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def models(folder=DEFAULT_DIR, *, download=False):
    result = {}
    for name, spec in MODELS.items():
        path = Path(folder) / spec["file"]
        if download and not path.exists():
            with urllib.request.urlopen(spec["url"], timeout=60) as response:
                data = response.read(spec["bytes"] + 1)
            require(
                len(data) == spec["bytes"]
                and hashlib.sha256(data).hexdigest() == spec["sha256"],
                "$.models." + name,
                "配布重みのSHA/サイズが一致しません",
            )
            with staged_outputs([path]) as (staged,):
                staged.write_bytes(data)
        require(
            path.is_file()
            and path.stat().st_size == spec["bytes"]
            and sha(path) == spec["sha256"],
            "$.models." + name,
            "確認済みの重みが必要です。cpu-render phrase models --download を実行してください",
        )
        result[name] = {**spec, "path": str(path.resolve())}
    return result
