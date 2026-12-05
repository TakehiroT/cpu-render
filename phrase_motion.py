"""固定済みの短い方向トラックを、標準人体と接地IKへ決定論的に再生する。"""

import hashlib
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator

from animation import slerp
from gltf import local_matrix
from motion import align_vectors, rotation_basis
from scene_io import read_json, require

LICENSES = {
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "CC0-1.0",
    "CC-BY-4.0",
    "LicenseRef-User-Owned",
}
CHILDREN = {"hips": "spine", "spine": "chest", "chest": "neck", "neck": "head"}
for side in ("left", "right"):
    CHILDREN.update(
        {
            side + a: side + b
            for a, b in [
                ("UpperArm", "LowerArm"),
                ("LowerArm", "Hand"),
                ("Hand", "MiddleProximal"),
                ("UpperLeg", "LowerLeg"),
                ("LowerLeg", "Foot"),
                ("Foot", "Toes"),
            ]
        }
    )
    for finger in ("Thumb", "Index", "Middle", "Ring", "Little"):
        names = (
            ("Metacarpal", "Proximal", "Distal")
            if finger == "Thumb"
            else ("Proximal", "Intermediate", "Distal")
        )
        CHILDREN.update(
            {side + finger + a: side + finger + b for a, b in zip(names, names[1:])}
        )


def validate(doc):
    schema = read_json(Path(__file__).with_name("phrase.schema.json"))
    error = next(Draft202012Validator(schema).iter_errors(doc), None)
    require(
        error is None, error.json_path if error else "$", error.message if error else ""
    )
    require(
        all(doc["license"][k] in LICENSES for k in ("input", "asset")),
        "$.license",
        "利用条件を確認できる商用利用可能な入力/アセットのライセンス宣言が必要です",
    )
    for i, frame in enumerate(doc["frames"]):
        for bone, direction in frame["bones"].items():
            value = np.asarray(direction, float)
            require(
                np.isfinite(value).all() and np.linalg.norm(value) > 1e-6,
                f"$.frames[{i}].bones.{bone}",
                "有限で非ゼロの方向ベクトルが必要です",
            )
        q = np.asarray(frame["rootRotation"], float)
        require(
            np.isfinite(q).all() and np.linalg.norm(q) > 1e-6,
            f"$.frames[{i}].rootRotation",
            "有限で非ゼロの回転が必要です",
        )
    return doc


class PhraseClip:
    def __init__(self, skeleton, path, spec):
        self.sk, self.spec = skeleton, spec
        raw = Path(path).read_bytes()
        self.source_hash = hashlib.sha256(raw).hexdigest()
        self.doc = validate(read_json(Path(path), raw))
        self.bind = {}
        for i in self.sk.order:
            p = self.sk.parents.get(i)
            self.bind[i] = (
                self.sk.rest[i] if p is None else self.bind[p] @ self.sk.rest[i]
            )

    def at(self, progress):
        from move_library import evaluate

        sk = self.sk
        neutral = evaluate(sk, {"move": "idle", "intensity": 0}, 0, 4)
        basis, _, _ = sk.authored_bind
        worlds = {i: w.copy() for i, w in self.bind.items()}
        position = max(0.0, min(1.0, float(progress))) * (len(self.doc["frames"]) - 1)
        first = int(position)
        second = min(first + 1, len(self.doc["frames"]) - 1)
        fraction = position - first
        a, b = (self.doc["frames"][i] for i in (first, second))
        mirrored = self.spec.get("mirror", False)
        reflection = np.diag([-1.0, 1.0, 1.0])
        rotation = local_matrix(
            {"rotation": slerp(a["rootRotation"], b["rootRotation"], fraction)}
        )[:3, :3]
        if mirrored:
            rotation = reflection @ rotation @ reflection
        sk.rotate_branch(worlds, sk.bones["hips"], basis @ rotation @ basis.T)
        directions = {}
        for name in a["bones"].keys() & b["bones"].keys():
            value = (1 - fraction) * np.asarray(
                a["bones"][name]
            ) + fraction * np.asarray(b["bones"][name])
            if mirrored:
                value = reflection @ value
                name = (
                    "right" + name[4:]
                    if name.startswith("left")
                    else "left" + name[5:]
                    if name.startswith("right")
                    else name
                )
            directions[name] = value
        for node in sk.joints:
            name = sk.names[node]
            if name not in directions or name in (
                "hips",
                "spine",
                "chest",
                "neck",
                "head",
            ):
                continue
            child = CHILDREN.get(name)
            if child in sk.bones:
                current = worlds[sk.bones[child]][:3, 3] - worlds[node][:3, 3]
            else:
                parent = sk.parents.get(node)
                if parent is None:
                    continue
                rest_direction = self.bind[node][:3, 3] - self.bind[parent][:3, 3]
                current = (
                    rotation_basis(worlds[node], preserve_reflection=True)
                    @ rotation_basis(self.bind[node], preserve_reflection=True).T
                    @ rest_direction
                )
            if (
                np.linalg.norm(current) > 1e-6
                and np.linalg.norm(directions[name]) > 1e-6
            ):
                sk.rotate_branch(
                    worlds, node, align_vectors(current, basis @ directions[name])
                )
        # 採取映像の開始/終端が任意の姿勢でも、隣の語彙へニュートラルでつながる。
        envelope = np.sin(np.pi * float(progress)) ** 2 * self.spec.get(
            "intensity", 1.0
        )
        return sk.blend(neutral, worlds, lambda bone: float(envelope))
