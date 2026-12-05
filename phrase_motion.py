"""固定済みの短い方向トラックを、標準人体と接地IKへ決定論的に再生する。"""

import hashlib
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator

from animation import slerp
from body_proxy import apply_clavicle_coupling, resolve_arm_clearances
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

TORSO_BONES = ("spine", "chest", "neck", "head")


def _smooth_frames(frames):
    """ゼロ位相の5点ガウシアン平滑化で単眼推定の高周波ジッタを抑える（端点は保持）。"""
    n = len(frames)
    if n < 3:
        return frames
    weights = (0.10, 0.20, 0.40, 0.20, 0.10)
    smoothed = []
    for i in range(n):
        if i == 0 or i == n - 1:
            smoothed.append(frames[i])
            continue
        # 端近傍はクランプ境界で対称に平均化
        idxs = [max(0, min(n - 1, i + k)) for k in (-2, -1, 0, 1, 2)]
        # ルート回転クォータニオン（単位長へ正規化してから符号揃え加重平均）
        q0 = np.asarray(frames[i]["rootRotation"], dtype=np.float64)
        q0 = q0 / np.linalg.norm(q0)
        q_acc = np.zeros(4, dtype=np.float64)
        for w, j in zip(weights, idxs):
            qj = np.asarray(frames[j]["rootRotation"], dtype=np.float64)
            qj = qj / np.linalg.norm(qj)
            if float(qj @ q0) < 0.0:
                qj = -qj
            q_acc += w * qj
        qn = float(np.linalg.norm(q_acc))
        q_out = (q_acc / qn) if qn > 1e-8 else q0
        # 各ボーン方向ベクトル
        bones_out = {}
        for name in frames[i]["bones"]:
            acc = np.zeros(3, dtype=np.float64)
            wsum = 0.0
            for w, j in zip(weights, idxs):
                if name in frames[j]["bones"]:
                    acc += w * np.asarray(frames[j]["bones"][name], dtype=np.float64)
                    wsum += w
            if wsum > 0.0 and float(np.linalg.norm(acc)) > 1e-8:
                bones_out[name] = (acc / wsum).tolist()
            else:
                bones_out[name] = frames[i]["bones"][name]
        smoothed.append({"bones": bones_out, "rootRotation": q_out.tolist()})
    return smoothed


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
        self.frames = _smooth_frames(self.doc["frames"])
        # クリップ全体で体幹方向が揃っているかを先に判定し、フレーム途中で分配率が切り替わらないようにする
        self.has_explicit_torso = all(
            any(t in frame["bones"] for t in ("spine", "chest"))
            for frame in self.frames
        )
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
        basis, local_axes, _ = sk.authored_bind
        worlds = {i: w.copy() for i, w in self.bind.items()}
        position = max(0.0, min(1.0, float(progress))) * (len(self.frames) - 1)
        first = int(position)
        second = min(first + 1, len(self.frames) - 1)
        fraction = position - first
        a, b = (self.frames[i] for i in (first, second))
        mirrored = self.spec.get("mirror", False)
        reflection = np.diag([-1.0, 1.0, 1.0])
        q_root = slerp(a["rootRotation"], b["rootRotation"], fraction)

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

        # ルート回転を hips/spine/chest へ自然に分配する（体幹が棒状になるのを防ぎ、クリップ内で一定方式を保つ）
        ident = np.array([0.0, 0.0, 0.0, 1.0])
        if self.has_explicit_torso:
            splits = [("hips", 1.0)]
        else:
            splits = [("hips", 0.45), ("spine", 0.25), ("chest", 0.30)]
        for bone_name, share in splits:
            if bone_name not in sk.bones:
                continue
            q_part = slerp(ident, q_root, share)
            rot = local_matrix({"rotation": q_part})[:3, :3]
            if mirrored:
                rot = reflection @ rot @ reflection
            sk.rotate_branch(worlds, sk.bones[bone_name], basis @ rot @ basis.T)

        for node in sk.joints:
            name = sk.names[node]
            if name not in directions or name == "hips":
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
                rot = align_vectors(current, basis @ directions[name])
                if name in TORSO_BONES:
                    # 体幹・首は単眼ノイズの過回転を防ぐため穏やかに70%追従する
                    from animation import quaternion

                    q_t = slerp(ident, quaternion(rot), 0.70)
                    rot = local_matrix({"rotation": q_t})[:3, :3]
                sk.rotate_branch(worlds, node, rot)

        # 鎖骨連動＋腕クリアランス安全網（衣装貫通を防ぐ）
        apply_clavicle_coupling(sk, worlds, local_axes)
        proxy = getattr(sk, "proxy", None)
        if proxy is not None:
            resolve_arm_clearances(sk, worlds, proxy, margin=0.015)

        # Aポーズへ強制復帰する sin^2 を廃止し、intensity を素直に適用する（区間接続はクロスフェードが担う）
        strength = max(0.0, min(1.0, float(self.spec.get("intensity", 1.0))))
        if strength >= 1.0 - 1e-6:
            return worlds
        return sk.blend(neutral, worlds, lambda bone: strength)
