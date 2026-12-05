"""同じ振付ベイクを読み、用途別の画角・抜粋・字幕位置を持つ出力を作る。"""

import numpy as np

from scene_draw import look_basis
from scene_io import require
from sequence import Sequence


def settings(doc, name):
    if name is None:
        return None
    require(
        name in doc.get("profiles", {}),
        "$.profiles",
        f"出力プロファイルが見つかりません: {name}",
    )
    spec = doc["profiles"][name]
    for field in ("subjectArea", "textArea"):
        if field in spec:
            x0, y0, x1, y1 = spec[field]
            require(
                x0 < x1 and y0 < y1,
                "$.profiles." + name + "." + field,
                "左上、右下の順で指定します",
            )
    return spec


def intent_points(points, intent):
    if intent == "full_body" or not len(points):
        return points
    top = points[:, 1].max()
    height = top - points[:, 1].min()
    fraction = 0.52 if intent == "bust" else 0.25
    return points[points[:, 1] >= top - height * fraction]


def humanoid_points(model, placement, pose, intent):
    """顔は両目と頭、バストは顔・両肩・胴体で画角を決める。"""
    from shot_quality import face_quad
    from scene import Scene

    face = face_quad(model, placement, pose)
    if face is None or intent == "face":
        return face
    bones = Scene.bones(model)
    required = ("leftUpperArm", "rightUpperArm", "hips", "chest")
    if not all(name in bones for name in required):
        return None
    left, right, hip, chest = [
        (placement @ pose[bones[name]["node"]])[:3, 3] for name in required
    ]
    # 肩幅を保ったまま胸より下にも余白を確保する。
    half_width = (left - right) * 0.6
    middle = (hip + chest) * 0.5
    return np.vstack([face, left, right, middle + half_width, middle - half_width])


def reframe(cam, target, points, aspect, area):
    """全頂点の透視投影制約を解き、指定枠に収まる最短のカメラ距離を求める。"""
    z = np.asarray(cam["eye"]) - target
    basis = look_basis(z)
    center = (points.min(axis=0) + points.max(axis=0)) * 0.5
    x, y, depth = (points - center).dot(basis.T).T
    tan = np.tan(np.radians(cam["fov"]) * 0.5)
    left, top, right, bottom = area
    axes = [
        (x, (left * 2 - 1) * tan * aspect, (right * 2 - 1) * tan * aspect),
        (y, (1 - 2 * bottom) * tan, (1 - 2 * top) * tan),
    ]
    distance = max(float(depth.max()) + cam.get("near", 0.02) * 2, 0.01)
    for values, lo, hi in axes:
        distance = max(
            distance,
            (np.max(values + hi * depth) - np.min(values + lo * depth)) / (hi - lo),
        )
    offsets = [
        (np.max(v - hi * (distance - depth)) + np.min(v - lo * (distance - depth)))
        * 0.5
        for v, lo, hi in axes
    ]
    focus = center + offsets[0] * basis[0] + offsets[1] * basis[1]
    return focus + distance * basis[2], focus


class ProfileView(Sequence):
    """単一シーンの抜粋。子の絶対コマを使い、音声・字幕・ベイクの時刻を保つ。"""

    def __init__(self, scene, name):
        self.path = scene.path
        self.profile_name = name
        self.scene_hash, self.hashes = scene.scene_hash, scene.hashes
        self.doc = scene.doc
        self.w, self.h, self.fps = scene.w, scene.h, scene.fps
        self.scenes = {scene.path: scene}
        spec = scene.profile
        start, end = 0, scene.frames
        if "excerpt" in spec:
            grid = scene.music_grid
            start, end = [round(grid.time(t) * grid.fps) for t in spec["excerpt"]]
        require(
            0 <= start < end <= scene.frames,
            "$.profiles." + name + ".excerpt",
            "抜粋はシーンの尺内の半開区間で指定してください",
        )
        self.starts, self.parts = [0], [(scene, start, end)]
        self.frames = end - start
        self.shots = []
        for i, shot in enumerate(scene.shots):
            stop = (
                scene.shots[i + 1]["start"]
                if i + 1 < len(scene.shots)
                else scene.frames
            )
            if stop > start and shot["start"] < end:
                self.shots.append(dict(shot, start=max(0, shot["start"] - start)))
        self.mastering = None
        if "mastering" in self.doc or "mastering" in spec:
            from mastering import Mastering

            self.doc = self.doc | {
                "mastering": self.doc.get("mastering", {}) | spec.get("mastering", {})
            }
            self.mastering = Mastering(self)

    def bounds(self, frame, nodes=None):
        _, scene, local = self.locate(frame)
        return scene.bounds(local, nodes)

    def verify_assets(self):
        self.parts[0][0].verify_assets()


def fit_overlay(text, font, style, resolution, profile):
    """画面幅を超える行を折り返し、元文字数から表示位置を引けるようにする。"""
    width, height = resolution
    left, _, right, _ = profile["textArea"]
    probe = font.font(128)
    em = style["size"] * height
    available = (
        (right - left) * width
        - 2 * (style["padding"] + style["stroke"]) * height
        - abs(style["shadow"][0]) * width
        - 8
    )
    limit = max(1, available / em * 128)
    lines, line, offsets = [], "", [0]
    for char in text:
        if char == "\n":
            lines.append(line)
            line = ""
            offsets.append(offsets[-1] + 1)
        elif line and probe.getlength(line + char) > limit:
            lines.append(line)
            line = char
            offsets.append(offsets[-1] + 2)
        else:
            line += char
            offsets.append(offsets[-1] + 1)
    return "\n".join([*lines, line]), offsets
