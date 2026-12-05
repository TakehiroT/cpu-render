"""シーンのリニア HDR ポストスタックを読み込み、指定順に実行する。"""

import hashlib
import copy

import numpy as np

from scene_io import location, require


def read_cube(data):
    size = None
    colors = []
    domain = {"DOMAIN_MIN": [0, 0, 0], "DOMAIN_MAX": [1, 1, 1]}
    for line in data.decode("utf-8-sig").splitlines():
        words = line.split("#", 1)[0].split()
        if not words or words[0] == "TITLE":
            continue
        if words[0] == "LUT_3D_SIZE" and len(words) == 2 and size is None:
            size = int(words[1])
            if not 2 <= size <= 128:
                raise ValueError("3D LUT の一辺は2〜128です")
        elif words[0] in domain and len(words) == 4:
            domain[words[0]] = list(map(float, words[1:]))
        elif size and len(words) == 3 and len(colors) < size**3:
            colors.append(list(map(float, words)))
        else:
            raise ValueError("3D .cube の形式が不正です")
    if size is None or len(colors) != size**3:
        raise ValueError("3D LUT のエントリー数が一致しません")
    table, low, high = (
        np.asarray(v, np.float32)
        for v in (colors, domain["DOMAIN_MIN"], domain["DOMAIN_MAX"])
    )
    if not (
        np.isfinite(table).all()
        and np.isfinite(low).all()
        and np.isfinite(high).all()
        and (high > low).all()
    ):
        raise ValueError("3D LUT の値または定義域が不正です")
    return table, size, low, high


class PostStack:
    def __init__(self, stages, scene):
        self.stages = stages
        self.overlays = getattr(scene, "overlays", None)
        self.mastering = getattr(scene, "mastering", None)
        self.needs_depth = any(s["op"]=="dof" for s in stages)
        self.karis = False
        self.dither = False
        self.temporal = False
        self.seed = 0
        self.params = {}
        self.lut_hashes = {}
        for i, stage in enumerate(stages):
            path = f"$.post[{i}]"
            op = stage["op"]
            if op == "resolve":
                require(i == 0, path, "サブサンプルの解決は先頭で指定してください")
                self.karis = stage["mode"] == "karis"
            elif op == "dither":
                require(i == len(stages) - 1, path, "ディザは末尾で指定してください")
                self.dither = self.temporal = True
                self.seed = stage.get("seed", 0)
            elif op == "grade":
                self.params[i] = [
                    np.asarray(stage.get(key, [v] * 3), np.float32)
                    for key, v in (("lift", 0), ("gamma", 1), ("gain", 1))
                ]
            elif op == "lens":
                self.temporal |= stage.get("grain", 0) > 0
            elif op == "lut":
                name = stage["file"]
                with location(path):
                    data = scene.asset(name, path + ".file").read_bytes()
                    digest = hashlib.sha256(data).hexdigest()
                    require(
                        digest == scene.hashes[name],
                        path,
                        "読み込み中に LUT が更新されました",
                    )
                    self.params[i] = read_cube(data)
                    self.lut_hashes[name] = digest

    def with_stages(self, stages):
        """LUTとその所有権を共有し、このコマの連続パラメータだけを差し替える。"""
        out = copy.copy(self)
        out.params = self.params.copy()
        out.stages = stages
        out.temporal = out.dither or any(s.get("grain",0) > 0 for s in stages if s["op"] == "lens")
        for i,(original,stage) in enumerate(zip(self.stages,stages)):
            if stage is not original and stage["op"] == "grade":
                out.params[i] = [np.asarray(stage.get(k,[v]*3),np.float32)
                                 for k,v in (("lift",0),("gamma",1),("gain",1))]
        return out

    def for_master(self, mastering, frame):
        """シーケンスの全体時刻に対し、映像マスターだけを差し替える。"""
        out = copy.copy(self)
        out.mastering = mastering
        out.master_frame = frame
        return out

    def dependencies(self, frame):
        result = [self.stages, self.lut_hashes, frame if self.temporal else None]
        if self.overlays is not None:
            result.append(["text", self.overlays.dependencies(frame)])
        if self.mastering is not None:
            result.append(["mastering", self.mastering.dependencies(getattr(self, "master_frame", frame))])
        return result

    def apply(self, lib, hdr, rgb, frame, depth=None, mvp=None):
        h, w, _ = hdr.shape
        args = hdr.ctypes.data, w, h
        for i, stage in enumerate(self.stages):
            op = stage["op"]
            if op == "dof":
                # z_ndc = A + B/z。zは注視方向に沿った距離（m）。
                # ピクセル半径は f²/(N*(focus-f)) * (1-focus/z) * width/(2*sensor)。
                distance = stage.get("focusDistance",3.)
                if "_focusPoint" in stage:
                    distance = mvp[3,:3] @ stage["_focusPoint"] + mvp[3,3]
                focal = stage.get("focalLengthMm",50.)
                require(distance*1000 > focal, f"$.post[{i}]", "合焦面はレンズの焦点距離より奥に指定してください")
                a = mvp[2,:3] @ mvp[3,:3]
                b = mvp[2,3] - a*mvp[3,3]
                radius = focal**2*w/(2*stage.get("sensorWidthMm",36.)*stage.get("fStop",2.8)*(1000*distance-focal))
                if lib.post_dof(hdr.ctypes.data,depth.ctypes.data,w,h,-distance*radius/b,a+b/distance,stage.get("maxRadius",16.)):
                    raise MemoryError("被写界深度バッファを確保できません")
            elif op == "tone":
                lib.post_tone(
                    *args, 2.0 ** stage.get("ev", 0), stage.get("curve") == "neutral"
                )
            elif op == "bloom":
                if lib.post_bloom(
                    *args,
                    stage.get("radius", 0.03),
                    stage.get("strength", 0.2),
                    stage.get("streak", 0),
                ):
                    raise MemoryError("ブルームバッファを確保できません")
            elif op == "grade":
                lift, gamma, gain = self.params[i]
                lib.post_grade(
                    *args,
                    lift.ctypes.data,
                    gamma.ctypes.data,
                    gain.ctypes.data,
                    stage.get("saturation", 1),
                )
            elif op == "lut":
                table, size, low, high = self.params[i]
                lib.post_lut(
                    *args, table.ctypes.data, size, low.ctypes.data, high.ctypes.data
                )
            elif op == "lens":
                fringe = stage.get("aberration", 0)
                source = hdr.copy() if fringe else None
                lib.post_lens(
                    *args,
                    source.ctypes.data if fringe else None,
                    fringe,
                    stage.get("vignette", 0),
                    stage.get("grain", 0),
                    stage.get("seed", 0),
                    frame,
                )
        # テロップはルック処理の後に合成し、映像フェードと量子化へ渡す。
        if self.overlays is not None:
            self.overlays.apply_hdr(hdr, frame)
        if self.mastering is not None:
            self.mastering.apply_hdr(hdr, getattr(self, "master_frame", frame))
        dither, seed = self.dither, self.seed
        if self.mastering is not None:
            dither, seed = (2 if self.mastering.dither else 0), self.mastering.seed
        # resolve だけ／空のスタックでも、全画素を sRGB8 へ書き出す。
        encode_frame = getattr(self, "master_frame", frame) if self.mastering is not None else frame
        lib.post_encode(
            hdr.ctypes.data, rgb.ctypes.data, w, h, dither, seed, encode_frame
        )
