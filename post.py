"""シーンのリニア HDR ポストスタックを読み込み、指定順に実行する。"""

import hashlib
import copy

import numpy as np

from scene_io import location, require


def _box_blur_separable(arr, radius):
    """固定順の3回分離ボックスぼかし（float64 累積和でビット決定論・O(HW)）。"""
    r = max(1, int(radius))
    k = 2 * r + 1
    inv_k = 1.0 / float(k)
    out = np.asarray(arr, dtype=np.float64)
    h, w, _ = out.shape
    for _ in range(3):
        padded_x = np.pad(out, ((0, 0), (r, r), (0, 0)), mode="edge")
        cs_x = np.empty((h, padded_x.shape[1] + 1, 3), dtype=np.float64)
        cs_x[:, 0, :] = 0.0
        np.cumsum(padded_x, axis=1, out=cs_x[:, 1:, :])
        out = (cs_x[:, k:, :] - cs_x[:, :-k, :]) * inv_k

        padded_y = np.pad(out, ((r, r), (0, 0), (0, 0)), mode="edge")
        cs_y = np.empty((padded_y.shape[0] + 1, w, 3), dtype=np.float64)
        cs_y[0, :, :] = 0.0
        np.cumsum(padded_y, axis=0, out=cs_y[1:, :, :])
        out = (cs_y[k:, :, :] - cs_y[:-k, :, :]) * inv_k
    return out


def apply_halation(hdr, strength, *, threshold=0.85, radius=0.04, tint=(1.0, 0.32, 0.14)):
    """フィルムの赤〜アンバー系ハレーション滲みをリニア HDR へ決定論的に加算する。"""
    strength = float(strength)
    radius = float(radius)
    threshold = float(threshold)
    if strength <= 0.0 or radius <= 0.0 or hdr.size == 0:
        return
    h, w, _ = hdr.shape
    safe = np.where(np.isfinite(hdr), np.maximum(hdr, 0.0), 0.0).astype(np.float64)
    lum = 0.2126 * safe[..., 0] + 0.7152 * safe[..., 1] + 0.0722 * safe[..., 2]
    knee = max(0.15, threshold * 0.35)
    lo = max(0.0, threshold - knee)
    soft = np.clip(lum - lo, 0.0, 2.0 * knee)
    soft = (soft * soft) / (4.0 * knee + 1.0e-12)
    excess = np.maximum(lum - threshold, soft)
    if not np.any(excess > 0.0):
        return
    scale = excess / np.maximum(lum, 1.0e-12)
    tint_vec = np.asarray(tint, dtype=np.float64).reshape(1, 1, 3)
    glow_src = safe * scale[..., None] * tint_vec
    blur_r = max(1, min(max(h, w), int(round(radius * h * 0.35))))
    blurred = _box_blur_separable(glow_src, blur_r)
    hdr += (blurred * strength).astype(np.float32)


def _morph_box_2d(mask, radius, mode="dilate"):
    """決定論 2D ボックス膨張/収縮（1D スライディングウィンドウ分離実行）。"""
    r = max(1, int(radius))
    arr = np.asarray(mask, dtype=np.float32)
    h, w = arr.shape
    op = np.maximum if mode == "dilate" else np.minimum
    pad_x = np.pad(arr, ((0, 0), (r, r)), mode="edge")
    tmp = pad_x[:, :w].copy()
    for d in range(1, 2 * r + 1):
        tmp = op(tmp, pad_x[:, d : d + w])
    pad_y = np.pad(tmp, ((r, r), (0, 0)), mode="edge")
    out = pad_y[:h, :].copy()
    for d in range(1, 2 * r + 1):
        out = op(out, pad_y[d : d + h, :])
    return out


def apply_aov_rim(hdr, matte, color=(0.55, 0.90, 1.0), strength=1.2, width_px=3.0, mode="inner"):
    """AOV サブピクセルマットの輪郭から決定論的な逆光リムライトをリニア HDR へ加算する。"""
    if matte is None or float(strength) <= 0.0 or float(width_px) <= 0.0:
        return
    m = np.clip(np.asarray(matte, dtype=np.float32), 0.0, 1.0)
    r = max(1, int(round(float(width_px))))
    if mode == "outer":
        edge = np.clip(_morph_box_2d(m, r, "dilate") - m, 0.0, 1.0)
    else:
        edge = np.clip(m - _morph_box_2d(m, r, "erode"), 0.0, 1.0)
    col = np.asarray(color, dtype=np.float32).reshape(1, 1, 3)
    hdr += (edge[..., None] * col * float(strength)).astype(np.float32)


def apply_color_isolate(hdr, matte, *, desaturate=0.92, bg_gain=0.72, keep_gain=1.05):
    """指定 AOV マット（例: SOPHIA_HAIR）内のみ鮮やかに残し、マット外を減彩・減光する。"""
    if matte is None:
        return
    m = np.clip(np.asarray(matte, dtype=np.float32), 0.0, 1.0)[..., None]
    desat = float(np.clip(desaturate, 0.0, 1.0))
    bg_g = float(max(0.0, bg_gain))
    kp_g = float(max(0.0, keep_gain))
    lum = (
        0.2126 * hdr[..., 0] + 0.7152 * hdr[..., 1] + 0.0722 * hdr[..., 2]
    )[..., None]
    bg = (hdr * (1.0 - desat) + lum * desat) * bg_g
    fg = hdr * kp_g
    hdr[:] = (bg * (1.0 - m) + fg * m).astype(np.float32)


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
                    if not stage.get("allowWithTone", False) and any(
                        s.get("op") == "tone" for s in stages
                    ):
                        role = stage.get("role")
                        if role == "grade":
                            is_view_lut = False
                        elif role == "view_transform":
                            is_view_lut = True
                        else:
                            import re
                            from pathlib import Path

                            stem = Path(str(name)).stem.lower()
                            is_view_lut = bool(
                                re.search(r"(?:^|[^a-z])(agx|aces|filmic|tonemap)(?:[^a-z]|$)", stem)
                            )
                        require(
                            not is_view_lut,
                            path,
                            "tone とトーンマップ用 LUT を同時に指定すると二重トーンマップで黒が白浮きします。どちらか一方にしてください（意図的な場合は allowWithTone: true）",
                        )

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

    def apply(
        self,
        lib,
        hdr,
        rgb,
        frame,
        depth=None,
        mvp=None,
        *,
        discard_hdr=False,
        tier="scene",
        callouts=None,
        subject_mask=None,
        aov_mattes=None,
        letterbox=None,
        hdr_only=False,
        start_after_hdr_fx=False,
        skin_mask=None,
        distortion=0.,
    ):
        from render import PostPixelOp

        h, w, _ = hdr.shape
        args = hdr.ctypes.data, w, h
        dither, seed = self.dither, self.seed
        if self.mastering is not None:
            dither, seed = (2 if self.mastering.dither else 0), self.mastering.seed
        encode_frame = getattr(self, "master_frame", frame) if self.mastering is not None else frame
        has_overlay = (
            self.overlays is not None and bool(self.overlays.active(frame))
        )
        fade_factor = (
            self.mastering.factor(encode_frame)
            if self.mastering is not None
            else 1.0
        )

        # リニア HDR 段: DOF/ブルーム前に背面大型コールアウト文字を合成
        if callouts and not start_after_hdr_fx:
            from text_overlay import composite_behind_subject_callout
            mask_arr = (
                subject_mask
                if subject_mask is not None
                else np.zeros((h, w), dtype=np.float32)
            )
            for co in callouts:
                if not co.get("hdr_mode", True):
                    continue
                co_mask = (
                    aov_mattes.get(co["matte"], mask_arr)
                    if (aov_mattes and co.get("matte"))
                    else mask_arr
                )
                composite_behind_subject_callout(
                    hdr,
                    depth,
                    co_mask,
                    co["tile"],
                    int(co.get("x", 0)),
                    int(co.get("y", 0)),
                    z_text=co.get("z_text", 0.85),
                    hdr_gain=float(co.get("hdr_gain", 1.6)),
                    chroma_px=float(co.get("chroma_px", 4.0)),
                    hdr_mode=True,
                )

        pending = []
        keep = []

        def flush(do_encode=False):
            nonlocal pending, keep
            if not pending and not do_encode:
                return
            n = len(pending)
            if n == 0 and do_encode:
                lib.post_encode(
                    hdr.ctypes.data, rgb.ctypes.data, w, h, dither, seed, encode_frame
                )
                return
            arr = (PostPixelOp * n)(*pending)
            encode_mode = (1 if discard_hdr else 2) if do_encode else 0
            lib.post_pixel_chain(
                hdr.ctypes.data,
                rgb.ctypes.data if do_encode else 0,
                w,
                h,
                arr,
                n,
                encode_mode,
                dither,
                seed,
                encode_frame,
            )
            pending = []
            keep = []

        _HDR_FX_OPS = {"dof", "bloom", "flare"}
        for i, stage in enumerate(self.stages):
            op = stage["op"]
            if hdr_only and op not in _HDR_FX_OPS:
                continue
            if start_after_hdr_fx and op in _HDR_FX_OPS:
                continue
            protect = skin_mask is not None and op in ("grade", "lut")
            if protect:
                flush()
                ungraded = hdr.copy()
            if op == "dof":
                flush()
                # z_ndc = A + B/z。zは注視方向に沿った距離（m）。
                # ピクセル半径は f²/(N*(focus-f)) * (1-focus/z) * width/(2*sensor)。
                distance = stage.get("focusDistance",3.)
                if "_focusPoint" in stage:
                    distance = float(mvp[3,:3] @ stage["_focusPoint"] + mvp[3,3])
                focal = stage.get("focalLengthMm",50.)
                require(distance*1000 > focal, f"$.post[{i}]", "合焦面はレンズの焦点距離より奥に指定してください")
                a = float(mvp[2,:3] @ mvp[3,:3])
                b = float(mvp[2,3] - a*mvp[3,3])
                fstop = float(stage.get("fStop", 2.8))
                radius = focal**2*w/(2*stage.get("sensorWidthMm",36.)*fstop*(1000*distance-focal))
                use_ex = bool(
                    stage.get("polygonal")
                    or "blades" in stage
                    or "bladeness" in stage
                    or "maxTaps" in stage
                    or stage.get("_v2_dof")
                )
                if use_ex:
                    blades = int(stage.get("blades", 7))
                    bladeness = float(
                        stage.get("bladeness", max(0.0, min(1.0, (fstop - 1.8) / 2.7)))
                    )
                    max_taps = int(stage.get("maxTaps", 16 if tier == "draft" else 64))
                    rc = lib.post_dof_ex(
                        hdr.ctypes.data,
                        depth.ctypes.data,
                        w,
                        h,
                        float(-distance * radius / b),
                        float(a + b / distance),
                        float(stage.get("maxRadius", 16.0)),
                        max_taps,
                        blades,
                        bladeness,
                    )
                else:
                    rc = lib.post_dof(
                        hdr.ctypes.data,
                        depth.ctypes.data,
                        w,
                        h,
                        float(-distance * radius / b),
                        float(a + b / distance),
                        float(stage.get("maxRadius", 16.0)),
                    )
                if rc:
                    raise MemoryError("被写界深度バッファを確保できません")
            elif op == "bloom":
                flush()
                if lib.post_bloom(
                    *args,
                    stage.get("radius", 0.03),
                    stage.get("strength", 0.2),
                    stage.get("streak", 0),
                ):
                    raise MemoryError("ブルームバッファを確保できません")
                halation = stage.get("halation", 0)
                if halation:
                    apply_halation(
                        hdr,
                        halation,
                        threshold=stage.get("halationThreshold", 0.85),
                        radius=stage.get("halationRadius", 0.04),
                        tint=stage.get("halationTint", (1.0, 0.32, 0.14)),
                    )
            elif op == "flare":
                flush()
                tint = stage.get("tint", (0.75, 0.90, 1.0))
                rc = lib.post_flare(
                    *args,
                    float(stage.get("threshold", 1.0)),
                    float(stage.get("knee", 0.5)),
                    float(stage.get("strength", 0.25)),
                    float(stage.get("anamorphic", 0.8)),
                    float(stage.get("cross", 0.35)),
                    float(stage.get("length", 0.25)),
                    float(stage.get("angle", 45.0)),
                    float(tint[0]),
                    float(tint[1]),
                    float(tint[2]),
                    1 if stage.get("isolate", False) else 0,
                )
                if rc == -1:
                    raise MemoryError("フレアバッファを確保できません")
                if rc != 0:
                    raise ValueError("フレアのパラメータに有限でない値が含まれています")
            elif op == "grade":
                lift, gamma, gain = self.params[i]
                keep.extend((lift, gamma, gain))
                pending.append(
                    PostPixelOp(
                        kind=1,
                        f0=stage.get("saturation", 1),
                        p0=lift.ctypes.data,
                        p1=gamma.ctypes.data,
                        p2=gain.ctypes.data,
                    )
                )
            elif op == "tone":
                _curve_map = {"clamp": 0, "neutral": 1, "agx": 2, "agx_punchy": 3}
                pending.append(
                    PostPixelOp(
                        kind=2,
                        i0=_curve_map.get(stage.get("curve", "clamp"), 0),
                        f0=2.0 ** stage.get("ev", 0),
                    )
                )
            elif op == "lut":
                table, size, low, high = self.params[i]
                keep.extend((table, low, high))
                pending.append(
                    PostPixelOp(
                        kind=3,
                        i0=size,
                        p0=table.ctypes.data,
                        p1=low.ctypes.data,
                        p2=high.ctypes.data,
                    )
                )
            elif op == "aovRim":
                flush()
                m_name = stage.get("matte")
                m_arr = (
                    aov_mattes.get(m_name)
                    if (aov_mattes and m_name)
                    else subject_mask
                )
                apply_aov_rim(
                    hdr,
                    m_arr,
                    color=stage.get("color", [0.55, 0.90, 1.0]),
                    strength=float(stage.get("strength", 1.2)),
                    width_px=float(stage.get("widthPx", 3.0)),
                    mode=str(stage.get("mode", "inner")),
                )
            elif op == "colorIsolate":
                flush()
                m_name = stage.get("matte")
                m_arr = (
                    aov_mattes.get(m_name)
                    if (aov_mattes and m_name)
                    else subject_mask
                )
                apply_color_isolate(
                    hdr,
                    m_arr,
                    desaturate=float(stage.get("desaturate", 0.92)),
                    bg_gain=float(stage.get("bgGain", 0.72)),
                    keep_gain=float(stage.get("keepGain", 1.05)),
                )
            elif op == "lens":
                fringe = stage.get("aberration", 0)
                if fringe:
                    flush()
                    source = hdr.copy()
                    lib.post_lens(
                        *args,
                        source.ctypes.data,
                        fringe,
                        stage.get("vignette", 0),
                        stage.get("grain", 0),
                        stage.get("seed", 0),
                        frame,
                    )
                else:
                    pending.append(
                        PostPixelOp(
                            kind=4,
                            u0=stage.get("seed", 0),
                            u1=frame,
                            f0=stage.get("vignette", 0),
                            f1=stage.get("grain", 0),
                        )
                    )
            if protect:
                flush()
                ungraded -= hdr
                ungraded *= skin_mask[..., None]
                hdr += ungraded
            if len(pending) == 15:
                flush()

        if hdr_only:
            flush(do_encode=False)
            return

        if distortion:
            flush()
            source = hdr.copy()
            lib.v4_lens(hdr.ctypes.data, source.ctypes.data, w, h, distortion)

        # テロップはルック処理の後に合成し、映像フェードと量子化へ渡す。
        if has_overlay:
            flush()
            self.overlays.apply_hdr(hdr, frame)
            if fade_factor != 1.0:
                pending.append(PostPixelOp(kind=5, f0=fade_factor))
            flush(do_encode=True)
        else:
            if fade_factor != 1.0:
                pending.append(PostPixelOp(kind=5, f0=fade_factor))
            flush(do_encode=True)

        # 表示 sRGB 段: ブランド色厳密一致の sRGB コールアウトと SDF シネスコ黒帯（純黒・ディザ除外）
        if callouts:
            from text_overlay import composite_behind_subject_callout
            warped_masks = {}
            mask_arr = (
                subject_mask
                if subject_mask is not None
                else np.zeros((h, w), dtype=np.float32)
            )
            for co in callouts:
                if co.get("hdr_mode", True):
                    continue
                co_mask = (
                    aov_mattes.get(co["matte"], mask_arr)
                    if (aov_mattes and co.get("matte"))
                    else mask_arr
                )
                if distortion:
                    # 同じマットを共有する文字は一度だけ再サンプルする。文字の座標は固定。
                    key = id(co_mask)
                    if key not in warped_masks:
                        mask = np.asarray(co_mask, dtype=np.float32)
                        if mask.ndim == 3:
                            mask = mask[..., 0]
                        if mask.shape != (h, w):
                            raise ValueError("コールアウトのマスクと映像の解像度が一致しません")
                        src = np.ascontiguousarray(mask)
                        dst = np.empty_like(src)
                        lib.v4_lens_mask(dst.ctypes.data, src.ctypes.data, w, h, distortion)
                        warped_masks[key] = dst
                    co_mask = warped_masks[key]
                composite_behind_subject_callout(
                    rgb,
                    None,
                    co_mask,
                    co["tile"],
                    int(co.get("x", 0)),
                    int(co.get("y", 0)),
                    chroma_px=float(co.get("chroma_px", 0.0)),
                    hdr_mode=False,
                )
        if letterbox:
            from text_overlay import apply_letterbox
            lb_out = apply_letterbox(
                rgb,
                aspect=letterbox.get("aspect"),
                slit_open=letterbox.get("slitOpen"),
                center_y=float(letterbox.get("centerY", 0.5)),
                feather_px=float(letterbox.get("featherPx", 0.0)),
            )
            np.copyto(rgb, lb_out)
