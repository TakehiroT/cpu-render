"""v4 の材質、静的な間接光、投影ライトマップをシーン単位で管理する。"""

import ctypes as ct
import hashlib
import re
from dataclasses import dataclass, replace

import numpy as np

from frame_cache import fingerprint
from mipmap import MipCache
from render import LightMap, ToonStyle, loaded_lib_sha256
from scene_io import require
from scene_output import staged_outputs
from v4_bounce import Bounce, combine_probes


def bind_native(lib):
    p, i, f = ct.c_void_p, ct.c_int, ct.c_float
    lib.v4_temporal.argtypes = [p] * 7 + [i, p, i, i, f, f]
    lib.v4_temporal.restype = None
    lib.v4_finish.argtypes = [p] * 5 + [i, p, i, i]
    lib.v4_finish.restype = None
    for lens in (lib.v4_lens, lib.v4_lens_mask, lib.v4_lens_aov):
        lens.argtypes = [p, p, i, i, f]
        lens.restype = None
    lib.v4_lens_motion.argtypes = [p, p, i, i, f, f, i]
    lib.v4_lens_motion.restype = None
    lib.v4_bounce_lights.argtypes = [p, i, p, p, i, p]
    lib.v4_bounce_lights.restype = i
    lib.style_v4_layout.argtypes = [ct.c_size_t, ct.c_size_t]
    lib.style_v4_layout.restype = ct.c_int
    if not lib.style_v4_layout(ct.sizeof(ToonStyle), ct.sizeof(LightMap)):
        raise RuntimeError("v4材質のABIが一致しません")


# role の番号は v4.hpp の Role と共通。鏡面強度・粗さ・線幅倍率・線色を持つ。
STYLES = {
    "toon": (1, 0, 0.5, 1.0, None),
    "skin": (2, 0.045, 0.37, 0.72, (0.15, 0.042, 0.067)),
    "eye": (3, 0.75, 0.12, 0.85, (0.06, 0.015, 0.055)),
    "hair": (4, 0.50, 0.29, 0.82, (0.065, 0.012, 0.072)),
    "cloth": (5, 0.12, 0.8, 0.95, (0.037, 0.014, 0.044)),
    "leather": (6, 0.25, 0.34, 0.96, (0.022, 0.011, 0.034)),
    "enamel": (7, 0.65, 0.15, 0.92, (0.036, 0.008, 0.04)),
    "metal": (8, 0.72, 0.25, 0.82, (0.012, 0.018, 0.04)),
}
PATTERNS = (
    ("eye", r"iris|pupil|瞳"),
    ("hair", r"hair|bang|髪"),
    ("skin", r"skin|face|neck continuous|肌|顔"),
    ("metal", r"metal|chrome|steel|hardware|金属"),
    ("leather", r"leather|belt|boot|革"),
    ("enamel", r"enamel|vinyl|accessor|charm|エナメル"),
    ("cloth", r"cloth|shirt|jacket|body|knit|leggings|fabric|服|布"),
)


def role_for(name):
    return next((role for role, pat in PATTERNS if re.search(pat, name, re.IGNORECASE)), "toon")


def bake_lightmap(batches, light, spec, directory, key):
    """静的な受光面に沿って6方向を撮影し、余弦重み付き放射照度をRGBに保存する。"""
    from gi_probe import (
        _CUBE_FACES,
        _capture_cubemap_faces,
        _face_directions,
        _texel_solid_angles,
    )

    node = spec["node"]
    targets = [b for b in batches if b.owner == node]
    require(
        targets and all(b.mat.mode == 0 and b.mat.cutoff != -2 for b in targets),
        "$.v4.lighting.lightmaps",
        f"{node} は静的な不透明の拡散・PBR面を指定してください",
    )
    axis = "xyz".index(spec.get("axis", "y"))
    uv = [(axis + 1) % 3, (axis + 2) % 3]
    lo = np.min([b.pos.min(axis=0) for b in targets], axis=0)
    hi = np.max([b.pos.max(axis=0) for b in targets], axis=0)
    span = (hi - lo)[uv]
    require(np.all(span > 1e-6), "$.v4.lighting.lightmaps", "投影面の幅と高さが必要です")
    n = spec.get("size", 12)
    digest = fingerprint(["lightmap1", key, spec])
    path = directory / (digest + ".lightmap")
    if path.is_file():
        raw = path.read_bytes()
        require(
            len(raw) == 32 + n * n * 12 and hashlib.sha256(raw[32:]).digest() == raw[:32],
            "$.v4.lighting.lightmaps",
            f"ライトマップが破損しています {path}",
        )
        image = np.frombuffer(raw, dtype=np.float32, offset=32).reshape(n, n, 3)
    else:
        others = [b for b in batches if b.owner != node]
        image = np.zeros((n, n, 3), np.float32)
        # ライトマップの1テクセルあたり6×8×8本。水平線より下は寄与しない。
        omega = _texel_solid_angles(8)
        weights = [
            np.maximum(0, _face_directions(8, f, u)[:, :, axis]) * omega / np.pi for _, f, u in _CUBE_FACES
        ]
        for j in range(n):
            for i in range(n):
                point = hi.copy()
                point[uv] = lo[uv] + span * np.array([i + 0.5, j + 0.5]) / n
                faces = _capture_cubemap_faces(others, light, point, 8, (0, 0, 0), 0.015, 150.0)
                image[j, i] = sum(np.einsum("hw,hwc->c", w, f) for w, f in zip(weights, faces))
        raw = image.tobytes()
        with staged_outputs([path]) as staged:
            staged[0].write_bytes(hashlib.sha256(raw).digest() + raw)
    desc = LightMap(image.ctypes.data, n, axis, tuple(lo[uv]), tuple(1 / span), spec.get("intensity", 1))
    desc.image = image
    return desc, digest


@dataclass
class Sample:
    time: float
    index: int
    shot: dict
    post: object
    light: dict
    batches: list
    mvp: np.ndarray
    hdr: np.ndarray
    pixels: np.ndarray
    depth: np.ndarray | None
    subject: np.ndarray | None
    mattes: dict
    seen: set
    skin: np.ndarray | None = None


class Quality:
    def __init__(self, scene, spec):
        self.scene = scene
        self.spec = spec
        self.character = spec.get("character", {})
        self.lighting = spec.get("lighting", {})
        self.sampling = spec.get("sampling", {})
        self.finish = spec.get("finish", {})
        self.distortion = self.finish.get("distortion", 0.0)
        self.mips = MipCache(scene.bakes)
        self.filter_taps = self.sampling.get("anisotropy", 4)
        self.temporal = self.sampling.get("temporal", 0)
        self.dynamic_bounce = self.lighting.get("dynamicBounce", 0)
        self.transport = None
        self.maps = {}
        self.probes = None
        self.bounds = None
        self.bake_ids = []
        self.ready = False

    def defaults(self, doc):
        doc.setdefault("mtoon", True)
        if doc["mtoon"]:
            doc.setdefault("faceLook", {})
        if self.sampling.get("mipmaps", True):
            doc.setdefault("textureFilter", "trilinear")
        if self.lighting.get("probes") or self.dynamic_bounce:
            doc.setdefault("giProbe", {})
        if "ledBounce" in self.lighting:
            for screen in doc.get("stageEffects", {}).get("screens", []):
                screen.setdefault("bounce", {"intensity": self.lighting["ledBounce"]})

    def validate(self):
        from motion_blur import boundaries_for

        sc = self.scene
        self.boundaries = set(boundaries_for(sc))
        self.single_history = self.sampling.get("singleSampleHistory", False) and sc.samples > 1
        self.tier = (
            "draft"
            if (sc.profile and sc.profile.get("name") == "draft") or (sc.samples == 1 and sc.h <= 540)
            else "scene"
        )
        actors = {
            owner
            for owner, model in sc.node_models.items()
            if owner in sc.clips
            or owner in sc.choreos
            or {"VRM", "VRMC_vrm"} & model.doc.get("extensions", {}).keys()
        }
        actors.update(name for name, (src, _) in sc.clones.items() if src in actors)
        self.actors = set(self.character.get("nodes", actors))
        require(self.actors <= sc.nodes.keys(), "$.v4.character.nodes", "存在しない人物ノードです")
        names = {
            m.get("name", "") for model in sc.node_models.values() for m in model.doc.get("materials", [])
        }
        for name in self.character.get("materials", {}):
            require(name in names, "$.v4.character.materials", f"存在しない材質 {name}")
        for name in self.finish.get("bloomSources", {}):
            require(name in sc.nodes, "$.v4.finish.bloomSources", f"存在しない発光ノード {name}")
        for name in self.finish.get("bloomLights", {}):
            require(
                any(light["id"] == name for light, _ in sc.lights),
                "$.v4.finish.bloomLights",
                f"存在しないライト {name}",
            )
        maps = [m["node"] for m in self.lighting.get("lightmaps", [])]
        require(
            len(set(maps)) == len(maps) and all(k in sc.nodes and self.static(k) for k in maps),
            "$.v4.lighting.lightmaps",
            "ライトマップには重複のない静的なノードを指定してください",
        )
        if sc.gi_probe_spec is not None:
            spec = sc.gi_probe_spec
            size = spec.get("faceSize", 32)
            require(not size & (size - 1), "$.giProbe.faceSize", "2のべき乗を指定してください")
            for name in ("position", "boxMin", "boxMax"):
                require(
                    not isinstance(spec.get(name), dict),
                    "$.giProbe." + name,
                    "静的プローブの座標は固定値を指定してください",
                )
            lo, hi = self.box()
            require(np.all(hi > lo), "$.giProbe", "boxMax は boxMin より大きくしてください")
        if "shadowBounds" in self.lighting:
            lo, hi = self.lighting["shadowBounds"]
            require(np.all(np.array(hi) > lo), "$.v4.lighting.shadowBounds", "影の範囲が不正です")

    def box(self):
        spec = self.scene.gi_probe_spec
        return np.asarray(spec.get("boxMin", [-5, -1, -5])), np.asarray(spec.get("boxMax", [5, 5, 5]))

    def static(self, owner):
        sc = self.scene
        if owner not in sc.nodes:
            return False
        parent = owner
        while parent is not None:
            if list(sc.nodes[parent].get("visible", (0, sc.frames))) != [0, sc.frames]:
                return False
            parent = sc.nodes[parent].get("parent")
        return (
            sc._is_transform_static(owner)
            and owner not in sc.clips
            and owner not in sc.choreos
            and owner not in sc.springs
            and owner not in sc.clones
            and "expressions" not in sc.nodes[owner]
            and "lookAt" not in sc.nodes[owner]
            and not sc.nodes[owner].get("clothXpbd")
            and not (sc.timeline and ("shape", owner) in sc.timeline.groups)
            and not (sc.stage_effects and any(s.node == owner for s in sc.stage_effects.screens))
        )

    def style(self, batches):
        cfg = self.character
        result = []
        for b in batches:
            if b.mat.mode not in (3, 4):
                result.append(b)
                continue
            mat = type(b.mat).from_buffer_copy(b.mat)
            model = self.scene.node_models.get(b.owner)
            source = model.doc["materials"][b.slot] if model and b.slot is not None else {}
            toon = source.get("extensions", {}).get("VRMC_materials_mtoon", {})
            name = b.mat_name or source.get("name", "")
            override = cfg.get("materials", {}).get(name, {})
            role = (
                override.get("role") or {1: "skin", 2: "eye", 3: "hair"}.get(mat.face.role) or role_for(name)
            )
            ident, specular, rough, width, color = STYLES[role]
            style = ToonStyle(
                ident,
                tuple(cfg.get("key", [0.14, 0.12, 0.105])),
                tuple(cfg.get("rim", [0.27, 0.38, 0.56])),
                override.get("giEqualizationFactor", toon.get("giEqualizationFactor", 0.9)),
                override.get("specular", specular),
                override.get("roughness", rough),
                cfg.get("faceSdf", 0.78),
                cfg.get("irisDepth", 0.12),
                cfg.get("scatter", 0.52),
                override.get("outlineFade", cfg.get("outlineFade", 0.12)),
                self.sampling.get("specularAA", 0.65),
                cfg.get("hairReflection", 0.0),
                cfg.get("skinTransmission", 0.0),
            )
            mat.style = ct.pointer(style)
            mat.images = [*b.mat.images, style]
            mat.anisotropy = override.get("anisotropy", 0.82 if role == "hair" else mat.anisotropy)
            if mat.mode == 4:
                mat.outline_width *= override.get("outlineWidth", width)
                if color or "outlineColor" in override:
                    mat.outline_color[:] = override.get("outlineColor", color)
            result.append(replace(b, mat=mat))
        return result

    def prepare(self, frame, batches, light):
        """常にフレーム0の空間でベイク。完了した記述子を全フレームで共有する。"""
        sc = self.scene
        with sc._lock:
            if self.ready:
                return
            if frame != 0:
                _, _, light, _, batches, _, _ = sc.frame_geometry(0)
            self.bounds = self.lighting.get("shadowBounds")
            occupied = [b.pos for b in batches if len(b.pos)]
            if self.bounds is None and occupied and light.get("shadowMap"):
                lo = np.min([p.min(axis=0) for p in occupied], axis=0)
                hi = np.max([p.max(axis=0) for p in occupied], axis=0)
                self.bounds = [(lo - 0.7).tolist(), (hi + 0.7).tolist()]
            static = [b for b in batches if b.glass is None and self.static(b.owner)]
            settings = {k: light[k] for k in ("direction", "color", "diffuse", "ambient")}
            settings["shadowMap"] = 0
            animated_sun = bool(sc.light.tracks or (sc.timeline and "light" in sc.timeline.groups))
            if animated_sun:
                settings.update(diffuse=0, ambient=0)
            # 舞台の動的照明とカメラ追従光をベイクしない。
            fixed = {
                src["id"]
                for src, vals in sc.lights
                if not vals.tracks and not (sc.timeline and ("lights", src["id"]) in sc.timeline.groups)
            }
            settings["lights"] = [l for l in light.get("lights", []) if l["id"] in fixed]
            digest = fingerprint([sc.scene_hash, sc.hashes, loaded_lib_sha256(), "v4.2"])
            self.bake_ids.clear()
            if sc.gi_probe_spec is not None:
                from gi_probe import bake_static_probe, probe_to_ibl_map

                spec = sc.gi_probe_spec
                positions = self.lighting.get("probes", [spec.get("position", [0, 1.5, 0])])
                maps = []
                for pos in positions:
                    probe = bake_static_probe(
                        static,
                        settings,
                        pos,
                        *self.box(),
                        face_size=spec.get("faceSize", 32),
                        cache_dir=spec.get("cacheDir", sc.bakes),
                        scene_key=digest,
                    )
                    maps.append(probe_to_ibl_map(probe))
                    self.bake_ids.append(probe["hash"])
                self.probes = combine_probes(maps)
                if self.dynamic_bounce:
                    opaque = [b for b in static if b.mat.cutoff != -2 and b.mat.mode != 4]
                    if opaque:
                        self.transport = Bounce(
                            opaque, maps, spec.get("faceSize", 32), fixed, animated_sun, self.dynamic_bounce
                        )
            for spec in self.lighting.get("lightmaps", []):
                lm, ident = bake_lightmap(static, settings, spec, sc.bakes, digest)
                self.maps[spec["node"]] = lm
                self.bake_ids.append(ident)
            self.ready = True

    def bind(self, frame, batches, light):
        self.prepare(frame, batches, light)
        if self.bounds is not None:
            light.setdefault("shadowBounds", self.bounds)
        light["shadowSoftness"] = self.lighting.get("shadowSoftness", 0.055)
        light["specularAA"] = self.sampling.get("specularAA", 0.65)
        if self.maps:
            for i, b in enumerate(batches):
                if b.owner in self.maps:
                    lm = self.maps[b.owner]
                    mat = type(b.mat).from_buffer_copy(b.mat)
                    mat.images = [*b.mat.images, lm]
                    mat.lightmap = ct.pointer(lm)
                    batches[i] = replace(b, mat=mat)
        if self.probes is not None:
            strength = self.scene.gi_probe_spec.get("intensity", 1.0)
            dynamic = self.transport.evaluate(light) if self.transport and strength else None
            return dynamic if dynamic is not None else self.probes, strength
        return None

    def bake(self):
        sc = self.scene
        sc.prepare_parallel()
        _, _, light, _, batches, _, _ = sc.frame_geometry(0)
        self.prepare(0, batches, light)
        return {
            "type": "v4",
            "status": "ready",
            "mipChains": len(self.mips.entries),
            "lightmaps": list(self.maps),
            "bakes": self.bake_ids,
        }

    def _exposures(self, batches):
        background = 2.0 ** self.finish.get("backgroundEV", 0.0)
        character = 2.0 ** self.finish.get("characterEV", 0.0)
        return np.array(
            [background] + [character if b.owner in self.actors else background for b in batches],
            dtype=np.float32,
        )

    def sample(self, time, panel=None, callouts=None, history=False):
        from motion_blur import CapturePost
        from scene_draw import AOV_DTYPE, draw_scene

        sc = self.scene
        state = {}
        index, shot, light, bg, batches, mvp, subjects = sc.frame_geometry(time, out_camera_state=state)
        cam, eye = state["camera"], state["eye"]
        if panel:
            cam, mvp = sc._panel_camera(panel, time)
            eye = cam["eye"]
        if history:
            # 現フレームの投影は固定。隣接フレームのサンプル位置だけをずらす。
            mvp = mvp.copy()
            # 履歴を1サンプルにするときは画素内の右下を取る。現フレームは従来の全サンプル。
            shift = -0.5 if self.single_history else 0.5
            mvp[0] += (shift / sc.w) * mvp[3]
            mvp[1] -= (shift / sc.h) * mvp[3]
        env, strength = sc._get_environment(time, batches, light)
        caps, ao = sc._resolve_capsule_ao()
        post = sc.post_at(time, camera=cam)
        raw = CapturePost(post)
        raw.needs_depth = not history and post.needs_depth
        capture = {"pixels": np.zeros((sc.h, sc.w), dtype=AOV_DTYPE)}
        surfaces = [b for b in batches if b.glass is None]
        separate_ev = self.finish.get("characterEV", 0) != self.finish.get("backgroundEV", 0)
        if separate_ev:
            capture["layer_exposure"] = self._exposures(batches)
        mattes = {}
        _, seen = draw_scene(
            batches,
            mvp,
            sc.w,
            sc.h,
            1 if history and self.single_history else sc.samples,
            bg,
            light,
            subjects,
            post=raw,
            frame=time,
            environment=env,
            environment_strength=strength,
            pixel_shading=sc.pixel_shading,
            ao_capsules=caps,
            ao_strength=ao,
            gtao=sc.gtao_spec,
            tier=self.tier,
            capture=capture,
            callouts=callouts,
            aov_mattes_spec=None if history else sc.aov_mattes_spec,
            out_mattes=mattes,
            volume_v3=sc._resolve_volume_v3(time, cam, eye_override=eye),
        )
        return Sample(
            time,
            index,
            shot,
            post,
            light,
            surfaces,
            mvp,
            raw.hdr,
            capture["pixels"],
            raw.depth,
            capture.get("subject"),
            mattes,
            seen,
        )

    def reproject(self, lib, cur, prev):
        from aov_export import _index_surface_batches, motion_samples

        sc = self.scene
        motion = motion_samples(
            cur.batches, cur.mvp, prev.batches, sc.w, sc.h, sc.samples, cur.time, cur.light.get("uvTime", 0.0)
        )
        if motion is None:
            return
        pixels, matched, _ = motion
        adjacent = {key: idx for idx, key, _ in _index_surface_batches(prev.batches)}
        lookup = np.zeros((len(matched), 2), np.int32)
        for i, (idx, key, _) in enumerate(_index_surface_batches(cur.batches), 1):
            if matched[i]:
                lookup[i] = (idx, adjacent[key])
        dst = np.empty_like(cur.hdr)
        # 隣接フレームで読み出すサブサンプルの中心に合わせる。
        offset = 0.5 if self.single_history else ((sc.samples - 1) // 2 + 0.5) / sc.samples
        projection = np.ascontiguousarray(prev.mvp, np.float64)
        lib.v4_temporal(
            dst.ctypes.data,
            cur.hdr.ctypes.data,
            prev.hdr.ctypes.data,
            cur.pixels.ctypes.data,
            prev.pixels.ctypes.data,
            pixels.ctypes.data,
            lookup.ctypes.data,
            len(lookup),
            projection.ctypes.data,
            sc.w,
            sc.h,
            offset,
            self.temporal,
        )
        cur.hdr = dst

    def apply_finish(self, lib, sample):
        cfg = self.finish
        if not cfg:
            return
        hdr = sample.hdr
        h, w = hdr.shape[:2]
        nodes, lights = cfg.get("bloomSources", {}), cfg.get("bloomLights", {})
        props = np.zeros((1 + len(sample.batches), 3), np.float32)
        props[:, 0] = self._exposures(sample.batches)
        for i, batch in enumerate(sample.batches, 1):
            if batch.mat.style and batch.mat.style.contents.role == STYLES["skin"][0]:
                props[i, 1] = 1.0
            props[i, 2] = nodes.get(batch.owner, 0.0)
        film = np.array(
            [
                cfg.get("saturation", 1.0),
                *cfg.get("tint", (1.0, 1.0, 1.0)),
                cfg.get("shoulder", 0.0),
                cfg.get("skinProtection", 0.0),
                cfg.get("airDensity", 0.0),
                cfg.get("airStart", 0.0),
                *cfg.get("airColor", (0.18, 0.24, 0.32)),
                cfg.get("bloomThreshold", 1.0),
            ],
            np.float32,
        )
        bright = np.empty_like(hdr) if nodes or lights else None
        if cfg.get("skinProtection") and any(s["op"] in ("grade", "lut") for s in sample.post.stages):
            sample.skin = np.empty((h, w), np.float32)
        lib.v4_finish(
            hdr.ctypes.data,
            bright.ctypes.data if bright is not None else None,
            sample.skin.ctypes.data if sample.skin is not None else None,
            sample.pixels.ctypes.data,
            props.ctypes.data,
            len(props),
            film.ctypes.data,
            w,
            h,
        )
        if bright is not None:
            for light in sample.light.get("lights", []):
                if lights.get(light["id"]):
                    add_light(bright, sample, light, lights[light["id"]])
            # post_bloom は強さ1で入力を散乱光に置き換える。
            if lib.post_bloom(bright.ctypes.data, w, h, cfg.get("bloomRadius", 0.045), 1.0, 0.0):
                raise MemoryError("発光バッファを確保できません")
            hdr += bright

    def render(self, frame, finishing=None, *, panel=None, callouts=None):
        from render import get_lib

        sc = self.scene
        lib = get_lib()
        times = sc.motion_blur.times(frame) if sc.motion_blur else [frame]
        visible = set()
        total = None
        for i, time in enumerate(times):
            cur = self.sample(time, panel, callouts)
            if self.temporal and frame > 0 and frame not in self.boundaries:
                self.reproject(lib, cur, self.sample(time - 1, panel, history=True))
            # 各時刻の露出と発光をその時刻の被写体で判定し、動く輪郭を保つ。
            self.apply_finish(lib, cur)
            visible.update(cur.seen)
            if total is None:
                total = cur.hdr
                masks = cur.mattes
                skin = cur.skin
                subject = cur.subject
            else:
                total += cur.hdr
                for name, matte in cur.mattes.items():
                    masks[name] += matte
                if skin is not None:
                    skin += cur.skin
                if subject is not None:
                    subject += cur.subject
            if i == len(times) // 2:
                central = cur
            del cur
        if len(times) > 1:
            for buf in [total, skin, subject, *masks.values()]:
                if buf is not None:
                    buf *= np.float32(1.0 / len(times))
        post = central.post
        if finishing is not None:
            post = post.for_master(*finishing)
        rgb = np.empty_like(total, np.uint8)
        post.apply(
            lib,
            total,
            rgb,
            frame,
            central.depth,
            central.mvp,
            tier=self.tier,
            callouts=callouts,
            subject_mask=subject,
            skin_mask=skin,
            aov_mattes=masks,
            distortion=0 if panel else self.distortion,
            hdr_only=bool(panel),
            letterbox=central.shot.get("letterbox") or sc.letterbox_spec,
        )
        if panel:
            return replace(central, hdr=total, skin=skin, mattes=masks, seen=visible)
        for node in reversed(sc.order):
            if node in visible and "parent" in sc.nodes[node]:
                visible.add(sc.nodes[node]["parent"])
        missing = set(central.shot.get("subjects", [])) - visible
        require(
            not missing,
            f"$.shots[{central.index}].subjects@{frame}",
            f"画面に見えない被写体: {sorted(missing)}",
        )
        return rgb


def add_light(bright, sample, light, gain):
    """投影した発光点を深度と照合し、隠れた照明のブルームを抑える。"""
    h, w = bright.shape[:2]
    pos = (np.asarray(light["start"]) + light["end"]) * 0.5 if light["type"] == "tube" else light["position"]
    x, y, _, z = sample.mvp @ [*pos, 1.0]
    if z <= 0 or abs(x) >= z or abs(y) >= z:
        return
    u, v = 0.5 * w * (1 + x / z), 0.5 * h * (1 - y / z)
    sigma = max(1.0, 0.011 * h)
    r = int(np.ceil(3 * sigma))
    region = np.s_[max(0, int(v) - r) : int(v) + r + 1, max(0, int(u) - r) : int(u) + r + 1]
    y, x = np.ogrid[:h, :w]
    d = (x[:, region[1]] + 0.5 - u) ** 2 + (y[region[0]] + 0.5 - v) ** 2
    pixels = sample.pixels[region]
    visible = (pixels["batch"] == 0) | (pixels["depth"] >= z - 0.035)
    strength = visible * np.exp(-0.5 * d / (sigma * sigma)) * gain * light["intensity"]
    bright[region] += strength[..., None] * light["color"]
