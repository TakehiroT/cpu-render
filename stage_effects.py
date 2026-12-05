"""連番LED、閉形式粒子軌道、足元限定の接地影をシーン幾何へ加える。"""

import hashlib
import io
import threading
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator
from PIL import Image

from lighting import MAX_LIGHTS
from render import Texture
from scene_draw import Batch, shape_material
from scene_io import read_json, require
from timeline import rational


# LEDテクスチャのsRGB値を光量に変換してから時間・空間平均を取る。
_SRGB = np.arange(256, dtype=np.float64) / 255
_LED_LINEAR = np.where(_SRGB <= 0.04045, _SRGB / 12.92, ((_SRGB + 0.055) / 1.055) ** 2.4)


def textured_material(pixels, *, alpha=False, strength=1.0):
    mat = shape_material("plane", [strength] * 3, [0] * 3, 0.999 if alpha else 1.0)
    mat.mode = 1
    mat.base_factor[3] = 1
    mat.images = [pixels]
    h, w = pixels.shape[:2]
    mat.base = Texture(pixels.ctypes.data, w, h, 33071, 33071)
    return mat


def radial(size=32):
    y, x = np.mgrid[:size, :size]
    distance = ((x + 0.5) / size * 2 - 1) ** 2 + ((y + 0.5) / size * 2 - 1) ** 2
    pixels = np.full((size, size, 4), 255, np.uint8)
    pixels[:, :, 3] = np.rint(np.maximum(0, 1 - distance) ** 2 * 255).astype(np.uint8)
    return pixels


class Screen:
    def __init__(self, scene, spec, index):
        self.spec = spec
        self.node = spec["node"]
        self.fps = scene.fps
        self.grid = scene.music_grid
        require(
            self.node in scene.shapes and scene.nodes[self.node]["shape"] == "plane",
            f"$.stageEffects.screens[{index}].node",
            "LEDにはplane形状ノードを指定してください",
        )
        self.uv = np.ascontiguousarray(
            scene.shapes[self.node].pos[:, [0, 2]] + 0.5, np.float32
        )
        self.images = []
        self.hashes = []
        self.cache = OrderedDict()
        self.filenames = spec.get("files", [])
        for name in self.filenames:
            path = scene.asset(name, f"$.stageEffects.screens[{index}].files")
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            require(
                digest == scene.hashes[name],
                "$.stageEffects.screens",
                "読み込み中にLED素材が更新されました",
            )
            self.hashes.append(digest)
            # 連番の復号は必要なコマだけ行う。保持件数はLRUで制限する。
            self.images.append(path)
        self.lock = threading.RLock()
        self.bounce = spec.get("bounce")
        self.band_cache = OrderedDict()
        self.light_ids = [f"led:{self.node}:{i}" for i in range(3)] if self.bounce is not None else []


    def selected(self, frame):
        if not self.images:
            return None
        offset = self.spec.get("offsetFrames", 0)
        index = int(frame / self.fps * self.spec.get("fps", self.fps)) + offset
        return (
            index % len(self.images)
            if self.spec.get("loop", True)
            else min(len(self.images) - 1, index)
        )

    def material(self, frame):
        selected = self.selected(frame)
        if selected is None:
            # 模様の位相は拍から直接求め、動画と同じ経路の発光テクスチャにする。
            size = self.spec.get("resolution", 64)
            y, x = np.mgrid[:size, :size]
            beat = float(self.grid.beat(rational(frame) / self.grid.fps))
            phase = (
                2
                * np.pi
                * (x / size * 4 + y / size * 2 - beat * self.spec.get("speed", 0.25))
            )
            pulse = (0.35 + 0.65 * (0.5 + 0.5 * np.sin(phase)))[:, :, None]
            color = np.asarray(self.spec.get("color", [0.1, 0.6, 1.0]))
            pixels = np.full((size, size, 4), 255, np.uint8)
            pixels[:, :, :3] = np.rint(pulse * color * 255).astype(np.uint8)
            return textured_material(pixels, strength=self.spec.get("strength", 2.0))
        with self.lock:
            if selected not in self.cache:
                source = self.images[selected].read_bytes()
                require(
                    hashlib.sha256(source).hexdigest() == self.hashes[selected],
                    "$.stageEffects.screens",
                    "描画中にLED素材が更新されました",
                )
                with Image.open(io.BytesIO(source)) as im:
                    pixels = np.array(im.convert("RGBA"), dtype=np.uint8)
                self.cache[selected] = textured_material(
                    pixels, strength=self.spec.get("strength", 1.0)
                )
                while len(self.cache) > 4:
                    self.cache.popitem(last=False)
            self.cache.move_to_end(selected)
            return self.cache[selected]

    def band_colors(self, frame):
        selected = self.selected(frame)
        key = selected if selected is not None else frame
        with self.lock:
            if key not in self.band_cache:
                pixels = self.material(frame).images[0]
                height, width = pixels.shape[:2]
                # 左中右それぞれ最大32×32点。細い画像でも空の帯を作らない。
                nx = min(32, max(1, width // 3))
                ny = min(32, height)
                u = (np.arange(3 * nx) + 0.5) / (3 * nx)
                v = (np.arange(ny) + 0.5) / ny
                rgb = pixels[(v * height).astype(int)[:, None], (u * width).astype(int), :3]
                self.band_cache[key] = _LED_LINEAR[rgb].reshape(ny, 3, nx, 3).mean(axis=(0, 2))
                # 最大窓64コマと次の新規サンプルを同時に保持する。
                if len(self.band_cache) > 65:
                    self.band_cache.popitem(last=False)
            self.band_cache.move_to_end(key)
            return self.band_cache[key]

    def lights(self, frame, transform):
        window = self.bounce.get("windowFrames", 8)
        colors = np.mean([self.band_colors(max(0, frame - i)) for i in range(window)], axis=0)
        strength = self.spec.get("strength", 1.0 if self.images else 2.0)
        intensity = self.bounce.get("intensity", 1.0) * strength / 3
        return [
            {
                "id": ident, "type": "point", "color": colors[i].tolist(),
                "position": (transform @ [(i - 1) / 3, 0, 0, 1])[:3].tolist(),
                "intensity": intensity, "range": self.bounce.get("range", 0),
            }
            for i, ident in enumerate(self.light_ids)
        ]

    def dependencies(self, frame):
        selected = self.selected(frame)
        if selected is None:
            return [self.spec, float(self.grid.beat(rational(frame) / self.grid.fps))]
        fixed = {k: v for k, v in self.spec.items() if k != "files"}
        return [fixed, self.hashes[selected], selected]


class Particles:
    def __init__(self, spec, fps, index):
        self.spec, self.fps = spec, fps
        self.owner = spec.get("id", f"particles-{index}")
        count = spec["count"]
        rng = np.random.Generator(np.random.PCG64(spec.get("seed", 0)))
        self.noise = rng.uniform(-1, 1, (count, 3))
        self.initial = rng.uniform(-0.5, 0.5, (count, 3)) * spec.get("area", [0, 0, 0])
        self.phase = rng.uniform(0, spec.get("lifetime", 2), count)
        self.angle = rng.uniform(0, 2 * np.pi, count)
        self.spin = rng.uniform(-4, 4, count)
        palette = np.asarray(
            spec.get("palette", [spec.get("color", [1, 0.7, 0.2])]), dtype=np.float32
        )
        self.colors = palette[rng.integers(0, len(palette), count)]
        self.mat = textured_material(
            radial()
            if spec.get("kind", "light") in ("light", "snow")
            else np.full((1, 1, 4), 255, np.uint8),
            alpha=True,
        )
        self.ids = (
            np.arange(count, dtype=np.uint32)[:, None] * 4
            + np.array([[0, 1, 2, 0, 2, 3]], np.uint32)
        ).reshape(-1, 3)
        self.uv = np.tile(
            np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32), (count, 1)
        )

    def state(self, frame):
        spec = self.spec
        t = (frame - spec.get("start", 0)) / self.fps
        life = spec.get("lifetime", 2.0)
        age = (
            (t + self.phase) % life
            if spec.get("loop", False)
            else np.full(len(self.phase), t)
        )
        velocity = np.asarray(spec.get("velocity", [0, 1, 0])) + self.noise * spec.get(
            "spread", [1, 1, 1]
        )
        position = (
            np.asarray(spec.get("origin", [0, 0, 0]))
            + self.initial
            + velocity * age[:, None]
            + 0.5 * np.asarray(spec.get("gravity", [0, -0.8, 0])) * age[:, None] ** 2
        )
        if spec.get("kind") == "snow":
            position[:, 0] += 0.1 * np.sin(age * 2 + self.angle)
        return position, age

    def batch(self, frame, mvp):
        spec = self.spec
        if frame < spec.get("start", 0) or frame >= spec.get("end", 2**31):
            return None
        position, age = self.state(frame)
        life = spec.get("lifetime", 2.0)
        alive = (age >= 0) & (age < life)
        if not np.any(alive):
            return None
        right = mvp[0, :3] / np.linalg.norm(mvp[0, :3])
        up = mvp[1, :3] / np.linalg.norm(mvp[1, :3])
        kind = spec.get("kind", "light")
        angle = (
            self.angle + self.spin * age if kind == "confetti" else np.zeros(len(age))
        )
        cosine, sine = np.cos(angle)[:, None], np.sin(angle)[:, None]
        size = spec.get("size", 0.015)
        horizontal = (cosine * right + sine * up) * size
        vertical = (-sine * right + cosine * up) * size
        if kind in ("rain", "spark"):
            horizontal *= 0.2
            vertical *= 4
        pos = (
            position[:, None, :]
            + horizontal[:, None, :] * np.array([-1, 1, 1, -1])[None, :, None]
            + vertical[:, None, :] * np.array([-1, -1, 1, 1])[None, :, None]
        )
        color = np.empty((len(age), 4), np.float32)
        color[:, :3] = self.colors * spec.get("emission", 1.0)
        color[:, 3] = (
            np.maximum(0, np.minimum(1, age * 12))
            * np.maximum(0, 1 - age / life)
            * alive
            * spec.get("opacity", 0.8)
        )
        normal = np.tile(-mvp[3, :3], (len(age) * 4, 1))
        return Batch(
            np.ascontiguousarray(pos.reshape(-1, 3)),
            np.ascontiguousarray(normal),
            self.uv,
            np.repeat(color, 4, axis=0),
            self.ids,
            self.mat,
            False,
            self.owner,
        )


class StageEffects:
    def __init__(self, scene):
        self.spec = scene.doc["stageEffects"]
        error = next(
            Draft202012Validator(
                read_json(Path(__file__).with_name("stage_effects.schema.json"))
            ).iter_errors(self.spec),
            None,
        )
        require(
            error is None,
            error.json_path if error else "$",
            error.message if error else "",
        )
        self.screens = [
            Screen(scene, s, i) for i, s in enumerate(self.spec.get("screens", []))
        ]
        require(
            len({s.node for s in self.screens}) == len(self.screens),
            "$.stageEffects.screens",
            "LEDノードは一意に指定してください",
        )
        self.emitters = [screen for screen in self.screens if screen.bounce is not None]
        all_ids = [spec["id"] for spec, _ in scene.lights]
        all_ids.extend(ident for screen in self.emitters for ident in screen.light_ids)
        require(len(all_ids) <= MAX_LIGHTS, "$.stageEffects.screens",
                f"LED連動光を含めてライトは{MAX_LIGHTS}灯までです")
        require(len(all_ids) == len(set(all_ids)), "$.stageEffects.screens",
                "LED連動光と既存ライトのidが重複しています")
        self.particles = [
            Particles(s, scene.fps, i)
            for i, s in enumerate(self.spec.get("particles", []))
        ]
        require(
            len({p.owner for p in self.particles}) == len(self.particles),
            "$.stageEffects.particles",
            "粒子idは一意に指定してください",
        )
        self.contacts = []
        for spec in self.spec.get("contactShadows", []):
            key = spec["actor"]
            require(
                key in scene.node_models,
                "$.stageEffects.contactShadows.actor",
                "接地影にはモデルノードを指定してください",
            )
            bones = scene.bones(scene.node_models[key])
            for side in ("left", "right"):
                names = [side + p for p in ("Foot", "Toes") if side + p in bones]
                require(
                    bool(names),
                    "$.stageEffects.contactShadows.actor",
                    "足先のヒューマノイドボーンが必要です",
                )
                points = []
                for name in names:
                    i = bones[name]["node"]
                    bind = scene.node_models[key].world[i]
                    point = bind[:, 3].copy()
                    point[1] = 0
                    points.append((i, np.linalg.solve(bind, point)))
                self.contacts.append((key, spec, points))
        pixels = radial(64)
        pixels[:, :, :3] = 0
        self.contact_mat = textured_material(pixels, alpha=True)
        self.contact_ids = np.array([[0, 1, 2], [0, 2, 3]], np.uint32)
        self.contact_uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)

    def dependencies(self, frame):
        return {
            "screens": [s.dependencies(frame) for s in self.screens],
            "particles": [
                p.spec
                for p in self.particles
                if p.spec.get("start", 0) <= frame < p.spec.get("end", 2**31)
            ],
            "contacts": self.spec.get("contactShadows", []),
            "frame": frame if self.particles else None,
        }

    def augment(self, frame, batches, transforms, mvp, actors):
        result = list(batches)
        for screen in self.screens:
            mat = screen.material(frame)
            result = [
                replace(b, mat=mat, uv=screen.uv) if b.owner == screen.node else b
                for b in result
            ]
        for particle in self.particles:
            batch = particle.batch(frame, mvp)
            if batch is not None:
                result.append(batch)
        for key, spec, points in self.contacts:
            if key not in actors:
                continue
            pose, placement = actors[key]
            world_points = [(placement @ pose[i] @ point)[:3] for i, point in points]
            point = min(world_points, key=lambda v: v[1])
            floor = spec.get("groundY", 0.0)
            reach = spec.get("height", 0.15)
            distance = point[1] - floor
            if not -0.02 <= distance < reach:
                continue
            radius = spec.get("radius", 0.15)
            center = np.array([point[0], floor + 0.001, point[2]])
            pos = center + np.array(
                [
                    [-radius, 0, -radius],
                    [radius, 0, -radius],
                    [radius, 0, radius],
                    [-radius, 0, radius],
                ]
            )
            colors = np.ones((4, 4), np.float32)
            colors[:, 3] = spec.get("strength", 0.5) * (1 - max(0, distance) / reach)
            result.append(
                Batch(
                    np.ascontiguousarray(pos),
                    np.tile([0.0, 1.0, 0.0], (4, 1)),
                    self.contact_uv,
                    colors,
                    self.contact_ids,
                    self.contact_mat,
                    False,
                    key + "-contact",
                )
            )
        return result
