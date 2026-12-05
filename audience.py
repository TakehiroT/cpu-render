"""共有トポロジーのCPUインスタンスを3バッチへまとめ、観客とペンライトを描く。"""
import numpy as np

from scene_draw import Batch, shape_material
from scene_io import require
from timeline import rational


def repeated_ids(indices, vertices, count):
    return np.ascontiguousarray((np.arange(count, dtype=np.uint32)[:, None, None] * vertices
                                + np.asarray(indices, np.uint32)[None]).reshape(-1, 3))


class Audience:
    def __init__(self, scene):
        self.spec = scene.doc["audience"]
        self.grid = scene.music_grid
        spec = self.spec
        owners = {"audience-body", "audience-arms", "audience-penlights"}
        existing = set(scene.nodes)
        if scene.stage_effects is not None:
            existing.update(p.owner for p in scene.stage_effects.particles)
            existing.update(key + "-contact" for key, _, _ in scene.stage_effects.contacts)
        require(not owners & existing, "$.audience", "観客用の所有者名audience-body/arms/penlightsが重複しています")
        rows, columns = spec.get("rows", 8), spec.get("columns", 32)
        count = spec.get("count", rows * columns)
        require(count <= min(10000, rows * columns), "$.audience.count", "観客数はrows×columns以下かつ10000人以下にしてください")
        self.count = count
        rng = np.random.Generator(np.random.PCG64(spec.get("seed", 0)))
        spacing = spec.get("spacing", [.55, .75])
        self.origins = np.column_stack(((np.arange(count) % columns - (columns - 1) * .5) * spacing[0],
                                       np.zeros(count), np.arange(count) // columns * spacing[1] * spec.get("rowDirection", -1)))
        self.origins += np.asarray(spec.get("origin", [0, 0, -5]))
        jitter = rng.uniform(-1, 1, (count, 2)) * min(spacing) * .12
        self.origins[:, [0, 2]] += jitter
        self.phases = rng.uniform(0, 2 * np.pi, count)
        self.heights = spec.get("height", 1.35) * rng.uniform(.9, 1.1, count)
        palette = np.asarray(spec.get("palette", [[.1, .8, 1], [1, .1, .5], [.5, .2, 1]]))
        self.colors = palette[rng.integers(0, len(palette), count)]
        self.mat = shape_material("plane", [1, 1, 1], [0, 0, 0], 1)
        self.mat.mode = 1
        torso = np.array([[-.17, 0], [.17, 0], [.22, .68], [.13, .84], [-.13, .84], [-.22, .68]])
        angle = np.arange(9) * 2 * np.pi / 8
        head = np.column_stack((np.cos(angle[:8]) * .135, .965 + np.sin(angle[:8]) * .135))
        self.body = np.vstack([torso, head])
        ids = [[0, i, i + 1] for i in range(1, 5)] + [[6, 6 + i, 6 + i + 1] for i in range(1, 7)]
        self.body_ids = repeated_ids(ids, len(self.body), count)
        self.quad_ids = repeated_ids([[0, 1, 2], [0, 2, 3]], 4, count)
        self.body_uv = np.zeros((count * len(self.body), 2), np.float32)
        self.quad_uv = np.zeros((count * 4, 2), np.float32)
        body_color = np.asarray(spec.get("color", [.012, .015, .025]), np.float32)
        self.body_color = np.tile([*body_color, 1], (count * len(self.body), 1)).astype(np.float32)
        self.arm_color = np.tile([*body_color, 1], (count * 4, 1)).astype(np.float32)

    def batches(self, frame, mvp):
        spec = self.spec
        beat = float(self.grid.beat(rational(frame) / self.grid.fps))
        right = mvp[0, :3].copy()
        right[1] = 0
        right /= max(1e-12, np.linalg.norm(right))
        up = np.array([0., 1., 0.])
        normal = np.cross(right, up)
        body = self.origins[:, None] + self.heights[:, None, None] * (
            self.body[None, :, :1] * right + self.body[None, :, 1:] * up)
        phase = beat * 2 * np.pi * spec.get("waveRate", .5) + self.phases
        angle = np.sin(phase) * spec.get("amplitude", .45)
        shoulder = self.origins + self.heights[:, None] * (.14 * right + .74 * up)
        axis = np.sin(angle)[:, None] * right + np.cos(angle)[:, None] * up
        hand = shoulder + axis * self.heights[:, None] * .5
        top = hand + axis * spec.get("penlightLength", .22)
        def quad(start, end, width):
            side = np.cos(angle)[:, None] * right - np.sin(angle)[:, None] * up
            side *= width
            return np.ascontiguousarray(np.stack([start - side, start + side, end + side, end - side], axis=1).reshape(-1, 3))
        body = np.ascontiguousarray(body.reshape(-1, 3))
        arm = quad(shoulder, hand, .035)
        lights = quad(hand, top, spec.get("penlightWidth", .018))
        pulse = .7 + .3 * np.cos(beat * 2 * np.pi + self.phases * .08)
        colors = np.ones((self.count, 4), np.float32)
        colors[:, :3] = self.colors * pulse[:, None] * spec.get("strength", 3.)
        def batch(vertices, uv, color, ids, owner):
            return Batch(vertices, np.tile(normal, (len(vertices), 1)), uv, color, ids,
                         self.mat, False, owner)
        return [batch(body, self.body_uv, self.body_color, self.body_ids, "audience-body"),
                batch(arm, self.quad_uv, self.arm_color, self.quad_ids, "audience-arms"),
                batch(lights, self.quad_uv, np.repeat(colors, 4, axis=0), self.quad_ids, "audience-penlights")]

    def dependencies(self, frame):
        return [self.spec, float(self.grid.beat(rational(frame) / self.grid.fps))]
