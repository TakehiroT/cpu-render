"""SophiaにダンスBVHを転送し、自作ラスタライザの連続フレームをMP4にする。"""

import argparse
import ctypes as ct
import itertools
import json
from pathlib import Path

import numpy as np

from director import direct, iris_nodes
from gltf import Model
from motion import BVH, Retarget
from render import (
    BatchDesc,
    SceneRenderParams,
    camera,
    get_lib,
    material,
)
from scene import render
from scene_output import staged_outputs


class DanceFrames:
    def __init__(self, model, bvh, start, width, height, samples, springs=None):
        self.model = model
        self.springs = springs
        model.preload_images()
        self.bvh = bvh
        self.start = start
        self.rig = Retarget(model, bvh.pose(0))
        self.origin = bvh.pose(start)["Hips"][:3, 3]
        self.w, self.h, self.samples = width, height, samples
        self.eyes = iris_nodes(model)
        self.mats = {}
        self.margins, self.wide_margins, self.eye_counts = [], [], []

    def draw(self, raster, batches, mvp, measured_nodes=()):
        ranges = {}
        first = 0
        for pos, normal, uv, color, ids, mid, node, mirror in batches:
            if mid not in self.mats:
                self.mats[mid] = material(
                    self.model,
                    self.model.doc["materials"][mid] if mid is not None else {},
                )
            raster.draw(
                pos @ mvp[:, :3].T + mvp[:, 3],
                normal,
                uv,
                color,
                ids,
                self.mats[mid],
                first,
                mirror,
            )
            if node in measured_nodes:
                begin = ranges.get(node, (first, first))[0]
                ranges[node] = (begin, first + len(ids))
            first += len(ids)
        return list(ranges.values())

    def pixels(self, frame, offset, camera_matrix, size):
        worlds = self.rig.pose(self.bvh.pose(self.start + frame), self.origin)
        if self.springs is not None:
            worlds = self.springs.apply(frame, worlds)
        mvp = camera_matrix.copy()
        mvp[:, 3] += offset * mvp[:, 1]
        batches = list(self.model.primitives(worlds))
        measured_nodes = self.eyes if size == "顔アップ" else ()
        descs = (BatchDesc * len(batches))()
        ranges = {}
        keep = []
        first = 0
        for idx, (pos, normal, uv, color, ids, mid, node, mirror) in enumerate(batches):
            if mid not in self.mats:
                self.mats[mid] = material(
                    self.model,
                    self.model.doc["materials"][mid] if mid is not None else {},
                )
            pos_c = np.ascontiguousarray(pos, np.float64)
            nrm_c = np.ascontiguousarray(normal, np.float64)
            uv_c = (
                uv
                if (uv.dtype == np.float32 and uv.flags.c_contiguous)
                else np.ascontiguousarray(uv, np.float32)
            )
            col_c = (
                color
                if (color.dtype == np.float32 and color.flags.c_contiguous)
                else np.ascontiguousarray(color, np.float32)
            )
            ids_c = (
                ids
                if (ids.dtype == np.uint32 and ids.flags.c_contiguous)
                else np.ascontiguousarray(ids, np.uint32)
            )
            keep.extend((pos_c, nrm_c, uv_c, col_c, ids_c))
            d = descs[idx]
            d.pos = pos_c.ctypes.data
            d.normal = nrm_c.ctypes.data
            d.uv = uv_c.ctypes.data
            d.color = col_c.ctypes.data
            d.indices = ids_c.ctypes.data
            d.n_verts = len(pos_c)
            d.n_tris = len(ids_c)
            d.first_id = first
            d.owner_idx = 0
            d.mirrored = int(mirror)
            d.mat = ct.pointer(self.mats[mid])
            if node in measured_nodes:
                begin = ranges.get(node, (first, first))[0]
                ranges[node] = (begin, first + len(ids_c))
            first += len(ids_c)

        ss = self.samples
        tw, th = self.w * ss, self.h * ss
        rgb = np.empty((self.h, self.w, 3), np.uint8)
        full_ids = np.empty((th, tw), np.int32)
        params = SceneRenderParams()
        params.out_width = self.w
        params.out_height = self.h
        params.ss = ss
        params.background[:] = (0.038, 0.054, 0.082)
        params.light[:] = (-0.38, 0.60, 0.704)
        params.light_color[:] = (1.0, 1.0, 1.0)
        params.ambient = 0.45
        params.diffuse = 0.55
        params.mvp[:] = np.ascontiguousarray(mvp, np.float64).ravel()
        params.batches = descs
        params.num_batches = len(batches)
        params.num_owners = 1
        params.do_blend = 0
        params.probe_owner_idx = -1
        params.out_rgb_u8 = rgb.ctypes.data
        params.out_full_ids = full_ids.ctypes.data
        if get_lib().render_scene_tiled(ct.byref(params)) != 0:
            raise ValueError("描画コアへの頂点・三角形入力が不正です")
        if size == "顔アップ":
            visible = (
                min(
                    (int(((full_ids >= a) & (full_ids < b)).sum()) for a, b in ranges.values()),
                    default=0,
                )
                / ss**2
            )
            self.eye_counts.append(visible)
        covered = full_ids >= 0
        xs = np.flatnonzero(covered.any(axis=0))
        ys = np.flatnonzero(covered.any(axis=1))
        if not len(xs):
            raise ValueError("空の描画フレームです")
        margin = min(
            xs[0],
            ys[0],
            tw - 1 - xs[-1],
            th - 1 - ys[-1],
        )
        margin_px = int(margin) // ss
        self.margins.append(margin_px)
        if size == "全身":
            self.wide_margins.append(margin_px)
        return rgb


def prepare(args, edit=None):
    if any(n < 2 or n % 2 for n in (args.width, args.height)):
        raise ValueError("MP4出力には偶数の正の幅・高さが必要です")
    bvh = BVH(args.bvh)
    start = args.start_frame - 1
    if start < 0 or args.frames < 1 or start + args.frames > len(bvh.frames):
        raise ValueError("指定した区間がBVHのフレーム範囲外です")
    model = Model(args.model)
    painter = DanceFrames(model, bvh, start, args.width, args.height, args.samples)
    rig = painter.rig
    sources = [bvh.pose(i) for i in range(start, start + args.frames)]
    poses = [rig.pose(p, sources[0]["Hips"][:3, 3]) for p in sources]
    feet = [f"{part}_{side}" for part in ("Foot", "Toes") for side in ("L", "R")]
    heights = np.array([min(p[n][1, 3] for n in feet) for p in sources])
    lifts = np.maximum(0, (heights - heights.min()) * rig.scale - 0.015)
    boots = {
        i for i in model.world if model.doc["nodes"][i].get("name") == "Body_Boots_LR"
    }
    if not boots:
        raise ValueError("Sophiaの靴メッシュが必要です")
    # 各姿勢の靴底で高さを補正し、カメラに渡す全頂点の範囲を記録する。
    corners = []
    offsets = []
    for worlds, lift in zip(poses, lifts):
        bounds = []
        soles = []
        for pos, _, _, _, _, _, node, _ in model.primitives(worlds):
            bounds.extend([pos.min(axis=0), pos.max(axis=0)])
            if node in boots:
                soles.append(pos[:, 1].min())
        offset = lift - min(soles)
        offsets.append(offset)
        bounds = np.asarray(bounds)
        bounds[:, 1] += offset
        corners.extend(itertools.product(*zip(bounds.min(axis=0), bounds.max(axis=0))))
    boxes = np.asarray(corners).reshape(-1, 8, 3)
    aspect = args.width / args.height
    shots = []
    models = []
    if (args.auto_camera or edit is not None) and len(poses) > 1:
        cameras, shots, models = direct(
            model,
            rig,
            poses,
            offsets,
            boxes,
            bvh.step,
            args.yaw,
            aspect,
            painter.draw,
            edit,
        )
    else:
        points = boxes.reshape(-1, 3)
        center = (points.min(axis=0) + points.max(axis=0)) / 2
        cameras = [camera(points, center, aspect, args.yaw, False)] * len(poses)
    plan = {
        "version": 1,
        "resolution": [args.width, args.height],
        "samples": args.samples,
        "source_start_frame": args.start_frame,
        "frames": args.frames,
        "fps": 1 / bvh.step,
        "assets": {
            name: {"path": str(path.resolve()), "sha256": digest}
            for name, path, digest in [
                ("model", args.model, model.source_hash),
                ("bvh", args.bvh, bvh.source_hash),
            ]
        },
        "shots": shots or [{"start": 0, "end": args.frames, "size": "全身", "yaw_offset_deg": 0}],
        "models": models,
        "camera": np.asarray(cameras).tolist(),
        "ground": offsets,
        "mapped_bones": len(rig.nodes),
        "peak_sole_height_m": float(lifts.max()),
    }
    return plan, painter


def run(args):
    from dance_take import Take

    if args.out.suffix.lower() != ".mp4":
        raise ValueError("出力にはMP4を指定してください")
    plan, painter = prepare(args)
    take = Take(plan, Path.cwd(), painter)
    with staged_outputs([args.out]) as staged:
        render(take, staged[0])
    result = {
        key: plan[key]
        for key in ("frames", "fps", "mapped_bones", "peak_sole_height_m")
    }
    result["minimum_margin_px"] = min(painter.margins)
    if args.auto_camera and args.frames > 1:
        result.update(
            shots=plan["shots"],
            models=plan["models"],
            minimum_full_body_margin_px=min(painter.wide_margins, default=None),
            minimum_close_iris_pixels_per_eye=min(painter.eye_counts, default=None),
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("bvh", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start-frame", type=int, default=2040, help="1始まり")
    parser.add_argument("--frames", type=int, default=90)
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--height", type=int, default=960)
    parser.add_argument("--samples", type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument("--yaw", type=float, default=4)
    parser.add_argument(
        "--auto-camera",
        action="store_true",
        help="動きを解析してFableが3画角の編集表を作成",
    )
    print(json.dumps(run(parser.parse_args()), ensure_ascii=False))
