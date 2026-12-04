"""ダンスの編集を固定し、同じ完成画でプレビュー・再開・部分修正する。"""

import argparse
import hashlib
import html
import json
import math
import os
import resource
import sqlite3
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote

import numpy as np
from PIL import ImageFile

from dance import DanceFrames, prepare
from dance_qa import MotionReview, review_page
from frame_cache import FrameCache, fingerprint, renderer_version
from gltf import Model
from motion import BVH, Retarget
from review import Input
from scene import render
from scene_io import read_json
from scene_output import staged_outputs
from spring_bone import Bake, Rig, bake_key
from spring_bone import options as spring_options


def interval(value):
    try:
        a, b = map(int, value.split(":"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("区間は start:end で指定してください") from exc
    if not 0 <= a < b:
        raise argparse.ArgumentTypeError("区間の開始または終了が不正です")
    return a, b


def check_shots(shots, frames):
    cursor = 0
    for shot in shots:
        if (
            shot["start"] != cursor
            or type(shot["end"]) is not int
            or not cursor < shot["end"] <= frames
            or shot["size"] not in ("顔アップ", "バストアップ", "全身")
        ):
            raise ValueError("カットは先頭から末尾まで連続する編集表にしてください")
        cursor = shot["end"]
    if cursor != frames:
        raise ValueError("編集表の末尾が素材の長さと一致しません")


def memory_estimate(model, bvh, width, height, samples, preparing=0):
    # 展開前の画像ヘッダからRGBAの常駐量を見積もる。圧縮ファイルの大きさだけでは不足する。
    with model.open("rb") as stream:
        magic, version, _, length, kind = struct.unpack("<4sIII4s", stream.read(20))
        if (magic, version, kind) != (b"glTF", 2, b"JSON"):
            raise ValueError("埋め込みGLB 2.0が必要です")
        doc = json.loads(stream.read(length))
        stream.read(8)
        origin = stream.tell()
        sizes = {}
        retained = 0
        for mat in doc.get("materials", []):
            toon = mat.get("extensions", {}).get("VRMC_materials_mtoon", {})
            refs = (
                mat.get("pbrMetallicRoughness", {}).get("baseColorTexture"),
                mat.get("emissiveTexture"),
                toon.get("shadeMultiplyTexture"),
            )
            images = {
                doc["textures"][ref["index"]]["source"]
                for ref in refs
                if ref is not None
            }
            for image in images:
                if image not in sizes:
                    view = doc["bufferViews"][doc["images"][image]["bufferView"]]
                    stream.seek(origin + view.get("byteOffset", 0))
                    remaining = view["byteLength"]
                    header = ImageFile.Parser()
                    while remaining and not header.image:
                        data = stream.read(min(8192, remaining))
                        if not data:
                            break
                        header.feed(data)
                        remaining -= len(data)
                    if not header.image:
                        raise ValueError("テクスチャの解像度を取得できません")
                    sizes[image] = header.image.width * header.image.height * 4
                retained += sizes[image]
    largest_mesh = max(
        (a["count"] for a in doc.get("accessors", []) if a["type"] == "VEC3"), default=0
    )
    render_bytes = width * height * (32 * samples**2 + 16)
    working = (
        model.stat().st_size
        + retained
        + 3 * max(sizes.values(), default=0)
        + largest_mesh * 768
        + bvh.stat().st_size * 12
        + render_bytes
        + preparing * (len(doc.get("nodes", [])) + 128) * 512
        + 192 * 1024**2
    )
    return math.ceil(working / 1024**2)


def peak_rss_mib():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / (1024**2 if sys.platform == "darwin" else 1024), 1)


def budget_check(estimate, limit):
    if limit is not None and estimate > limit:
        raise ValueError(f"概算 {estimate} MiB がメモリ予算 {limit} MiB を超えます")


def save(path, doc):
    path.write_text(
        json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def distinct(outputs, inputs):
    resolved = [p.resolve() for p in outputs]
    if len(set(resolved)) != len(outputs) or set(resolved) & {
        p.resolve() for p in inputs
    }:
        raise ValueError("入力・キャッシュ・各出力は別のパスにしてください")


class Take:
    def __init__(self, doc, directory, painter=None, bakes=None):
        self.doc = doc
        self.bakes = directory / ".cpu-render" / "bakes" if bakes is None else bakes
        self.w, self.h = doc["resolution"]
        self.frames, self.fps = doc["frames"], doc["fps"]
        self.samples = doc["samples"]
        if (
            doc["version"] != 1
            or type(self.frames) is not int
            or self.frames < 1
            or not math.isfinite(self.fps)
            or self.fps <= 0
            or self.samples not in (1, 2, 3, 4)
            or type(doc["source_start_frame"]) is not int
            or doc["source_start_frame"] < 1
            or any(
                type(n) is not int or n < 2 or n % 2 or n * self.samples > 16384
                for n in (self.w, self.h)
            )
        ):
            raise ValueError("テイクのバージョン・時間・描画設定が不正です")
        self.paths = {k: directory / doc["assets"][k]["path"] for k in ("model", "bvh")}
        self.camera = np.asarray(doc["camera"], dtype=np.float64)
        ground = np.asarray(doc["ground"], dtype=np.float64)
        if (
            self.camera.shape != (self.frames, 4, 4)
            or ground.shape != (self.frames,)
            or not np.isfinite(self.camera).all()
            or not np.isfinite(ground).all()
        ):
            raise ValueError("全コマの有限なカメラと接地補正が必要です")
        self.shots = doc["shots"]
        check_shots(self.shots, self.frames)
        self.sizes = [
            s["size"] for s in self.shots for _ in range(s["start"], s["end"])
        ]
        self.blackouts = doc.get("blackouts", [])
        if any(
            len(r) != 2
            or any(type(n) is not int for n in r)
            or not 0 <= r[0] < r[1] <= self.frames
            for r in self.blackouts
        ):
            raise ValueError("暗転はテイク内の半開区間で指定してください")
        self.painter = painter
        self.spring_spec = self.spring_key = None
        if doc.get("spring_bone") is not None:
            # カメラ・カット・解像度を含めないので、撮り直してもベイクは使い回せる。
            self.spring_spec = spring_options(doc["spring_bone"], self.fps)
            self.spring_key = bake_key(
                doc["assets"]["model"]["sha256"],
                self.spring_spec,
                self.fps,
                self.frames,
                [
                    "take",
                    doc["assets"]["bvh"]["sha256"],
                    doc["source_start_frame"],
                    doc["ground"],
                ],
            )
        self.base = fingerprint(
            [
                "dance-v1",
                renderer_version(),
                self.w,
                self.h,
                self.samples,
                doc["source_start_frame"],
                [doc["assets"][k]["sha256"] for k in ("model", "bvh")],
            ]
            + ([self.spring_key] if self.spring_key else [])
        )

    def check_assets(self):
        for key, path in self.paths.items():
            with path.open("rb") as stream:
                if (
                    hashlib.file_digest(stream, "sha256").hexdigest()
                    != self.doc["assets"][key]["sha256"]
                ):
                    raise ValueError(f"固定した素材と内容が違います: {path}")

    def key(self, frame):
        return fingerprint(
            [self.base, frame, self.doc["ground"][frame], self.camera[frame]]
        )

    def audio_args(self):
        return []

    def load(self):
        model, bvh = Model(self.paths["model"]), BVH(self.paths["bvh"])
        if (
            model.source_hash != self.doc["assets"]["model"]["sha256"]
            or bvh.source_hash != self.doc["assets"]["bvh"]["sha256"]
        ):
            raise ValueError("描画前に素材が変更されました")
        start = self.doc["source_start_frame"] - 1
        if start + self.frames > len(bvh.frames):
            raise ValueError("BVHの末尾を超えています")
        return model, bvh, start

    def spring(self, model):
        if self.spring_key is None:
            return None
        return Bake(
            model, self.spring_key, self.spring_spec, self.fps, self.frames, self.bakes
        )

    def bake(self, **limits):
        """SpringBoneをテイクの先頭から積分して保存する。指定がなければ何もしない。"""
        if self.spring_key is None:
            return []
        model, bvh, start = self.load()
        rig = Retarget(model, bvh.pose(0))
        origin = bvh.pose(start)["Hips"][:3, 3]

        def sample(frame):
            placement = np.eye(4)
            # 配置は慣性の計算用。ベイクが保存するのは関節のローカル回転だけ。
            placement[1, 3] = self.doc["ground"][frame]
            return placement, rig.pose(bvh.pose(start + frame), origin)

        return [{"node": "take"} | self.spring(model).bake(sample, **limits)]

    def frame(self, frame):
        if self.painter is None:
            model, bvh, start = self.load()
            self.painter = DanceFrames(
                model, bvh, start, self.w, self.h, self.samples, self.spring(model)
            )
        return self.painter.pixels(
            frame, self.doc["ground"][frame], self.camera[frame], self.sizes[frame]
        )


def write_take(path, doc, paths):
    distinct([path], list(paths.values()))
    doc["assets"] = {
        k: dict(
            doc["assets"][k], path=os.path.relpath(p.resolve(), path.resolve().parent)
        )
        for k, p in paths.items()
    }
    with staged_outputs([path]) as staged:
        save(staged[0], doc)


def run(args):
    if args.command == "prepare":
        inputs = [args.model, args.bvh] + ([args.edit] if args.edit else [])
        distinct([args.out], inputs)
        estimate = memory_estimate(
            args.model, args.bvh, args.width, args.height, args.samples, args.frames
        )
        budget_check(estimate, args.memory_mib)
        edit = None
        if args.edit:
            old = read_json(args.edit)
            check_shots(old["shots"], args.frames)
            if old.get("source_start_frame", args.start_frame) != args.start_frame:
                raise ValueError("編集表のBVH開始位置が一致しません")
            edit = (old["shots"], old.get("models", []))
        doc, painter = prepare(args, edit)
        if args.spring_bone:
            Rig(painter.model)
            doc["spring_bone"] = spring_options(True, doc["fps"])
        write_take(args.out, doc, {"model": args.model, "bvh": args.bvh})
        return {
            "frames": doc["frames"],
            "shots": len(doc["shots"]),
            "estimated_mib": estimate,
            "peak_rss_mib": peak_rss_mib(),
        }

    doc = read_json(args.take)
    take = Take(doc, args.take.resolve().parent, bakes=getattr(args, "bakes", None))
    if args.command == "revise":
        distinct([args.out], [args.take, *take.paths.values()])
        if (
            not 0 <= args.shot < len(take.shots)
            or not math.isfinite(args.scale)
            or args.scale <= 0
        ):
            raise ValueError("カット番号または拡大率が不正です")
        shot = take.shots[args.shot]
        take.camera[shot["start"] : shot["end"], :2, :] *= args.scale
        doc["camera"] = take.camera.tolist()
        write_take(args.out, doc, take.paths)
        return {"changed_shot": args.shot, "range": [shot["start"], shot["end"]]}
    if args.command == "audit":
        if args.html:
            distinct([args.html], [args.take, args.video, *take.paths.values()])
        media = Input(args.video)
        if (media.w, media.h, media.frames) != (take.w, take.h, take.frames):
            raise ValueError("検査映像の解像度またはコマ数がテイクと異なります")
        if media.pts is None or any(
            abs(float(t - media.pts[0]) * take.fps - i) > 0.05
            for i, t in enumerate(media.pts)
        ):
            raise ValueError("動画の表示時刻とテイクのfpsが一致しません")
        qa = MotionReview(take.shots, take.blackouts)
        with media.decode() as pipe:
            for frame in range(take.frames):
                data = pipe.read(take.w * take.h * 8)
                rgba = np.frombuffer(data, "<u2").reshape(take.h, take.w, 4)
                qa.inspect(frame, (rgba[:, :, :3] >> 8).astype(np.uint8))
        if args.html:
            url = html.escape(
                quote(os.path.relpath(args.video.resolve(), args.html.resolve().parent))
            )
            with staged_outputs([args.html]) as staged:
                staged[0].write_text(
                    review_page(url, take.fps, take.frames, qa.findings)
                )
        return {
            "ok": not any(f["severity"] == "error" for f in qa.findings),
            "frames": take.frames,
            "findings": qa.findings,
        }
    take.check_assets()
    a, b = args.range or (0, take.frames)
    if b > take.frames:
        raise ValueError("区間がテイクの末尾を超えています")
    estimate = memory_estimate(
        take.paths["model"], take.paths["bvh"], take.w, take.h, take.samples
    )
    budget_check(estimate, args.memory_mib)
    report = {
        "range": [a, b],
        "fps": take.fps,
        "resolution": [take.w, take.h],
        "estimated_mib": estimate,
        "workers": 1,
        "take_sha256": fingerprint(doc),
    }
    planning = args.command == "plan"
    inputs = [args.take, *take.paths.values()]
    outputs = [args.cache]
    if not planning:
        if args.out.suffix.lower() != ".mp4":
            raise ValueError("出力にはMP4を指定してください")
        manifest = args.manifest or args.out.with_suffix(".manifest.json")
        outputs.extend([args.out, manifest])
        if args.loop_html:
            outputs.append(args.loop_html)
    distinct(outputs, inputs)
    qa = MotionReview(take.shots, take.blackouts)
    with FrameCache(args.cache, take, frame_key=take.key, readonly=planning) as cache:
        if planning:
            for frame in range(a, b):
                cache.fetch(frame, frame_error=qa.frame_error)
            return report | {"cache": cache.stats()}

        def get_frame(index):
            frame = a + index
            rgb = cache.fetch(frame, frame_error=qa.frame_error)
            qa.inspect(frame, rgb)
            return rgb

        view = SimpleNamespace(
            w=take.w, h=take.h, fps=take.fps, frames=b - a, audio_args=take.audio_args
        )
        with staged_outputs(outputs[1:]) as staged:
            hashes = render(view, staged[0], get_frame)
            take.check_assets()
            report.update(
                cache=cache.stats(),
                findings=qa.findings,
                rgb_sha256=hashes,
                peak_rss_mib=peak_rss_mib(),
            )
            save(staged[1], report)
            if args.loop_html:
                url = html.escape(
                    quote(
                        os.path.relpath(
                            args.out.resolve(), args.loop_html.resolve().parent
                        )
                    )
                )
                staged[2].write_text(
                    f'<!doctype html><html lang="ja"><meta charset="utf-8">'
                    f"<title>フレーム {a}–{b - 1}</title><video controls autoplay muted loop "
                    f'style="max-width:100%;max-height:91vh" src="{url}"></video>'
                    f"<p>{a}〜{b - 1}コマ · {take.w}×{take.h}</p></html>"
                )
    return {k: v for k, v in report.items() if k != "rgb_sha256"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare", help="演出・カメラを固定")
    p.add_argument("model", type=Path)
    p.add_argument("bvh", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--edit", type=Path, help="既存編集表を再現")
    p.add_argument("--auto-camera", action="store_true")
    p.add_argument("--start-frame", type=int, default=2040)
    p.add_argument("--frames", type=int, default=300)
    p.add_argument("--width", type=int, default=720)
    p.add_argument("--height", type=int, default=960)
    p.add_argument("--samples", type=int, choices=(1, 2, 3, 4), default=2)
    p.add_argument("--yaw", type=float, default=4)
    p.add_argument("--memory-mib", type=int)
    p.add_argument(
        "--spring-bone",
        action="store_true",
        help="SpringBoneを有効にする（描画前に cpu-render bake が必要）",
    )
    p = commands.add_parser("revise", help="指定カットの拡大率を変更したテイクを作る")
    p.add_argument("take", type=Path)
    p.add_argument("--shot", required=True, type=int)
    p.add_argument("--scale", required=True, type=float)
    p.add_argument("--out", required=True, type=Path)
    p = commands.add_parser("audit", help="出力動画内の黒フレームと輝度変化を検査")
    p.add_argument("take", type=Path)
    p.add_argument("video", type=Path)
    p.add_argument("--html", type=Path, help="前後の映像をループする確認ページ")
    for name in ("plan", "render"):
        p = commands.add_parser(name)
        p.add_argument("take", type=Path)
        p.add_argument("--range", type=interval)
        p.add_argument("--cache", required=True, type=Path)
        p.add_argument("--memory-mib", type=int)
        p.add_argument("--bakes", type=Path, help="SpringBoneのベイク置き場")
        if name == "render":
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--manifest", type=Path)
            p.add_argument("--loop-html", type=Path)
    args = parser.parse_args()
    try:
        result = run(args)
        print(json.dumps(result, ensure_ascii=False))
        if result.get("ok") is False:
            sys.exit(3)
    except (
        ValueError,
        KeyError,
        OSError,
        TypeError,
        RuntimeError,
        sqlite3.Error,
        subprocess.SubprocessError,
    ) as exc:
        print(
            json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False),
            file=sys.stderr,
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
