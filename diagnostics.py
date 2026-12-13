"""本番ラスタライザの可視サンプルとフレームキーから診断情報を取得する。"""

import hashlib
import json

import numpy as np
from PIL import Image, ImageDraw

from frame_cache import FrameCache, fingerprint
from ibl import direct_lut
from post import PostStack
from render import get_lib, save_png
from scene import open_project
from scene_draw import draw_scene
from scene_io import require
from scene_output import staged_outputs
from sequence import Sequence

CHANNELS = ("depth", "normal", "albedo", "objectId", "materialId")
PIXEL = np.dtype(
    [
        ("depth", "<f4"),
        ("normal", "<f4", (3,)),
        ("albedo", "<f4", (3,)),
        ("batch", "<i4"),
    ]
)


def stable_id(parts):
    raw = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode()
    value = int.from_bytes(hashlib.sha256(raw).digest()[:4], "little")
    require(value != 0, "$.nodes", "診断IDが背景と衝突しました")
    return value


def target_scene(project, frame):
    require(0 <= frame < project.frames, "$.frame", "フレームが範囲外です")
    if isinstance(project, Sequence):
        _, scene, local = project.locate(frame)
        return scene, local
    return project, frame


def protect(project, paths):
    sources = {
        project.path,
        *((project.path.parent / n).resolve() for n in project.hashes),
    }
    targets = {p.resolve() for p in paths}
    require(
        len(targets) == len(paths) and not targets & sources,
        "$.out",
        "出力同士または入力と出力が重複しています",
    )
    existing = [p for p in targets if p.exists()]
    for index, target in enumerate(existing):
        require(
            not any(target.samefile(source) for source in sources)
            and not any(target.samefile(other) for other in existing[:index]),
            "$.out",
            "出力同士または入力と出力が同じファイル実体です",
        )


class Frame:
    def __init__(self, scene, index, *, geometry=None, keep_raster=False):
        self.finishing = None
        if isinstance(scene, Sequence):
            if scene.mastering is not None:
                self.finishing = scene.mastering, index
            scene, index = target_scene(scene, index)
        self.scene = scene
        self.index = index
        _, self.shot, self.light, self.background, self.batches, self.mvp, _ = (
            geometry if geometry is not None else scene.frame_geometry(index)
        )
        self.strength = scene.evaluated("pbr", scene.pbr or {}, index).get(
            "intensity", 1.0
        )
        self.environment = (
            scene.ibl.native()
            if scene.ibl
            else (direct_lut() if scene.pbr is not None else None)
        )
        if scene.quality:
            self.environment, self.strength = scene._get_environment(index, self.batches, self.light)
        self.pixels = np.zeros((scene.h, scene.w), PIXEL)
        self.linear = np.empty((scene.h, scene.w, 3), np.float32)
        self.rgb = self.draw(
            self.light, self.strength, {"pixels": self.pixels, "linear": self.linear}
        )
        if keep_raster:
            # モーションパスとの面・深度の照合はレンズ歪曲前の座標で行う。
            self.raster_pixels = self.pixels
        if scene.quality and scene.quality.distortion:
            display = np.empty_like(self.pixels)
            get_lib().v4_lens_aov(
                display.ctypes.data, self.pixels.ctypes.data, scene.w, scene.h, scene.quality.distortion
            )
            self.pixels = display
        if scene.motion_blur is not None or scene.quality:
            self.rgb = scene.frame(index, finishing=self.finishing)
        self.objects = {}
        self.materials = {}
        obj = [0]
        mat = [0]
        for batch in self.batches:
            if batch.glass is not None:
                continue
            owner, slot = batch.owner, batch.slot
            obj_id = stable_id(["node", owner])
            mat_id = stable_id(["material", owner, slot])
            # glTFの既定材質と手続き形状はslot=None。材質配列を持たなくてもよい。
            model = scene.node_models.get(owner)
            name = (
                model.doc["materials"][slot].get("name")
                if model is not None and slot is not None
                else None
            )
            entry = {"node": owner, "slot": slot, "name": name}
            require(
                self.objects.setdefault(obj_id, owner) == owner
                and self.materials.setdefault(mat_id, entry) == entry,
                "$.nodes",
                "診断IDが衝突しました",
            )
            obj.append(obj_id)
            mat.append(mat_id)
        indices = self.pixels["batch"]
        self.channels = {k: self.pixels[k] for k in ("depth", "normal", "albedo")}
        self.channels["objectId"] = np.asarray(obj, "<u4")[indices]
        self.channels["materialId"] = np.asarray(mat, "<u4")[indices]

    def draw(self, light, strength, capture, *, post=True):
        s = self.scene
        stack = s.post_at(self.index) if post else None
        if post and self.finishing is not None:
            stack = (stack or PostStack([], s)).for_master(*self.finishing)
        rgb, _ = draw_scene(
            self.batches,
            self.mvp,
            s.w,
            s.h,
            s.samples,
            self.background,
            light,
            post=stack,
            frame=self.index,
            environment=self.environment,
            environment_strength=strength,
            capture=capture,
        )
        if s.quality and s.quality.distortion and "linear" in capture:
            # ライトを切った比較用のリニア画像も、表示と同じ位置で測る。
            dst = capture["linear"]
            src = dst.copy()
            get_lib().v4_lens(dst.ctypes.data, src.ctypes.data, s.w, s.h, s.quality.distortion)
        return rgb

    def inspect(self, x, y):
        s = self.scene
        require(0 <= x < s.w and 0 <= y < s.h, "$.pixel", "ピクセルが範囲外です")
        obj = int(self.channels["objectId"][y, x])
        mat = int(self.channels["materialId"][y, x])
        hit = None
        if obj:
            hit = {
                "node": self.objects[obj],
                "objectId": obj,
                "materialId": mat,
                "material": self.materials[mat],
                "depth": float(self.pixels["depth"][y, x]),
                "normal": self.pixels["normal"][y, x].tolist(),
                "albedo": self.pixels["albedo"][y, x].tolist(),
            }
        changes = []

        def measure(kind, name, light, strength):
            baseline = np.empty_like(self.linear)
            # 同じKarisリゾルブを使い、ポストの手前で差分を取る。影と反射も再評価する。
            self.draw(light, strength, {"linear": baseline})
            delta = self.linear[y, x] - baseline[y, x]
            if np.any(delta != 0):
                changes.append(
                    {"kind": kind, "id": name, "linearRGBDelta": delta.tolist()}
                )

        if self.light["diffuse"]:
            measure(
                "directional", "directional", self.light | {"diffuse": 0}, self.strength
            )
        if self.light["ambient"]:
            measure("ambient", "ambient", self.light | {"ambient": 0}, self.strength)
        for light in self.light.get("lights", []):
            others = [v for v in self.light["lights"] if v["id"] != light["id"]]
            measure(
                "light", light["id"], self.light | {"lights": others}, self.strength
            )
        if (s.ibl or (s.quality and s.gi_probe_spec is not None)) and self.strength:
            measure("environment", "environment", self.light, 0.0)
        volume = self.light.get("volume", {})
        for i, shaft in enumerate(volume.get("shafts", [])):
            shafts = [v for j, v in enumerate(volume["shafts"]) if j != i]
            measure(
                "shaft",
                shaft.get("id", str(i)),
                self.light | {"volume": volume | {"shafts": shafts}},
                self.strength,
            )
        off = self.light | {"ambient": 0, "diffuse": 0, "lights": []}
        if volume:
            off["volume"] = volume | {"shafts": []}
        baseline = np.empty_like(self.linear)
        self.draw(off, 0.0, {"linear": baseline})
        base = baseline[y, x].astype(float)
        residual = self.linear[y, x] - base
        for change in changes:
            residual -= change["linearRGBDelta"]
        return {
            "kind": "inspect",
            "frame": self.index,
            "pixel": [x, y],
            "hit": hit,
            "lights": changes,
            "rgb": self.rgb[y, x].tolist(),
            "linearRGB": self.linear[y, x].tolist(),
            "unlitBaseline": base.tolist(),
            "interactionResidual": residual.tolist(),
        }


def emit(result):
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


def inspect(args):
    require(
        args.frame is not None and args.pixel is not None,
        "$.pixel",
        "--frame と --pixel x,y を指定してください",
    )
    xy = args.pixel.split(",")
    require(len(xy) == 2, "$.pixel", "x,y で指定してください")
    project = open_project(args.asset, args.bakes)
    frame = Frame(project, args.frame)
    emit(frame.inspect(*map(int, xy)) | {"frame": args.frame})


def aovs(args):
    options = [v for option in args.aov for v in option.split(",")]
    require(all(k in (*CHANNELS, "all") for k in options), "$.aov", "未対応のAOV名です")
    channels = CHANNELS if "all" in options else list(dict.fromkeys(options))
    require(args.out.suffix.lower() == ".png", "$.out", "カラー出力には.pngが必要です")
    project = open_project(args.input, args.bakes, profile=getattr(args, "profile", None))
    index = args.frame or 0
    f = Frame(project, index)
    paths = [
        args.out,
        *(args.out.with_suffix("." + k + ".npy") for k in channels),
        args.out.with_suffix(".aov.json"),
    ]
    protect(project, paths)
    if args.cache:
        protect(project, [*paths, args.cache])
        with FrameCache(args.cache, project) as cache:
            cached = cache.fetch(index)
            require(
                np.array_equal(cached, f.rgb),
                "$.cache",
                "キャッシュのRGBと診断描画が一致しません",
            )
    artifacts = {}
    report = {
        "kind": "aov",
        "frame": index,
        "width": f.scene.w,
        "height": f.scene.h,
        "objects": f.objects,
        "materials": f.materials,
        "channels": artifacts,
    }
    with staged_outputs(paths) as temp:
        save_png(temp[0], f.rgb)
        for channel, dest, stage in zip(channels, paths[1:], temp[1:]):
            pixels = np.ascontiguousarray(f.channels[channel])
            with stage.open("wb") as stream:
                np.save(stream, pixels, allow_pickle=False)
            artifacts[channel] = {
                "file": dest.name,
                "dtype": pixels.dtype.str,
                "shape": list(pixels.shape),
                "sha256": hashlib.sha256(stage.read_bytes()).hexdigest(),
            }
        temp[-1].write_text(
            json.dumps(report, ensure_ascii=False, allow_nan=False) + "\n"
        )
    emit(report)


def shots(project):
    """SceneとSequenceのshotsは、どちらもproject全体のコマ座標を持つ。"""
    for i, s in enumerate(project.shots):
        stop = (
            project.shots[i + 1]["start"]
            if i + 1 < len(project.shots)
            else project.frames
        )
        yield s["start"], stop, s["start"] + (stop - s["start"] - 1) // 2, s["camera"]


def contact_sheet(args):
    project = open_project(args.input, args.bakes)
    protect(project, [args.out])
    require(1 <= args.columns <= 12, "$.columns", "列数は1〜12で指定してください")
    rows = list(shots(project))
    cols = min(args.columns, len(rows))
    width = 320
    height = max(1, round(width * project.h / project.w))
    lines = (len(rows) + cols - 1) // cols
    require(
        width * cols * (height + 28) * lines <= 64_000_000,
        "$.out",
        "一覧画像が大きすぎます",
    )
    sheet = Image.new("RGB", (cols * width, lines * (height + 28)), (20, 23, 29))
    pen = ImageDraw.Draw(sheet)
    entries = []
    for i, (start, end, index, name) in enumerate(rows):
        image = Image.fromarray(project.frame(index)).resize(
            (width, height), Image.Resampling.LANCZOS
        )
        x, y = i % cols * width, i // cols * (height + 28)
        sheet.paste(image, (x, y))
        pen.text(
            (x + 8, y + height + 5),
            f"{i + 1}   {name}   [{start}, {end})",
            fill="white",
        )
        entries.append(
            {
                "camera": name,
                "start": start,
                "end": end,
                "frame": index,
                "rect": [x, y, width, height],
            }
        )
    with staged_outputs([args.out]) as stage:
        sheet.save(stage[0], format="PNG")
    emit({"kind": "contact-sheet", "file": str(args.out), "shots": entries})


def explain(args):
    project = open_project(args.input, args.bakes)
    target_scene(project, args.frame)
    with FrameCache(args.cache, project, readonly=True) as cache:
        parts = cache.components(args.frame)
        key = fingerprint(list(parts.values()))
        hit = cache.read(key) is not None
        row = None
        if (
            cache.db
            and cache.db.execute(
                "select 1 from sqlite_master where name='provenance' and type='table'"
            ).fetchone()
        ):
            row = cache.db.execute(
                "select key,components from provenance where project=? and frame=?",
                (str(project.path), args.frame),
            ).fetchone()
        stored = (
            cache.db is not None
            and cache.db.execute("select 1 from frames where key=?", (key,)).fetchone()
            is not None
        )
    changes = []

    def compare(a, b, path):
        if isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(a.keys() | b.keys()):
                sub = path + "/" + k.replace("~", "~0").replace("/", "~1")
                if k not in a or k not in b:
                    changes.append(sub)
                else:
                    compare(a[k], b[k], sub)
        elif a != b:
            changes.append(path)

    if row:

        def named_nodes(parts):
            nodes = parts["nodes"]
            parts["nodeOrder"] = [n[0] for n in nodes]
            parts["nodes"] = {
                n[0]: dict(
                    zip(
                        ("geometry", "transform", "visible", "clip", "expression"),
                        n[1:],
                    )
                )
                for n in nodes
            }
            return parts

        compare(
            named_nodes(json.loads(row[1])),
            named_nodes(json.loads(json.dumps(parts, default=np.ndarray.tolist))),
            "",
        )
    reason = (
        "hit"
        if hit
        else "corrupt"
        if stored
        else "inputsChanged"
        if changes
        else "evicted"
        if row and row[0] == key
        else "noHistory"
    )
    emit(
        {
            "kind": "explain-cache",
            "frame": args.frame,
            "hit": hit,
            "key": key,
            "previousKey": row[0] if row else None,
            "reason": reason,
            "changed": changes,
        }
    )
