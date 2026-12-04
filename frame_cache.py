"""描画に使う入力からキーを作り、完成したRGBフレームを原子的に保存する。"""

import hashlib
import json
import os
import platform
import sqlite3
import sys
import zlib
from contextlib import closing
from pathlib import Path

import numpy as np
import PIL

from scene_io import require
from sequence import Sequence

APPLICATION = 0x43505546


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
            default=np.ndarray.tolist,
        ).encode()
    ).hexdigest()


def renderer_version():
    root = Path(__file__).parent
    files = sorted(
        p.name
        for p in root.iterdir()
        if p.suffix in (".py", ".so") or p.name.endswith(".schema.json")
    )
    return fingerprint(
        [
            [
                (name, hashlib.sha256((root / name).read_bytes()).hexdigest())
                for name in files
            ],
            sys.version,
            platform.platform(),
            platform.machine(),
            {
                k: os.environ.get(k)
                for k in (
                    "VECLIB_MAXIMUM_THREADS",
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "NPY_DISABLE_CPU_FEATURES",
                    "MKL_NUM_THREADS",
                )
            },
            np.__version__,
            PIL.__version__,
            np.__config__.CONFIG if hasattr(np.__config__, "CONFIG") else {},
        ]
    )


class FrameKeys:
    def __init__(self, scene, version):
        self.scene = scene
        self.version = version
        self.base = {}
        self.clips = {}
        for key in scene.order:
            node = scene.nodes[key]
            # 描画順は同深度の面にも影響するため、ノードは配列としてキーに含める。
            static = {
                k: v
                for k, v in node.items()
                if k
                not in (
                    "translation",
                    "rotation",
                    "scale",
                    "clips",
                    "visible",
                    "expressions",
                    "lookAt",
                    "springBone",
                )
            }
            if "model" in node:
                static["model"] = scene.hashes[node["model"]]
            self.base[key] = fingerprint(static)
            self.clips[key] = []
            for spec, _ in scene.clips.get(key, []):
                fixed = dict(spec)
                del fixed["start"], fixed["end"]
                if "bvh" in fixed:
                    fixed["bvh"] = scene.hashes[fixed["bvh"]]
                self.clips[key].append(fingerprint(fixed))

    def key(self, frame):
        s = self.scene
        _, shot, camera, transforms, visible, active, light, background = (
            s.frame_inputs(frame)
        )
        nodes = []
        for key, world in transforms.items():
            clip = active[key]
            sample = [self.clips[key][clip[0]], clip[1]] if clip is not None else None
            # 表情と視線はトラック全体ではなく、そのコマで評価した値だけをキーにする。
            expression = s.expression_inputs(key, frame, camera)
            nodes.append(
                [key, self.base[key], world, visible[key], sample, expression]
            )
        return fingerprint(
            [
                self.version,
                s.w,
                s.h,
                s.samples,
                nodes,
                camera,
                shot.get("subjects", []),
                light,
                background,
                s.frame_dependencies(frame),
            ]
        )


def intervals(indices):
    result = []
    for i in indices:
        if result and result[-1][1] == i:
            result[-1][1] = i + 1
        else:
            result.append([i, i + 1])
    return result


class FrameCache:
    def __init__(self, path, project, *, readonly=False, frame_key=None):
        self.project = project
        self.frame_key = frame_key
        if frame_key is None:
            version = renderer_version()
            leaves = (
                project.scenes.values() if isinstance(project, Sequence) else [project]
            )
            self.keys = {s: FrameKeys(s, version) for s in leaves}
        self.hits = []
        self.misses = []
        self.scheduled = set()
        self.in_run = []
        self.readonly = readonly
        self.db = None
        if readonly and not path.exists():
            return
        if not readonly:
            path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(
            path.resolve().as_uri() + ("?mode=ro" if readonly else "?mode=rwc"),
            uri=True,
            timeout=30,
        )
        try:
            with self.db:
                if not readonly:
                    self.db.execute("BEGIN IMMEDIATE")
                app = self.db.execute("pragma application_id").fetchone()[0]
                if app == 0 and not readonly:
                    require(
                        not self.db.execute(
                            "select 1 from sqlite_master limit 1"
                        ).fetchone(),
                        "$.cache",
                        "他のデータベースをキャッシュに指定しています",
                    )
                    self.db.execute(f"pragma application_id={APPLICATION}")
                    self.db.execute(
                        "create table frames (key text primary key, checksum text not null, rgb blob not null) without rowid"
                    )
                else:
                    require(
                        app == APPLICATION,
                        "$.cache",
                        "CPUフレームキャッシュではありません",
                    )
        except BaseException:
            self.db.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.db is not None:
            self.db.close()

    def key(self, frame):
        if self.frame_key is not None:
            return self.frame_key(frame)
        s = self.project
        if isinstance(s, Sequence):
            _, scene, local = s.locate(frame)
            return self.keys[scene].key(local)
        return self.keys[s].key(frame)

    def read(self, key):
        if self.db is None:
            return None
        with closing(
            self.db.execute("select checksum,rgb from frames where key=?", (key,))
        ) as query:
            row = query.fetchone()
        if row is None or not isinstance(row[1], bytes):
            return None
        size = self.project.w * self.project.h * 3
        try:
            dec = zlib.decompressobj()
            raw = dec.decompress(row[1], size + 1)
            if (
                not dec.eof
                or dec.unused_data
                or len(raw) != size
                or hashlib.sha256(key.encode() + raw).hexdigest() != row[0]
            ):
                return None
        except zlib.error:
            return None
        return np.frombuffer(raw, np.uint8).reshape(self.project.h, self.project.w, 3)

    def fetch(self, frame, *, frame_error=None):
        require(0 <= frame < self.project.frames, "$.frame", "フレームが範囲外です")
        key = self.key(frame)
        rgb = self.read(key)
        if rgb is not None and frame_error is not None and frame_error(frame, rgb):
            rgb = None
        if self.readonly and rgb is None and key in self.scheduled:
            self.hits.append(frame)
            self.in_run.append(frame)
            return None
        if rgb is not None:
            self.hits.append(frame)
        else:
            self.misses.append(frame)
            if self.readonly:
                self.scheduled.add(key)
            if not self.readonly:
                rgb = self.project.frame(frame)
                if frame_error is not None:
                    problem = frame_error(frame, rgb)
                    if problem:
                        raise ValueError(problem)
                raw = rgb.tobytes()
                with self.db:
                    self.db.execute(
                        "insert or replace into frames values(?,?,?)",
                        (
                            key,
                            hashlib.sha256(key.encode() + raw).hexdigest(),
                            zlib.compress(raw, 1),
                        ),
                    )
        return rgb

    def stats(self):
        return {
            **(
                {"reuse_after_planned_render": intervals(self.in_run)}
                if self.readonly
                else {}
            ),
            "reusable": len(self.hits),
            "requires_render": len(self.misses),
            "reuse_ranges": intervals(self.hits),
            "render_ranges": intervals(self.misses),
        }
