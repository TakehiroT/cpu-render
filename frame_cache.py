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
                    "choreo",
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
                if "motionFile" in fixed:
                    fixed["motionFile"] = scene.hashes[fixed["motionFile"]]
                self.clips[key].append(fingerprint(fixed))

    def components(self, frame):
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
        return {
            "renderer": self.version, "width": s.w, "height": s.h, "samples": s.samples,
            "nodes": nodes, "camera": camera, "subjects": shot.get("subjects", []),
            "light": light, "background": background, "dependencies": s.frame_dependencies(frame),
        }

    def key(self, frame):
        return fingerprint(list(self.components(frame).values()))


def intervals(indices):
    result = []
    for i in indices:
        if result and result[-1][1] == i:
            result[-1][1] = i + 1
        else:
            result.append([i, i + 1])
    return result


BLOB_MARKER = b"cpu-render-external-v1"


class FrameCache:
    def __init__(self, path, project, *, readonly=False, frame_key=None, external=False):
        self.external = external
        self.blobs = path.resolve().with_name(path.name + ".blobs")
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
                if not readonly and self.frame_key is None:
                    self.db.execute("create table if not exists provenance (project text, frame integer, key text not null, components text not null, primary key(project, frame)) without rowid")
        except BaseException:
            self.db.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.db is not None:
            self.db.close()

    def components(self, frame):
        s = self.project
        if isinstance(s, Sequence):
            _, scene, local = s.locate(frame)
            components = self.keys[scene].components(local)
            if getattr(s, "mastering", None) is not None:
                components["sequenceMastering"] = s.mastering.dependencies(frame)
            return components
        return self.keys[s].components(frame)

    def key(self, frame):
        if self.frame_key is not None:
            return self.frame_key(frame)
        return fingerprint(list(self.components(frame).values()))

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
        packed = row[1]
        if packed == BLOB_MARKER:
            digest = row[0]
            if not isinstance(digest,str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                return None
            try:
                with (self.blobs / digest).open("rb") as f:
                    # zlib形式の非圧縮ブロックを含む最大長を超えるファイルは破損扱い。
                    bound = size + size // 1000 + 128
                    packed = f.read(bound+1)
                    if len(packed) > bound:
                        return None
            except FileNotFoundError:
                return None
        try:
            dec = zlib.decompressobj()
            raw = dec.decompress(packed, size + 1)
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

    def record_provenance(self, frame, key, parts):
        if parts is not None:
            self.db.execute(
                "insert into provenance values(?,?,?,?) on conflict(project,frame) do update set "
                "key=excluded.key, components=excluded.components where provenance.key != excluded.key",
                (str(self.project.path), frame, key,
                 json.dumps(parts, default=np.ndarray.tolist, separators=(",", ":"), allow_nan=False)),
            )

    def fetch(self, frame, *, frame_error=None):
        require(0 <= frame < self.project.frames, "$.frame", "フレームが範囲外です")
        parts = None if self.readonly or self.frame_key is not None else self.components(frame)
        key = self.key(frame) if parts is None else fingerprint(list(parts.values()))
        rgb = self.read(key)
        if rgb is not None and frame_error is not None and frame_error(frame, rgb):
            rgb = None
        if self.readonly and rgb is None and key in self.scheduled:
            self.hits.append(frame)
            self.in_run.append(frame)
            return None
        if rgb is not None:
            self.hits.append(frame)
            if parts is not None:
                with self.db:
                    self.record_provenance(frame, key, parts)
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
                digest = hashlib.sha256(key.encode() + raw).hexdigest()
                from render import compress_zlib_fast

                packed = compress_zlib_fast(raw)
                with self.db:
                    self.db.execute("BEGIN IMMEDIATE")
                    if self.external:
                        from tempfile import NamedTemporaryFile
                        self.blobs.mkdir(exist_ok=True)
                        with NamedTemporaryFile(dir=self.blobs, prefix=".pending-", delete=False) as stream:
                            tmp = Path(stream.name)
                            try:
                                stream.write(packed)
                                stream.flush()
                                tmp.replace(self.blobs / digest)
                            finally:
                                tmp.unlink(missing_ok=True)
                        packed = BLOB_MARKER
                    self.db.execute("insert or replace into frames values(?,?,?)", (key,digest,packed))
                    self.record_provenance(frame, key, parts)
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


def collect(path, keep=None):
    """指定したキャッシュの孤立BLOBと、keep指定時は対象外のコマを回収する。"""
    path = path.resolve()
    blobs = path.with_name(path.name + ".blobs")
    deleted = bytes_freed = rows = 0
    with closing(sqlite3.connect(path.as_uri()+"?mode=rw",uri=True,timeout=30)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        require(db.execute("pragma application_id").fetchone()[0] == APPLICATION,
                "$.cache","CPUフレームキャッシュではありません")
        if keep is not None:
            db.execute("create temp table keep(key text primary key) without rowid")
            db.executemany("insert or ignore into keep values (?)", ((k,) for k in keep))
            rows = db.execute("delete from frames where key not in (select key from keep)").rowcount
        used = {row[0] for row in db.execute("select checksum from frames where rgb=?",(BLOB_MARKER,))}
        if blobs.is_dir():
            for item in blobs.iterdir():
                name = item.name
                owned = len(name) == 64 and all(c in "0123456789abcdef" for c in name)
                if (owned or name.startswith(".pending-")) and name not in used and item.is_file():
                    bytes_freed += item.stat().st_size
                    item.unlink()
                    deleted += 1
    return {"removedRows":rows, "removedBlobs":deleted, "freedBlobBytes":bytes_freed}
