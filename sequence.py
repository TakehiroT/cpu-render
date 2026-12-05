"""シーンの半開フレーム区間を並べ、動画・音声・シークの時間軸を共有する。"""

import bisect
import hashlib
import os
from pathlib import Path

from jsonschema import Draft202012Validator

from scene_io import SceneError, read_json


class Sequence:
    def __init__(self, path, doc, source, scene_type):
        self.path = path.resolve()
        self.doc = doc
        self.scene_hash = hashlib.sha256(source).hexdigest()
        schema = read_json(Path(__file__).with_name("sequence.schema.json"))
        issue = next(Draft202012Validator(schema).iter_errors(doc), None)
        if issue:
            raise SceneError(issue.json_path, issue.message)
        self.frames = 0
        self.hashes = {}
        self.shots = []
        self.parts = []
        self.starts = []
        self.scenes = {}
        for i, part in enumerate(doc["sequence"]):
            pointer = f"$.sequence[{i}]"
            path = (self.path.parent / part["scene"]).resolve()
            if path not in self.scenes:
                try:
                    self.scenes[path] = scene_type(path)
                except (ValueError, OSError) as exc:
                    raise SceneError(pointer + ".scene", str(exc)) from exc
            child = self.scenes[path]
            if i == 0:
                self.w, self.h, self.fps = child.w, child.h, child.fps
            if (child.w, child.h, child.fps) != (self.w, self.h, self.fps):
                raise SceneError(
                    pointer + ".scene", "シーン間で解像度とfpsを一致させてください"
                )
            a, b = part.get("in", 0), part.get("out", child.frames)
            if not 0 <= a < b <= child.frames:
                raise SceneError(pointer, "使用区間がシーンの範囲外です")
            self.starts.append(self.frames)
            self.parts.append((child, a, b))
            for s, end in zip(
                child.shots,
                [s["start"] for s in child.shots[1:]] + [child.frames],
                strict=True,
            ):
                if s["start"] < b and end > a:
                    self.shots.append(
                        {
                            **s,
                            "start": self.frames + max(0, s["start"] - a),
                            "scene": part["scene"],
                        }
                    )
            self.frames += b - a
            self.hashes[os.path.relpath(path, self.path.parent)] = child.scene_hash
            for name, digest in child.hashes.items():
                self.hashes[
                    os.path.relpath((path.parent / name).resolve(), self.path.parent)
                ] = digest

        from mastering import Mastering
        self.mastering = Mastering(self) if "mastering" in doc else None

    def locate(self, frame):
        if not 0 <= frame < self.frames:
            raise SceneError("$.frame", "フレームが範囲外です")
        i = bisect.bisect_right(self.starts, frame) - 1
        child, a, _ = self.parts[i]
        return i, child, a + frame - self.starts[i]

    def frame(self, frame):
        i, child, local = self.locate(frame)
        try:
            if self.mastering is not None:
                return child.frame(local, finishing=(self.mastering, frame))
            return child.frame(local)
        except SceneError as exc:
            raise SceneError(f"$.sequence[{i}].scene{exc.path[1:]}", str(exc)) from exc

    def audio_args(self):
        if all(not child.audio for child, _, _ in self.parts):
            return []
        inputs = []
        filters = []
        input_index = 0
        for i, (child, a, b) in enumerate(self.parts):
            # 端数サンプルは全体時刻を丸めてから差を取るため、連結数に応じてずれない。
            start = self.starts[i]
            length = round((start + b - a) * 48000 / self.fps) - round(
                start * 48000 / self.fps
            )
            if child.audio:
                audio = child.doc["audio"]
                inputs += ["-i", str(child.audio)]
                input_index += 1
                offset = round((audio.get("offsetSeconds", 0) + a / self.fps) * 48000)
                chain = f"[{input_index}:a:0]aresample=48000,aformat=channel_layouts=stereo,atrim=start_sample={offset},asetpts=PTS-STARTPTS,volume={audio.get('volume', 1)},apad"
            else:
                chain = "anullsrc=r=48000:cl=stereo"
            filters.append(
                f"{chain},atrim=end_sample={length},asetpts=PTS-STARTPTS[a{i}]"
            )
        joins = "".join(f"[a{i}]" for i in range(len(self.parts)))
        filters.append(f"{joins}concat=n={len(self.parts)}:v=0:a=1[aout]")
        return [
            *inputs,
            "-filter_complex",
            ";".join(filters),
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            "-c:a",
            "aac",
            "-t",
            f"{self.frames / self.fps:.12f}",
        ]

    def prepare_parallel(self):
        for scene in self.scenes.values():
            scene.prepare_parallel()

    def verify_assets(self):
        if hashlib.sha256(self.path.read_bytes()).hexdigest() != self.scene_hash:
            raise SceneError("$", "描画中にシーケンスが更新されました")
        for scene in self.scenes.values():
            scene.verify_assets()
