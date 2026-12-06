"""シーン入力と素材の読み込みエラーをJSONパスに結びつける。"""

import json
import struct
import subprocess
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np


class SceneError(ValueError):
    def __init__(self, path, message):
        self.path = path
        super().__init__(message)

    def __reduce__(self):
        return (type(self), (self.path, self.args[0] if self.args else ""))


def require(ok, path, message):
    if not ok:
        raise SceneError(path, message)


def read_json(path, data=None):
    def unique(pairs):
        obj = {}
        for k, v in pairs:
            require(k not in obj, "$", f"キー {k} が重複しています")
            obj[k] = v
        return obj

    def nonfinite(value):
        raise SceneError("$", f"有限でない数値 {value}")

    def number(text):
        value = float(text)
        if not np.isfinite(value):
            nonfinite(text)
        return int(value) if value.is_integer() else value

    def integer(text):
        if not np.isfinite(float(text)):
            nonfinite(text)
        return int(text)

    return json.loads(
        path.read_bytes() if data is None else data,
        object_pairs_hook=unique,
        parse_constant=nonfinite,
        parse_float=number,
        parse_int=integer,
    )


@contextmanager
def location(path):
    try:
        yield
    except SceneError:
        raise
    except (
        KeyError,
        IndexError,
        ValueError,
        TypeError,
        OSError,
        RuntimeError,
        subprocess.SubprocessError,
        struct.error,
        StopIteration,
        ArithmeticError,
        AttributeError,
    ) as exc:
        raise SceneError(path, str(exc)) from exc


@lru_cache(maxsize=1)
def scene_validator():
    """シーンから参照するJSON Schemaをローカルの配布ファイルから解決する。"""
    from jsonschema import Draft202012Validator
    from referencing import Registry
    from referencing.jsonschema import DRAFT202012

    root = Path(__file__).parent
    registry = Registry().with_resources(
        (name, DRAFT202012.create_resource(read_json(root / name)))
        for name in ("captions.schema.json", "lyrics.schema.json", "stage_effects.schema.json")
    )
    return Draft202012Validator(read_json(root / "scene.schema.json"), registry=registry)
