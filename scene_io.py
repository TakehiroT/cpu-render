"""シーン入力と素材の読み込みエラーをJSONパスに結びつける。"""

import json
import struct
import subprocess
from contextlib import contextmanager

import numpy as np


class SceneError(ValueError):
    def __init__(self, path, message):
        self.path = path
        super().__init__(message)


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
