"""シーンで上書きできるルックの既定値を読み込む。"""

import os
import re
from pathlib import Path

from scene_io import read_json, require

FIELDS = {
    "background",
    "light",
    "lights",
    "autoRim",
    "volume",
    "post",
    "pbr",
    "mtoon",
    "textureFilter",
}


def merge(defaults, overrides):
    combined = dict(defaults)
    for key, value in overrides.items():
        previous = combined.get(key)
        if (
            isinstance(previous, dict)
            and isinstance(value, dict)
            and "keys" not in value
            and "keys" not in previous
        ):
            value = merge(previous, value)
        combined[key] = value
    return combined


def builtin_look(name):
    return isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_-]+", name) is not None


def look_path(directory, name):
    require(isinstance(name, str) and name, "$.look", "名前またはJSONパスが必要です")
    if builtin_look(name):
        return Path(__file__).with_name("looks") / (name + ".json")
    return (directory / name).resolve()


def apply_look(scene, doc):
    name = doc.get("look")
    if "look" not in doc:
        return doc
    path = look_path(scene.path.parent, name)
    path = scene.asset(os.path.relpath(path, scene.path.parent), "$.look")
    scene.look_files.append(path)
    preset = read_json(path)
    require(
        isinstance(preset, dict) and not (preset.keys() - FIELDS),
        "$.look",
        "ルックで使えない項目があります",
    )
    # プリセット所有の参照だけを、適用先のシーンからの相対位置に移す。
    owners = list(preset["post"]) if isinstance(preset.get("post"), list) else []
    if isinstance(preset.get("pbr"), dict):
        owners.append(preset["pbr"].get("environment"))
    for item in owners:
        if isinstance(item, dict) and isinstance(item.get("file"), str):
            item["file"] = os.path.relpath(
                path.parent / item["file"], scene.path.parent
            )
    return merge(preset, doc)
