"""編集対象を撮影用の5項目に限定し、未変更のJSONテキストを保存する。"""

import copy
import json
import re

from look_presets import builtin_look
from scene_io import read_json, require


SAFE_AUTORIM_KEYS = frozenset(
    {
        "enabled",
        "color",
        "intensity",
        "elevation",
        "azimuth",
        "distance",
        "range",
        "innerConeAngle",
        "outerConeAngle",
        "targetOffset",
    }
)
SAFE_POST_OPS = frozenset(
    {"resolve", "tone", "bloom", "flare", "grade", "lens", "dither", "dof"}
)
FORBIDDEN_POST_KEYS = frozenset({"file", "focusNode", "focusBone"})


def tokens(pointer):
    require(
        isinstance(pointer, str)
        and pointer.startswith("/")
        and not re.search(r"~(?![01])", pointer),
        "$.patch.path",
        "有効なJSONポインタが必要です",
    )
    return [t.replace("~1", "/").replace("~0", "~") for t in pointer[1:].split("/")]


def address(path):
    return "/" + "/".join(str(p).replace("~", "~0").replace("/", "~1") for p in path)


def item(container, key):
    if isinstance(container, list):
        require(
            re.fullmatch(r"0|[1-9]\d*", key) is not None,
            "$.patch.path",
            "配列添字が不正です",
        )
        key = int(key)
    return container[key]


def _safe_relative_asset(val):
    if not isinstance(val, str) or not val.strip():
        return False
    if val.startswith("/") or val.startswith("\\") or ".." in val.replace("\\", "/").split("/"):
        return False
    return True


def _safe_clips_list(val):
    if not isinstance(val, list) or len(val) > 128:
        return False
    for entry in val:
        if not isinstance(entry, dict):
            return False
        for asset_key in ("gltf", "bvh", "motionFile"):
            if asset_key in entry and not _safe_relative_asset(entry[asset_key]):
                return False
    return True


def allowed(path, doc, op=None, value=None):
    if path == ["light"]:
        return "light" not in doc
    if len(path) == 2 and path[0] == "cameras":
        # 既存カメラ全体の置換は禁止。新規カメラの追加のみ許可する。
        return (
            op == "add"
            and isinstance(value, dict)
            and path[1] not in (doc.get("cameras") or {})
        )
    if len(path) >= 3 and path[0] == "cameras":
        return path[2] in {"eye", "target", "fov", "motion"}
    if len(path) >= 2 and path[0] == "light":
        return path[1] in {"direction", "color", "ambient", "diffuse"}
    if path == ["lights"]:
        return isinstance(value, list) or op == "remove"
    if len(path) == 2 and path[0] == "lights":
        return isinstance(value, dict) or op == "remove"
    if len(path) >= 3 and path[0] == "lights":
        return path[2] in {
            "position",
            "target",
            "color",
            "intensity",
            "innerConeAngle",
            "outerConeAngle",
        }
    if len(path) >= 3 and path[0] == "nodes" and path[2] == "expressions":
        return True
    if (
        len(path) >= 3
        and path[0] == "nodes"
        and path[2] in {"translation", "rotation", "scale"}
        and isinstance(doc.get("nodes"), dict)
        and path[1] in doc["nodes"]
    ):
        return True
    if len(path) == 3 and path[0] == "nodes" and path[2] == "clips":
        return _safe_clips_list(value) or op == "remove"
    if path == ["shots"]:
        return isinstance(value, list) and all(isinstance(s, dict) for s in value)
    if len(path) == 2 and path[0] == "shots":
        return op == "remove" or isinstance(value, dict)
    if len(path) == 3 and path[0] == "shots":
        return path[2] in {"start", "camera", "intent", "subjects"}
    if len(path) == 5 and path[0] == "nodes" and path[2] == "clips":
        return path[4] in {"start", "end", "offsetSeconds", "speed", "loop", "mirror"}
    if len(path) >= 3 and path[0] == "profiles":
        return path[2] in {"subjectArea", "textArea", "textPosition"}
    if path == ["timeline"]:
        if not (
            op == "add"
            and "timeline" not in doc
            and isinstance(value, dict)
            and not (set(value) - {"tracks"})
            and isinstance(value.get("tracks", []), list)
        ):
            return False
        for t in value.get("tracks", []):
            if not isinstance(t, dict) or not isinstance(t.get("target"), str):
                return False
            try:
                if not allowed(tokens(t["target"]), doc):
                    return False
            except ValueError:
                return False
        return True
    if path == ["timeline", "tracks"]:
        if not isinstance(value, list):
            return False
        for t in value:
            if not isinstance(t, dict) or not isinstance(t.get("target"), str):
                return False
            try:
                if not allowed(tokens(t["target"]), doc):
                    return False
            except ValueError:
                return False
        return True
    if len(path) == 3 and path[:2] == ["timeline", "tracks"]:
        if op == "remove":
            return True
        if isinstance(value, dict) and isinstance(value.get("target"), str):
            try:
                return allowed(tokens(value["target"]), doc)
            except ValueError:
                return False
        return False
    if len(path) >= 4 and path[:2] == ["timeline", "tracks"]:
        track = item(doc["timeline"]["tracks"], path[2])
        # 値の編集は同じ撮影5項目だけ。既存イベントの時刻は全対象で調整可能。
        timing = len(path) == 6 and path[3] == "keys" and path[5] == "t"
        return timing or (
            path[3] in {"keys", "range"} and allowed(tokens(track["target"]), doc)
        )
    if len(path) == 4 and path[:2] == ["captions", "items"]:
        return path[3] in {"start", "end"}
    if path[0] in {"volume", "stageEffects", "particles", "faceLook"}:
        return True
    if path == ["look"]:
        return True
    if path == ["post"]:
        return True
    if path == ["autoRim"]:
        return True
    if len(path) >= 2 and path[0] == "autoRim":
        return path[1] in SAFE_AUTORIM_KEYS
    return False


def affected_range(operations, doc, before_doc=None):
    """RFC6902 パッチ配列が影響するフレーム区間 [start, end] を返す（全体影響時は None）。"""
    frames = int(doc.get("frames", 1))
    if frames <= 1:
        return [0, 0]
    shots = doc.get("shots") or []
    shot_spans = []
    for idx, sh in enumerate(shots):
        s = max(0, min(frames - 1, int(sh.get("start", 0))))
        nxt = int(shots[idx + 1]["start"]) if idx + 1 < len(shots) else frames
        e = max(s, min(frames - 1, nxt - 1))
        shot_spans.append((sh.get("camera"), s, e))

    spans = []
    touches_global = False
    for op in operations or []:
        if not isinstance(op, dict) or not isinstance(op.get("path"), str):
            continue
        try:
            parts = tokens(op["path"])
        except Exception:
            continue
        if not parts:
            touches_global = True
            continue
        head = parts[0]
        if head == "cameras" and len(parts) >= 2:
            cam_name = parts[1]
            matched = [(s, e) for (c, s, e) in shot_spans if c == cam_name]
            if matched:
                spans.extend(matched)
            else:
                touches_global = True
        elif head == "shots" and len(parts) >= 2 and parts[1].isdigit():
            idx = int(parts[1])
            if 0 <= idx < len(shot_spans):
                s = shot_spans[max(0, idx - 1)][1]
                e = shot_spans[idx][2]
                spans.append((s, e))
        elif head == "nodes" and len(parts) >= 4 and parts[2] == "clips" and parts[3].isdigit():
            cidx = int(parts[3])
            for src_doc in (before_doc, doc):
                if not isinstance(src_doc, dict):
                    continue
                node = (src_doc.get("nodes") or {}).get(parts[1]) or {}
                clips = node.get("clips") or []
                if 0 <= cidx < len(clips):
                    c = clips[cidx]
                    s = max(0, min(frames - 1, int(c.get("start", 0))))
                    e = max(s, min(frames - 1, int(c.get("end", frames)) - 1))
                    spans.append((s, e))
        elif head == "captions" and len(parts) >= 3 and parts[1] == "items" and parts[2].isdigit():
            cidx = int(parts[2])
            for src_doc in (before_doc, doc):
                if not isinstance(src_doc, dict):
                    continue
                items = (src_doc.get("captions") or {}).get("items") or []
                if 0 <= cidx < len(items):
                    it = items[cidx]
                    if isinstance(it.get("start"), (int, float)) and isinstance(it.get("end"), (int, float)):
                        s = max(0, min(frames - 1, int(it["start"])))
                        e = max(s, min(frames - 1, int(it["end"])))
                        spans.append((s, e))
        elif head in {"light", "lights", "post", "autoRim", "look", "profiles"}:
            touches_global = True
        else:
            touches_global = True

    if touches_global or not spans:
        return None
    return [min(s for s, _ in spans), max(e for _, e in spans)]


def difference(before, after, path=()):
    if before == after:
        return []
    if isinstance(before, dict) and isinstance(after, dict):
        result = []
        for key in sorted(before.keys() | after.keys()):
            name = address(path + (key,))
            if key not in after:
                result.append({"op": "remove", "path": name})
            elif key not in before:
                result.append({"op": "add", "path": name, "value": after[key]})
            else:
                result.extend(difference(before[key], after[key], path + (key,)))
        return result
    if (
        isinstance(before, list)
        and isinstance(after, list)
        and len(before) == len(after)
    ):
        return [
            op
            for i, (a, b) in enumerate(zip(before, after, strict=True))
            for op in difference(a, b, path + (i,))
        ]
    return [{"op": "replace", "path": address(path), "value": after}]


def source_spans(text):
    """文字列中のエスケープや括弧をJSONデコーダーに委ねて値の範囲を求める。"""
    decoder = json.JSONDecoder()
    spans = {}

    def skip(i):
        while i < len(text) and text[i].isspace():
            i += 1
        return i

    def value(i, path):
        i = skip(i)
        start = i
        if text[i] == "{":
            i = skip(i + 1)
            if text[i] != "}":
                while True:
                    key, i = decoder.raw_decode(text, i)
                    i = value(skip(i) + 1, path + (key,))
                    i = skip(i)
                    if text[i] != ",":
                        break
                    i = skip(i + 1)
            i += 1
        elif text[i] == "[":
            i, index = skip(i + 1), 0
            if text[i] != "]":
                while True:
                    i = skip(value(i, path + (index,)))
                    index += 1
                    if text[i] != ",":
                        break
                    i = skip(i + 1)
            i += 1
        else:
            _, i = decoder.raw_decode(text, i)
        spans[path] = (start, i)
        return i

    value(0, ())
    return spans


def patch_text(source, before, after):
    """既存値はそのトークンだけ交換。キー追加・削除時は最小の親だけを再整形する。"""
    bom = source.startswith(b"\xef\xbb\xbf")
    text = source.decode("utf-8-sig")
    if before == after:
        return source
    spans = source_spans(text)
    replacements = []

    def visit(old, new, path):
        if old == new:
            return
        if isinstance(old, dict) and isinstance(new, dict) and old.keys() == new.keys():
            for key in old:
                visit(old[key], new[key], path + (key,))
        elif isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
            for i, (a, b) in enumerate(zip(old, new, strict=True)):
                visit(a, b, path + (i,))
        else:
            start, end = spans[path]
            replacements.append(
                (start, end, json.dumps(new, ensure_ascii=False, allow_nan=False))
            )

    visit(before, after, ())
    for start, end, value in sorted(replacements, reverse=True):
        text = text[:start] + value + text[end:]
    result = (b"\xef\xbb\xbf" if bom else b"") + text.encode("utf-8")
    require(
        read_json(None, result) == after, "$.patch", "テキスト差分の検証に失敗しました"
    )
    return result


class History:
    def __init__(self, source):
        self.source = source
        self.base = read_json(None, source)
        self.current = copy.deepcopy(self.base)
        self.past, self.future = [], []

    def candidate(self, operations, grid):
        require(
            isinstance(operations, list) and 0 < len(operations) <= 256,
            "$.patch",
            "1〜256項目の差分配列が必要です",
        )
        require(
            "sequence" not in self.current,
            "$.patch",
            "シーケンスの編集は子シーンを直接開いてください",
        )
        doc = copy.deepcopy(self.current)
        for op in operations:
            require(
                isinstance(op, dict)
                and op.get("op") in {"add", "replace", "remove"}
                and not set(op) - {"op", "path", "value"},
                "$.patch",
                "add・replace・removeの差分が必要です",
            )
            path = tokens(op.get("path"))
            if path == ["light"]:
                require(
                    op["op"] == "add"
                    and isinstance(op.get("value"), dict)
                    and not set(op["value"])
                    - {"direction", "color", "ambient", "diffuse"},
                    "$.patch",
                    "平行光の方向・色・強度だけを追加できます",
                )
            if path == ["look"] and op["op"] != "remove":
                require(
                    builtin_look(op.get("value")),
                    "$.patch",
                    "組み込みルック名のみ指定できます",
                )
            if path == ["autoRim"] and op["op"] != "remove":
                require(
                    isinstance(op.get("value"), dict)
                    and not (set(op["value"]) - SAFE_AUTORIM_KEYS),
                    "$.patch",
                    "autoRim の許可された設定値のみ変更できます",
                )
            if path == ["post"] and op["op"] != "remove":
                val = op.get("value")
                existing_post = doc.get("post") if isinstance(doc.get("post"), list) else []
                require(
                    isinstance(val, list)
                    and len(val) <= 64
                    and all(
                        isinstance(entry, dict)
                        and (
                            (
                                entry.get("op") in SAFE_POST_OPS
                                and not (set(entry) & FORBIDDEN_POST_KEYS)
                            )
                            or entry in existing_post
                        )
                        for entry in val
                    ),
                    "$.patch",
                    "安全なポストエフェクト（新規のLUT・ノード参照除く）のみ変更できます",
                )
            require(
                allowed(path, doc, op=op["op"], value=op.get("value")),
                "$.patch.path",
                "編集はカメラ・ライト・表情・特効・時刻・フレーミングに限定されています",
            )
            parent = doc
            for key in path[:-1]:
                parent = item(parent, key)
            key = path[-1]
            if isinstance(parent, list):
                if key == "-" and op["op"] == "add":
                    key = len(parent)
                else:
                    require(
                        re.fullmatch(r"0|[1-9]\d*", key) is not None,
                        "$.patch.path",
                        "配列添字が不正です",
                    )
                    key = int(key)
                    require(
                        key < len(parent) or op["op"] == "add" and key == len(parent),
                        "$.patch.path",
                        "配列添字が範囲外です",
                    )
            else:
                require(
                    isinstance(parent, dict),
                    "$.patch.path",
                    "オブジェクトまたは配列を指定してください",
                )
                require(
                    op["op"] == "add" or key in parent,
                    "$.patch.path",
                    "対象の値がありません",
                )
            if op["op"] == "remove":
                del parent[key]
                continue
            require("value" in op, "$.patch.value", "値が必要です")
            value = copy.deepcopy(op["value"])
            integer_time = (
                path[0] == "shots"
                and path[-1] == "start"
                or path[0] == "nodes"
                and len(path) == 5
                and path[2] == "clips"
                and path[-1] in {"start", "end"}
                or len(path) >= 2
                and path[-1] == "frame"
            )
            if integer_time and isinstance(value, str):
                value = round(grid.time(value) * grid.fps)
            if isinstance(parent, list) and op["op"] == "add":
                parent.insert(key, value)
            else:
                parent[key] = value
        json.dumps(doc, allow_nan=False)
        return doc

    def accept(self, doc):
        if doc != self.current:
            self.past.append(self.current)
            self.past = self.past[-100:]
            self.current = doc
            self.future.clear()

    def state(self):
        patch = difference(self.base, self.current)
        return {
            "document": self.current,
            "patch": patch,
            "dirty": bool(patch),
            "undo": len(self.past),
            "redo": len(self.future),
        }

    def bytes(self, doc=None):
        return patch_text(self.source, self.base, self.current if doc is None else doc)
