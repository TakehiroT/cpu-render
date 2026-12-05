"""歌詞の正本、字幕ファイルの相互変換と音楽時刻の検証。"""

import argparse
import json
import re
import sys
from pathlib import Path

from jsonschema import Draft202012Validator

from scene_io import SceneError, read_json, require
from timeline import BeatGrid, rational

EFFECTS = ("fade", "slide", "scale_pop", "stagger", "karaoke_wipe", "beat_pulse")


def schema(name="lyrics"):
    return read_json(Path(__file__).with_name(name + ".schema.json"))


def validate(doc, grid, *, captions=False):
    error = next(
        Draft202012Validator(schema("captions" if captions else "lyrics")).iter_errors(
            doc
        ),
        None,
    )
    require(
        error is None, error.json_path if error else "$", error.message if error else ""
    )
    entries = doc["items" if captions else "cues"]
    previous = None
    for i, cue in enumerate(entries):
        path = f"$.{'items' if captions else 'cues'}[{i}]"
        start, end = interval(cue, grid, path)
        if not captions:
            require(
                previous is None or start >= previous,
                path,
                "歌詞行は重ならない昇順区間で指定してください",
            )
            previous = end
        for kind in ("words", "chars"):
            children(cue.get(kind, []), start, end, grid, path + "." + kind)
        style = {**doc.get("style", {}), **cue.get("style", {})}
        safe = style.get("safe", [0.05, 0.05, 0.95, 0.95])
        require(
            safe[0] < safe[2] and safe[1] < safe[3],
            path + ".style.safe",
            "セーフエリアの左上は右下より手前です",
        )
    return entries


def interval(entry, grid, path):
    try:
        start, end = (grid.time(entry[k]) for k in ("start", "end"))
    except (ValueError, TypeError, KeyError) as error:
        raise SceneError(path, str(error)) from error
    require(
        0 <= start < end,
        path,
        "時刻は0以上の開始と、開始より後の終了で指定してください",
    )
    return start, end


def children(entries, start, end, grid, path):
    previous = start
    for i, item in enumerate(entries):
        label = f"{path}[{i}]"
        low, high = interval(item, grid, label)
        require(
            start <= low < high <= end and previous <= low,
            label,
            "語・文字の時刻は親の区間内で重ならない昇順です",
        )
        previous = high
        children(item.get("chars", []), low, high, grid, label + ".chars")


def seconds(value):
    return f"{float(value):.9f}".rstrip("0").rstrip(".") + "s"


def timestamp(value):
    match = re.fullmatch(r"(\d+):(\d{2}):(\d{2})[,.](\d{3})", value.strip())
    if not match or int(match[2]) >= 60 or int(match[3]) >= 60:
        raise ValueError(f"字幕時刻が不正です: {value}")
    return (
        rational(int(match[1]) * 3600 + int(match[2]) * 60 + int(match[3]))
        + rational(match[4]) / 1000
    )


def import_srt(text):
    cues = []
    for block in re.split(
        r"\n[ \t]*\n", text.lstrip("\ufeff").strip().replace("\r\n", "\n")
    ):
        lines = block.splitlines()
        if not lines:
            continue
        if lines[0].strip().isdigit():
            lines = lines[1:]
        if not lines or "-->" not in lines[0] or len(lines) < 2:
            raise ValueError("SRTには開始 --> 終了と本文が必要です")
        start, end = lines[0].split("-->")
        cues.append(
            {
                "start": seconds(timestamp(start)),
                "end": seconds(timestamp(end)),
                "text": "\n".join(lines[1:]),
            }
        )
    return {"version": 1, "cues": cues}


def import_lrc(text, last_duration=4):
    entries = []
    offset = rational(0)
    for line in text.lstrip("\ufeff").splitlines():
        if match := re.fullmatch(r"\[offset:([+-]?\d+)\]", line.strip(), re.I):
            offset = rational(match[1]) / 1000
            continue
        tags = list(re.finditer(r"\[(\d+):(\d{2})(?:[.:](\d{1,3}))?\]", line))
        if not tags:
            if line.strip() and not re.fullmatch(r"\[[a-zA-Z]+:.*\]", line.strip()):
                raise ValueError("LRCの行には [分:秒.小数] が必要です")
            continue
        for match in tags:
            if int(match[2]) >= 60:
                raise ValueError("LRCの秒は60未満です")
            fraction = rational("0." + (match[3] or "0"))
            start = int(match[1]) * 60 + int(match[2]) + fraction
            entries.append((start, line[tags[-1].end() :]))
    entries.sort(key=lambda item: item[0])
    cues = []
    for i, (start, body) in enumerate(entries):
        if not body:
            continue
        end = (
            entries[i + 1][0]
            if i + 1 < len(entries)
            else start + rational(last_duration)
        )
        cues.append(
            {
                "start": seconds(start + offset),
                "end": seconds(end + offset),
                "text": body,
            }
        )
    return {"version": 1, "cues": cues}


def import_suno(doc):
    """alignedWords の word/startS/endS を文字列を保った語タイムラインにする。"""
    words = doc.get("alignedWords", doc.get("words")) if isinstance(doc, dict) else doc
    if not isinstance(words, list) or not words:
        raise ValueError("Suno形式には alignedWords 配列が必要です")
    cues, current = [], []

    def flush():
        if current:
            cues.append(
                {
                    "text": "".join(w["text"] for w in current),
                    "start": current[0]["start"],
                    "end": current[-1]["end"],
                    "words": list(current),
                }
            )
            current.clear()

    for entry in words:
        body = entry.get("word", entry.get("text"))
        if not isinstance(body, str):
            raise ValueError("Sunoの各語に word が必要です")
        low, high = (
            rational(entry[k])
            for k in (("startS", "endS") if "startS" in entry else ("start", "end"))
        )
        parts = body.split("\n")
        printable = sum(len(p) for p in parts)
        cursor = low
        for j, part in enumerate(parts):
            if j:
                flush()
            if part:
                stop = cursor + (high - low) * len(part) / max(1, printable)
                current.append(
                    {"text": part, "start": seconds(cursor), "end": seconds(stop)}
                )
                cursor = stop
    flush()
    return {"version": 1, "cues": cues}


def stamp(value):
    milliseconds = round(value * 1000)
    hours, tail = divmod(milliseconds, 3600000)
    minutes, tail = divmod(tail, 60000)
    sec, ms = divmod(tail, 1000)
    return f"{hours:02}:{minutes:02}:{sec:02},{ms:03}"


def export_srt(doc, grid):
    validate(doc, grid)
    return "\n\n".join(
        f"{i}\n{stamp(grid.time(c['start']))} --> {stamp(grid.time(c['end']))}\n{c['text']}"
        for i, c in enumerate(doc["cues"], 1)
    ) + ("\n" if doc["cues"] else "")


def export_lrc(doc, grid):
    validate(doc, grid)
    lines = []
    for cue in doc["cues"]:
        for time, body in (
            (grid.time(cue["start"]), cue["text"]),
            (grid.time(cue["end"]), ""),
        ):
            ms = round(time * 1000)
            minute, tail = divmod(ms, 60000)
            sec, milli = divmod(tail, 1000)
            # 明示終端の空行で、行の間の無音も維持する。
            if lines and not body and lines[-1] == f"[{minute:02}:{sec:02}.{milli:03}]":
                continue
            if body and "\n" in body:
                raise ValueError("LRCへの出力は1行歌詞に対応します")
            lines.append(f"[{minute:02}:{sec:02}.{milli:03}]{body}")
    # 次行の開始と終端が同時刻なら、空行を除き同時刻の重複を避ける。
    return (
        "\n".join(
            line
            for i, line in enumerate(lines)
            if not (
                line.endswith("]")
                and i + 1 < len(lines)
                and lines[i + 1].startswith(line)
            )
        )
        + "\n"
    )


def excerpt(doc, grid, start, end):
    """シーン時刻の半開区間で歌詞行をクリップし、抜粋の0秒へ移す。"""
    validate(doc, grid)
    cues = []
    for cue in doc["cues"]:
        low, high = (grid.time(cue[k]) for k in ("start", "end"))
        if low < end and high > start:
            cues.append(
                {
                    "text": cue["text"],
                    "start": seconds(max(low, start) - start),
                    "end": seconds(min(high, end) - start),
                }
            )
    return {"version": 1, "cues": cues}


def scene_export(args, doc):
    from scene import open_project

    project = open_project(args.scene, profile=args.profile)
    parts = getattr(project, "parts", None)
    if parts is None:
        source, start, end = project, 0, project.frames
    else:
        require(
            len(parts) == 1,
            "$.scene",
            "歌詞出力には単一シーンまたはそのプロファイルを指定してください",
        )
        source, start, end = parts[0]
    from diagnostics import protect

    protect(project, [args.out])
    require(
        args.out.resolve() != args.input.resolve()
        and (not args.out.exists() or not args.out.samefile(args.input)),
        "$.out",
        "出力先は入力と別のパスにしてください",
    )
    grid = source.music_grid
    out = excerpt(doc, grid, rational(start) / grid.fps, rational(end) / grid.fps)
    project.verify_assets()
    return out, grid


def configure_parser(parser):
    sub = parser.add_subparsers(dest="lyrics_command", required=True)
    for name in ("import", "export", "check"):
        p = sub.add_parser(name)
        p.add_argument("input", type=Path)
        p.add_argument("--fps", type=float, default=24)
        p.add_argument("--bpm", type=float, default=120)
        if name != "check":
            p.add_argument("--out", type=Path, required=True)
            p.add_argument(
                "--format",
                choices=("srt", "lrc", "suno") if name == "import" else ("srt", "lrc"),
            )
        if name == "import":
            p.add_argument("--last-duration", type=float, default=4)
        if name == "export":
            p.add_argument(
                "--scene",
                type=Path,
                help="シーンの拍グリッドと音声オフセットで時刻を評価",
            )
            p.add_argument(
                "--profile", help="プロファイル抜粋の開始を0秒にして両端をクリップ"
            )


def run(args):
    try:
        require(args.fps > 0, "$.fps", "fpsは正の値です")
        grid = BeatGrid({"bpm": args.bpm}, args.fps)
        if args.lyrics_command != "check":
            require(
                args.out.resolve() != args.input.resolve()
                and (not args.out.exists() or not args.out.samefile(args.input)),
                "$.out",
                "出力先は入力と別のパスにしてください",
            )
        if args.lyrics_command == "export":
            require(
                args.scene is not None or args.profile is None,
                "$.profile",
                "--profile には --scene が必要です",
            )
        if args.lyrics_command == "import":
            kind = args.format or args.input.suffix.lower().lstrip(".")
            if kind == "srt":
                doc = import_srt(args.input.read_text(encoding="utf-8-sig"))
            elif kind == "lrc":
                require(
                    args.last_duration > 0, "$.last-duration", "末尾の尺は正の値です"
                )
                doc = import_lrc(
                    args.input.read_text(encoding="utf-8-sig"), args.last_duration
                )
            elif kind in ("suno", "json"):
                doc = import_suno(read_json(args.input))
            else:
                raise ValueError("インポート形式を指定してください")
            validate(doc, grid)
            args.out.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
        else:
            doc = read_json(args.input)
            if args.lyrics_command == "export" and args.scene is not None:
                doc, grid = scene_export(args, doc)
            validate(doc, grid)
            if args.lyrics_command == "export":
                kind = args.format or args.out.suffix.lower().lstrip(".")
                if kind not in ("srt", "lrc"):
                    raise ValueError("出力形式は srt または lrc です")
                args.out.write_text(
                    export_srt(doc, grid) if kind == "srt" else export_lrc(doc, grid)
                )
        print(json.dumps({"ok": True, "cues": len(doc["cues"])}, ensure_ascii=False))
    except (ValueError, KeyError, TypeError, OSError) as error:
        print(
            json.dumps(
                {"ok": False, "path": getattr(error, "path", "$"), "error": str(error)},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 2
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    configure_parser(parser)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
