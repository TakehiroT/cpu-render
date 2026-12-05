"""Blenderなどの出力をフレーム単位で比較し、変更区間と対照画像を保存する。"""

import argparse
import base64
import bisect
import hashlib
import html
import io
import json
import math
import re
import struct
import subprocess
import sys
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image

from scene_io import require
from scene_output import staged_outputs


def png_format(path):
    with path.open("rb") as f:
        require(
            f.read(8) == b"\x89PNG\r\n\x1a\n",
            "$.input",
            f"PNGヘッダーが不正です: {path}",
        )
        profile = {}
        while True:
            size, name = struct.unpack(">I4s", f.read(8))
            if name == b"IHDR":
                w, h, depth, color, _, _, _ = struct.unpack(">IIBBBBB", f.read(size))
                profile.update(width=w, height=h, depth=depth, color=color)
            elif name in (b"gAMA", b"cHRM", b"sRGB", b"iCCP", b"cICP", b"sBIT"):
                profile[name.decode()] = hashlib.sha256(f.read(size)).hexdigest()
            elif name == b"IDAT":
                return profile
            elif name == b"IEND":
                raise ValueError(f"画素のないPNG: {path}")
            else:
                f.seek(size, 1)
            f.read(4)


def probe(path, *args):
    return json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", *args, "-of", "json", str(path)]
        )
    )


class Input:
    def __init__(self, path):
        self.path = path.resolve()
        self.sources = {self.path}
        self.start = 0
        self.audio = []
        self.pts = None
        self.timing = None
        self.durations = None
        if path.is_dir() or path.suffix.lower() == ".png":
            self.kind = "PNG"
            if path.is_dir():
                files = sorted(f for f in path.iterdir() if f.suffix.lower() == ".png")
                require(bool(files), "$.input", f"PNG連番がありません: {path}")
                entries = []
                for f in files:
                    match = re.fullmatch(r"(.*?)([0-9]+)", f.stem)
                    require(
                        match is not None,
                        "$.input",
                        f"末尾のフレーム番号がありません: {f.name}",
                    )
                    entries.append((int(match[2]), match[1], match[2], f))
                entries.sort(key=lambda e: e[0])
                self.start, prefix, digits, first = entries[0]
                width = len(digits) if digits.startswith("0") else 1
                for j, (n, p, d, f) in enumerate(entries, self.start):
                    require(
                        n == j
                        and p == prefix
                        and d == str(n).zfill(width)
                        and f.suffix == first.suffix,
                        "$.input",
                        f"連番に欠落・重複・命名差があります: {f.name}",
                    )
                pattern = (
                    str(path).replace("%", "%%")
                    + "/"
                    + prefix.replace("%", "%%")
                    + f"%0{width}d"
                    + first.suffix
                )
                self.args = [
                    "-f",
                    "image2",
                    "-start_number",
                    str(self.start),
                    "-start_number_range",
                    "1",
                    "-i",
                    pattern,
                ]
                files = [e[3] for e in entries]
            else:
                files = [path]
                self.args = ["-i", str(path)]
            self.sources.update(f.resolve() for f in files)
            self.format = png_format(files[0])
            for f in files[1:]:
                require(
                    png_format(f) == self.format,
                    "$.input",
                    f"連番内の画像形式・色管理が異なります: {f.name}",
                )
            self.frames = len(files)
        else:
            self.kind = "動画"
            data = probe(
                path,
                "-select_streams",
                "v:0",
                "-show_streams",
                "-show_frames",
                "-show_entries",
                "stream=width,height,pix_fmt,color_space,color_transfer,color_range,color_primaries,sample_aspect_ratio,time_base,avg_frame_rate,start_time,duration_ts:stream_side_data=rotation,displaymatrix:frame=best_effort_timestamp,duration,pkt_duration,width,height,pix_fmt,color_space,color_transfer,color_range,color_primaries",
            )
            require(
                data.get("streams") and data.get("frames"),
                "$.input",
                "映像ストリームがありません",
            )
            stream = data["streams"][0]
            self.format = {
                k: stream.get(k)
                for k in (
                    "width",
                    "height",
                    "pix_fmt",
                    "color_space",
                    "color_transfer",
                    "color_range",
                    "color_primaries",
                    "sample_aspect_ratio",
                    "side_data_list",
                )
            }
            tb = Fraction(stream["time_base"])
            self.pts = [int(f["best_effort_timestamp"]) * tb for f in data["frames"]]
            self.durations = [
                int(f.get("duration", f.get("pkt_duration", 0))) * tb
                for f in data["frames"]
            ]
            for field in (
                "width",
                "height",
                "pix_fmt",
                "color_space",
                "color_transfer",
                "color_range",
                "color_primaries",
            ):
                require(
                    len({f.get(field, stream.get(field)) for f in data["frames"]}) == 1,
                    "$.format",
                    "映像の途中で画素形式・色管理が変わっています",
                )
            require(
                "f32" not in stream["pix_fmt"]
                and "f16" not in stream["pix_fmt"]
                and stream.get("color_transfer") not in ("smpte2084", "arib-std-b67"),
                "$.format",
                "浮動小数点・HDR映像はSDR表示用に変換して比較してください",
            )
            last = data["frames"][-1]
            duration = stream.get("duration_ts")
            last_duration = last.get("duration", last.get("pkt_duration"))
            self.timing = (
                self.pts[-1] + int(last_duration) * tb
                if last_duration
                else self.pts[0] + int(duration) * tb
                if duration is not None
                else None
            )
            self.frames = len(self.pts)
            self.args = ["-noautorotate", "-i", str(path)]
            audio = probe(
                path,
                "-select_streams",
                "a",
                "-show_frames",
                "-show_entries",
                "stream=index,sample_rate,channels,channel_layout,time_base:frame=stream_index,best_effort_timestamp,nb_samples",
            )
            for track in audio.get("streams", []):
                rate = int(track["sample_rate"])
                clock = Fraction(track["time_base"])
                previous = None
                total = 0
                segments = []
                for row in audio.get("frames", []):
                    if row["stream_index"] != track["index"]:
                        continue
                    pts = int(row["best_effort_timestamp"]) * clock
                    if pts != previous:
                        segments.append([total, str(pts)])
                    count = int(row["nb_samples"])
                    total += count
                    previous = pts + Fraction(count, rate)
                self.audio.append(
                    {
                        "sample_rate": rate,
                        "channels": track["channels"],
                        "layout": track.get("channel_layout"),
                        "segments": segments,
                        "samples": total,
                    }
                )
        self.w, self.h = self.format["width"], self.format["height"]

    @contextmanager
    def decode(self):
        args = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            *self.args,
            "-map",
            "0:v:0",
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "rgba64le",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
        with subprocess.Popen(args, stdout=subprocess.PIPE) as p:
            try:
                yield p.stdout
                require(not p.stdout.read(1), "$.frames", "予期しない追加フレームです")
                if p.wait():
                    raise ValueError("映像のデコードに失敗しました")
            finally:
                p.stdout.close()
                if p.poll() is None:
                    p.terminate()

    def audio_digest(self):
        tracks = []
        for i, track in enumerate(self.audio):
            with subprocess.Popen(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-xerror",
                    "-i",
                    str(self.path),
                    "-map",
                    f"0:a:{i}",
                    "-c:a",
                    "pcm_f64le",
                    "-f",
                    "f64le",
                    "pipe:1",
                ],
                stdout=subprocess.PIPE,
            ) as proc:
                digest = hashlib.file_digest(proc.stdout, "sha256").hexdigest()
                proc.stdout.close()
                if proc.wait():
                    raise ValueError("音声のデコードに失敗しました")
            tracks.append({**track, "pcm_sha256": digest})
        return tracks


def thumbnail(rgba):
    image = Image.fromarray((rgba >> 8).astype(np.uint8))
    image.thumbnail((400, 250))
    # 透明領域とアルファ変化を表示できるよう、市松模様に載せる。
    y, x = np.indices((image.height, image.width))
    checker = np.where(((x // 10 + y // 10) % 2) == 0, 52, 76).astype(np.uint8)
    bg = Image.fromarray(checker).convert("RGB")
    bg.paste(image, mask=image.getchannel("A"))
    buf = io.BytesIO()
    bg.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def heat_image(diff, mask):
    # 色だけでなくアルファだけの変更も含めて赤橙色で表す。
    power = np.sqrt(diff.astype(float) / 65535) * 255
    rgba = np.empty((*diff.shape, 4), dtype=np.uint16)
    rgba[:] = [4600, 5500, 7900, 65535]
    rgba[mask, 0] = 65535
    rgba[mask, 1] = (np.minimum(250, power[mask] + 45) * 257).astype(np.uint16)
    return thumbnail(rgba)


def load_shots(path, before):
    if path is None:
        return []
    doc = json.loads(path.read_text())
    require(
        isinstance(doc, dict) and doc.get("frames") == before.frames,
        "$.shots",
        "編集表のフレーム数が一致しません",
    )
    if doc.get("mp4_sha256") and before.kind == "動画":
        with before.path.open("rb") as stream:
            require(
                hashlib.file_digest(stream, "sha256").hexdigest() == doc["mp4_sha256"],
                "$.shots",
                "編集表の元動画ハッシュが一致しません",
            )
    shots = doc.get("shots")
    require(isinstance(shots, list) and shots, "$.shots", "ショットがありません")
    prev = -1
    for row in shots:
        require(
            isinstance(row, dict)
            and type(row.get("start")) is int
            and prev < row["start"] < before.frames
            and isinstance(row.get("camera"), str),
            "$.shots",
            "各ショットに開始コマとカメラ名が必要です",
        )
        require(
            "blender_start" not in row or type(row["blender_start"]) is int,
            "$.shots",
            "Blender開始フレームは整数です",
        )
        prev = row["start"]
    require(shots[0]["start"] == 0, "$.shots", "編集表は0から開始してください")
    return shots


def compare(before, after, tolerance, min_pixels, allowed, visual, shots=()):
    require(
        before.kind == after.kind and before.format == after.format,
        "$.format",
        "入力形式・解像度・ビット深度・色管理・向きをそろえてください",
    )
    require(
        before.start == after.start
        and before.frames == after.frames
        and before.pts == after.pts
        and before.durations == after.durations
        and before.timing == after.timing,
        "$.timeline",
        "開始番号、フレーム数、または表示時刻が異なります",
    )
    require(
        all(before.start <= a < b <= before.start + before.frames for a, b in allowed),
        "$.allow",
        "許容区間がフレーム範囲外です",
    )
    w, h = before.w, before.h
    require(
        1 <= min_pixels <= w * h and math.isfinite(tolerance) and 0 <= tolerance <= 255,
        "$.threshold",
        "比較閾値が範囲外です",
    )
    require(
        before.kind != "動画" or before.timing is not None,
        "$.timeline",
        "最終フレームの終了時刻を特定できません",
    )
    starts = [s["start"] for s in shots]
    ranges = []
    peaks = []
    changed = 0
    outside = 0
    peak_images = None
    current = None

    def finish():
        if current and visual:
            peaks.append((current, peak_images))
            peaks.sort(
                key=lambda p: (not p[0]["allowed"], p[0]["peak_pixels"]), reverse=True
            )
            del peaks[8:]

    with before.decode() as old, after.decode() as new:
        for i in range(before.frames):
            a = old.read(w * h * 8)
            b = new.read(w * h * 8)
            require(
                len(a) == len(b) == w * h * 8,
                "$.frames",
                f"フレーム{i}が欠落しています",
            )
            count = 0
            if a != b:
                left = np.frombuffer(a, "<u2").reshape(h, w, 4)
                right = np.frombuffer(b, "<u2").reshape(h, w, 4)
                delta = np.max(np.abs(left.astype(np.int32) - right), axis=2)
                mask = delta > tolerance * 257
                count = int(mask.sum())
            if count < min_pixels:
                finish()
                current = None
                peak_images = None
                continue
            number = before.start + i
            permitted = any(a <= number < b for a, b in allowed)
            shot = shots[bisect.bisect_right(starts, i) - 1] if shots else {}
            if current is None or current["allowed"] != permitted or i in starts:
                finish()
                current = {
                    "start": number,
                    "end": number,
                    "allowed": permitted,
                    "peak_pixels": 0,
                }
                if shot:
                    current["camera"] = shot["camera"]
                current["source_start"] = (
                    shot["blender_start"] + i - shot["start"]
                    if "blender_start" in shot
                    else before.start + i
                )
                ranges.append(current)
            current["end"] = number + 1
            current["source_last"] = current["source_start"] + number - current["start"]
            changed += 1
            outside += int(not permitted)
            if count > current["peak_pixels"]:
                ys, xs = np.where(mask)
                current.update(
                    peak_frame=number,
                    peak_pixels=count,
                    bbox=[
                        int(xs.min()),
                        int(ys.min()),
                        int(xs.max()) + 1,
                        int(ys.max()) + 1,
                    ],
                    max_channel_delta=int(delta.max()),
                )
                if visual:
                    peak_images = [
                        thumbnail(left),
                        thumbnail(right),
                        heat_image(delta, mask),
                    ]
        finish()
    if before.pts is not None:
        for row in ranges:
            row["seconds"] = [
                float(before.pts[row["start"]]),
                float(
                    before.pts[row["end"]]
                    if row["end"] < before.frames
                    else before.timing
                ),
            ]
    original_audio = before.audio_digest()
    revised_audio = after.audio_digest()
    result = {
        "before": str(before.path),
        "after": str(after.path),
        "format": before.format,
        "frames": before.frames,
        "source_first_frame": before.start,
        "numbering": "PNG連番はファイル番号、動画・単一PNGは0始まり。endは含まない",
        "threshold_8bit": tolerance,
        "minimum_pixels": min_pixels,
        "allowed_ranges": allowed,
        "changed_frames": changed,
        "unexpected_frames": outside,
        "ranges": ranges,
        "audio_changed": original_audio != revised_audio,
        "audio_before": original_audio,
        "audio_after": revised_audio,
    }
    return result, peaks


def html_report(result, peaks):
    def esc(x):
        return html.escape(str(x))

    sections = []
    for r, images in sorted(peaks, key=lambda x: x[0]["start"]):
        figures = "".join(
            f'<figure><img alt="{label}" src="data:image/png;base64,{data}"><figcaption>{label}</figcaption></figure>'
            for label, data in zip(("変更前", "変更後", "画素差"), images, strict=True)
        )
        sections.append(
            f'<section><h2>{r["start"]}–{r["end"] - 1} コマ</h2><p>{esc(r.get("camera", ""))} · 素材フレーム {r["source_start"]}–{r["source_last"]} · 代表フレーム {r["peak_frame"]} · 変更 {r["peak_pixels"]:,} 画素</p><div class="images">{figures}</div></section>'
        )
    rows = "".join(
        f"<tr><td>{r['start']}–{r['end'] - 1}</td><td>{r['peak_frame']}</td><td>{r['peak_pixels']:,}</td><td>{'範囲外' if not r['allowed'] else '範囲内' if result['allowed_ranges'] else '指定なし'}</td></tr>"
        for r in result["ranges"]
    )
    table = (
        "<table><thead><tr><th>変更区間</th><th>代表コマ</th><th>変更画素</th><th>許容区間</th></tr></thead><tbody>"
        + rows
        + "</tbody></table>"
        if rows
        else ""
    )
    audio = (
        "変更あり"
        if result["audio_changed"]
        else "一致"
        if result["audio_before"]
        else "音声なし"
    )
    return f"""<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>映像差分レビュー</title><style>
    *{{box-sizing:border-box}}body{{margin:0;background:#15202b;color:#e7eff5;font:16px/1.55 system-ui,sans-serif}}main{{max-width:1180px;margin:auto;padding:32px 4vw}}h1{{font-size:30px}}h2{{font-size:20px}}p,figcaption{{color:#bed3dc}}section{{margin:30px 0}}figure{{margin:0}}img{{width:100%;height:auto}}.images{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}th,td{{text-align:left;padding:6px 16px 6px 0;border-bottom:1px solid #435665}}small{{overflow-wrap:anywhere}}@media(max-width:660px){{.images{{grid-template-columns:1fr}}}}
    </style><main><h1>映像差分レビュー</h1><small>{esc(Path(result["before"]).name)} → {esc(Path(result["after"]).name)}</small><h2>{result["frames"]} コマ中 {result["changed_frames"]} コマに変更</h2><p>許容区間外 {result["unexpected_frames"]} コマ · 音声 {audio} · チャンネル差 &gt; {result["threshold_8bit"]:g}/255 · {result["minimum_pixels"]} 画素以上</p>{table}{"<p>変更面積の大きい最大8区間を表示しています。許容区間外を優先します。</p>" if len(result["ranges"]) > 8 else ""}{"".join(sections)}</main></html>"""


def main():
    if sys.argv[1:2] == ["quality"]:
        from shot_quality import run
        from cli import CLIArgumentParser
        parser = CLIArgumentParser(description="シーンの白飛び・顔露出・見切れを検査")
        parser.add_argument("scene", type=Path)
        parser.add_argument("--out", type=Path, required=True)
        parser.add_argument("--frame", type=int, action="append")
        parser.add_argument("--bakes", type=Path)
        args = parser.parse_args(sys.argv[2:])
        if run(args.scene,args.out,args.frame,args.bakes):
            raise SystemExit(1)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--html", type=Path)
    parser.add_argument("--threshold", type=float, default=0)
    parser.add_argument("--min-pixels", type=int, default=1)
    parser.add_argument("--allow", action="append", default=[], metavar="START:END")
    parser.add_argument(
        "--shots",
        type=Path,
        help="基準映像の編集表（マニフェスト、またはframesとshotsのJSON）",
    )
    parser.add_argument(
        "--allow-audio", action="store_true", help="音声の差し替えを許容する"
    )
    parser.add_argument(
        "--review-only",
        action="store_true",
        help="差分を報告し、比較可能であれば成功終了",
    )
    args = parser.parse_args()
    paths = [args.out] + ([args.html] if args.html else [])
    require(
        args.out.suffix.lower() == ".json"
        and (not args.html or args.html.suffix.lower() == ".html"),
        "$.out",
        "出力はJSON / HTMLです",
    )
    require(
        not {p.resolve() for p in paths}
        & {args.before.resolve(), args.after.resolve()},
        "$.out",
        "入力と出力が重複しています",
    )
    require(
        not args.shots or args.shots.resolve() not in {p.resolve() for p in paths},
        "$.out",
        "編集表と出力が重複しています",
    )
    allowed = [tuple(int(v) for v in r.split(":")) for r in args.allow]
    before, after = Input(args.before), Input(args.after)
    destinations = {p.resolve() for p in paths}
    require(
        len(destinations) == len(paths)
        and not destinations & (before.sources | after.sources),
        "$.out",
        "入力素材と出力、または出力同士が重複しています",
    )
    result, peaks = compare(
        before,
        after,
        args.threshold,
        args.min_pixels,
        allowed,
        bool(args.html),
        load_shots(args.shots, before),
    )
    result["allow_audio"] = args.allow_audio
    result["review_only"] = args.review_only
    with staged_outputs(paths) as staged:
        staged[0].write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        if args.html:
            staged[1].write_text(html_report(result, peaks))
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "frames",
                    "changed_frames",
                    "unexpected_frames",
                    "audio_changed",
                )
            }
        )
    )
    return (
        3
        if not args.review_only
        and (
            result["unexpected_frames"]
            or (result["audio_changed"] and not args.allow_audio)
        )
        else 0
    )


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (
        ValueError,
        OSError,
        struct.error,
        KeyError,
        subprocess.SubprocessError,
    ) as exc:
        print(
            json.dumps(
                {"ok": False, "error": str(exc), "path": getattr(exc, "path", "$")},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        sys.exit(2)
