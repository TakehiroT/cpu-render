"""LLMの境界外IRを検証し、決定論下書き・物理選別・既存テイク選考へ渡す。"""

import copy
import html
import os
import random
from pathlib import Path

from blink import rebase_scene
from lyrics import validate as validate_lyrics
from move_library import MOVES
from scene_io import read_json, require
from score import validate
from score_compile import compile_score, music_grid, physical_gate
from timeline import rational

STYLES = ("idol", "rhythm", "dynamic", "mixed")


def context(scene_path, lyrics_path):
    scene = read_json(scene_path)
    tempo = copy.deepcopy(scene.get("timeline", {}).get("tempo", {"bpm": 120}))
    file = tempo.pop("file", None)
    tempo.setdefault("bpm", 120)
    if file:
        tempo["beatsFile"] = os.path.relpath(
            scene_path.parent / file, lyrics_path.parent
        )
    prototype = {"music": tempo}
    grid = music_grid(
        prototype,
        lyrics_path,
        scene["fps"],
        scene.get("audio", {}).get("offsetSeconds", 0),
    )
    lyrics = read_json(lyrics_path)
    validate_lyrics(lyrics, grid)
    return scene, tempo, grid, lyrics


def prompt(scene_path, lyrics_path, count):
    scene, music, grid, lyrics = context(scene_path, lyrics_path)
    return {
        "instruction": "振付scoreのJSON配列のみ出力。スキーマの未知キーは禁止。ゼロ始まり絶対拍で全曲を構成し、語彙・手指・視線・強度を歌詞へ合わせ、各ムーブを2拍以上にする。外部モーションは禁止。",
        "count": count,
        "durationBeats": float(
            grid.beat(rational(scene["frames"]) / rational(scene["fps"]))
        ),
        "music": music,
        "lyrics": lyrics,
        "moves": MOVES,
        "schema": read_json(Path(__file__).with_name("score.schema.json")),
    }


def mock_scores(scene_path, lyrics_path, count, seed):
    """外部モデルを呼ばない明示的な決定論下書き。歌詞の語感・歌唱区間・拍を使う。"""
    scene, music, grid, lyrics = context(scene_path, lyrics_path)
    duration = float(grid.beat(rational(scene["frames"]) / rational(scene["fps"])))
    require(duration > 0, "$.duration", "曲に正の拍数が必要です")
    cues = [
        (
            float(grid.beat(grid.time(c["start"]))),
            float(grid.beat(grid.time(c["end"]))),
            c["text"],
        )
        for c in lyrics["cues"]
    ]
    scores = []
    for candidate in range(count):
        rng = random.Random(seed + candidate * 65537)
        style = STYLES[candidate % len(STYLES)]
        sections = []
        beat = 0.0
        while beat < duration - 1e-7:
            stop = min(duration, beat + 16)
            # セクション末尾の極小クリップを避け、前のフレーズへ統合する。
            if 0 < duration - stop < 2:
                stop = duration
            text = " ".join(t for lo, hi, t in cues if hi > beat and lo < stop)
            singing = bool(text)
            kind = (
                "Intro"
                if not sections and not singing
                else "Outro"
                if not singing and stop == duration
                else "Chorus"
                if any(w in text for w in ("きみ", "キミ", "未来", "漏", "ピピ"))
                else "Verse"
            )
            names = [
                n
                for n, spec in MOVES.items()
                if style == "mixed" or spec["category"] == style
            ]
            moves = []
            start = beat
            while start < stop - 1e-7:
                end = min(stop, start + 4)
                if 0 < stop - end < 2:
                    end = stop
                name = rng.choice(names)
                if "聴" in text or "聞" in text:
                    name = "listen_headphones"
                elif "きみ" in text or "キミ" in text:
                    name = "camera_point"
                move = {
                    "move": name,
                    "startBeat": start,
                    "endBeat": end,
                    "intensity": round(rng.uniform(0.45, 0.72), 3),
                    "mirror": bool(rng.randrange(2)),
                }
                if name == "camera_point":
                    move["hand"] = {"pose": "point", "side": "right"}
                elif name == "peace_sign":
                    move["hand"] = {"pose": "peace", "side": "right"}
                elif name == "mic_sing":
                    move["hand"] = {"pose": "mic_hold", "side": "right"}
                if singing:
                    move["gaze"] = "camera"
                moves.append(move)
                start = end
            sections.append(
                {
                    "id": f"{kind.lower()}-{len(sections) + 1}",
                    "kind": kind,
                    "startBeat": beat,
                    "endBeat": stop,
                    "moves": moves,
                }
            )
            beat = stop
        scores.append(
            validate(
                {
                    "version": 1,
                    "title": f"{style}-{candidate:02d}",
                    "music": copy.deepcopy(music),
                    "durationBeats": duration,
                    "sections": sections,
                }
            )
        )
    return scores


def draft(args):
    from frame_cache import renderer_version
    from scene import Scene
    from take_tournament import (
        BASE,
        parameters,
        scores,
        sha,
        ensure_bakes,
        render_preview,
        write_json,
    )

    scene_path, lyrics_path, out = (
        Path(p).resolve() for p in (args.scene, args.lyrics, args.out_dir)
    )
    require(2 <= args.count <= 16, "$.count", "候補数は2〜16です")
    require(not out.exists(), "$.outDir", "新しい出力フォルダを指定してください")
    engine = renderer_version()
    input_hashes = {scene_path: sha(scene_path), lyrics_path: sha(lyrics_path)}
    request = prompt(scene_path, lyrics_path, args.count)
    if args.prompt_out:
        require(
            not args.prompt_out.exists(),
            "$.promptOut",
            "入力保護のため新しいファイルを指定してください",
        )
        args.prompt_out.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.prompt_out, request)
    raw = (
        read_json(args.responses)
        if args.responses
        else mock_scores(scene_path, lyrics_path, args.count, args.seed)
    )
    require(
        isinstance(raw, list) and len(raw) == args.count,
        "$.responses",
        "指定候補数と同じscore配列が必要です",
    )
    out.mkdir(parents=True)
    candidates, rejected = [], []
    base_doc = read_json(scene_path)
    sampling = sorted(
        {
            min(base_doc["frames"] - 1, round(base_doc["frames"] * v))
            for v in (0.15, 0.5, 0.85)
        }
    )
    for i, doc in enumerate(raw):
        identifier = f"score-{i:03d}"
        try:
            validate(doc)
            # LLM出力のテンポを実楽曲の正本と照合し、時刻解釈のずれを拒否。
            require(
                doc["music"] == request["music"]
                and abs(doc["durationBeats"] - request["durationBeats"]) < 1e-6,
                "$.music",
                "候補の音楽グリッドと曲尺は入力の正本と一致させてください",
            )
            score_path = out / (identifier + ".json")
            resolved = copy.deepcopy(doc)
            if "beatsFile" in resolved["music"]:
                resolved["music"]["beatsFile"] = os.path.relpath(
                    lyrics_path.parent / doc["music"]["beatsFile"], out
                )
            write_json(score_path, resolved)
            info = compile_score(
                score_path, scene_path, args.node, out / identifier, bake=False
            )
            production = read_json(Path(info["scene"]))
            rebase_scene(production, out / identifier, out)
            production_path = out / (identifier + ".scene.json")
            preview_path = out / (identifier + ".preview.scene.json")
            write_json(production_path, production)
            write_json(
                preview_path, {**production, "resolution": [960, 540], "samples": 1}
            )
            scene = Scene(preview_path, bakes=getattr(args, "bakes", None))
            ensure_bakes(scene)
            gate = physical_gate(scene)
            from score_quality import collision_gate

            gate["selfCollisionProxy"] = collision_gate(scene)
            gate["ok"] = gate["ok"] and gate["selfCollisionProxy"]["ok"]
            if not gate["ok"]:
                rejected.append(
                    {"id": identifier, "reason": "physical_gate", "gate": gate}
                )
                continue
            images = [out / f"{identifier}.{f}.png" for f in sampling]
            value, metrics = (
                scores(scene, sampling, images) if args.render else (0.0, [])
            )
            candidate = {
                "id": identifier,
                "style": doc.get("title", identifier),
                "parameters": parameters(BASE),
                "score": value,
                "samples": metrics,
                "physicalGate": gate,
                "scoreFile": score_path.name,
                "scoreSha256": sha(score_path),
                "productionScene": production_path.name,
                "productionSceneSha256": sha(production_path),
                "previewScene": preview_path.name,
                "previewSceneSha256": sha(preview_path),
                "assets": dict(scene.hashes),
                "images": [p.name for p in images] if args.render else [],
            }
            if args.render:
                video = out / (identifier + ".mp4")
                end = min(scene.frames, sampling[1] + round(scene.fps * 2))
                start = max(0, end - round(scene.fps * 4))
                candidate["previewRange"] = [start, end]
                candidate["previewVideo"] = video.name
                candidate["frameSha256"] = render_preview(scene, start, end, video)
            scene.verify_assets()
            candidates.append(candidate)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            rejected.append({"id": identifier, "reason": str(exc)})
    ranked = sorted(candidates, key=lambda c: (-c["score"], c["id"]))[:4]
    require(
        renderer_version() == engine,
        "$.renderer",
        "候補生成中に実装が更新されました。再実行してください",
    )
    require(
        all(sha(path) == expected for path, expected in input_hashes.items()),
        "$.inputs",
        "候補生成中に入力が更新されました",
    )
    manifest = {
        "version": 1,
        "kind": "score-tournament",
        "renderer": engine,
        "sourceScene": str(scene_path),
        "sourceSceneSha256": sha(scene_path),
        "sourceAssets": {},
        "lyricsSha256": sha(lyrics_path),
        "generator": "external-llm-file"
        if args.responses
        else "deterministic-local-draft",
        "seed": args.seed,
        "range": ranked[0].get("previewRange", [0, base_doc["frames"]])
        if ranked
        else [],
        "scoringFrames": sampling,
        "candidates": candidates,
        "rejected": rejected,
        "topFour": [c["id"] for c in ranked],
        "selectionPolicy": {
            "method": "物理ゲートで不合格を除外した後、既存take_tournament.scoresで構図・露出を採点。採用は人が行う。"
        },
        "productionResolution": base_doc["resolution"],
        "previewResolution": [960, 540],
    }
    write_json(out / "manifest.json", manifest)
    cards = []
    for c in ranked:
        media = (
            f'<video controls muted loop src="{c["previewVideo"]}"></video>'
            if "previewVideo" in c
            else ""
        )
        cards.append(
            f"<article><h2>{html.escape(c['id'])} {html.escape(c['style'])}</h2>{media}<p>物理PASS、構図評価 {c['score']:.3f}</p><code>cpu-render direct choose manifest.json --candidate {c['id']} --selected-by YOUR_NAME --preferences preferences.json --out selected.json</code></article>"
        )
    (out / "comparison.html").write_text(
        '<!doctype html><html lang="ja"><meta charset="utf-8"><title>自前振付候補</title><style>body{font:16px system-ui;max-width:1100px;margin:auto}video{max-width:100%}code{overflow-wrap:anywhere}</style><h1>振付候補：映像を見て採用してください</h1>'
        + "".join(cards)
    )
    return {
        "ok": bool(candidates),
        "manifest": str(out / "manifest.json"),
        "comparison": str(out / "comparison.html"),
        "accepted": len(candidates),
        "rejected": len(rejected),
        "topFour": manifest["topFour"],
        "generator": manifest["generator"],
    }
