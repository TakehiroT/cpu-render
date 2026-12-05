"""拍を唯一の時刻表現とする振付スコアIR。生成AIはこの境界の外で動く。"""

import argparse
import hashlib
import json
from pathlib import Path

from jsonschema import Draft202012Validator

from scene_io import read_json, require
from timeline import BeatGrid


def canonical(doc):
    return json.dumps(
        doc, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _validate_beat_map(bm, path):
    require(
        bm[0][0] == 0
        and bm[-1][0] == 1
        and all(
            bm[k][0] < bm[k + 1][0] and bm[k][1] <= bm[k + 1][1]
            for k in range(len(bm) - 1)
        ),
        path,
        "beatMap は入力が厳密増加・出力が非減少の [0,?]〜[1,?] ペアで指定してください",
    )


def validate(doc):
    from move_library import MOVES

    schema = read_json(Path(__file__).with_name("score.schema.json"))
    error = next(Draft202012Validator(schema).iter_errors(doc), None)
    require(
        error is None, error.json_path if error else "$", error.message if error else ""
    )
    # 呼び出し側がread_jsonを経由しない辞書でもNaN/Infinityを受け付けない。
    canonical(doc)
    require(
        not ("beatsFile" in doc["music"] and "changes" in doc["music"]),
        "$.music",
        "外部拍列とテンポ変更マップは併用できません",
    )
    BeatGrid({k: v for k, v in doc["music"].items() if k != "beatsFile"}, 30)
    require(
        not (set(doc.get("phrases", {})) & set(MOVES)),
        "$.phrases",
        "組込語彙と同じ名前は登録できません",
    )
    clips = doc.get("clips", {})
    require(
        not (set(clips) & set(MOVES)) and not (set(clips) & set(doc.get("phrases", {}))),
        "$.clips",
        "組込語彙や採取フレーズと同じ名前のクリップは登録できません",
    )
    for cname, cspec in clips.items():
        if "firstFrame" in cspec and "lastFrame" in cspec:
            require(
                cspec["firstFrame"] < cspec["lastFrame"],
                f"$.clips.{cname}",
                "firstFrame は lastFrame より小さく指定してください",
            )
        if "beatMap" in cspec:
            _validate_beat_map(cspec["beatMap"], f"$.clips.{cname}.beatMap")
    poses = {p.stem for p in Path(__file__).with_name("poses").glob("*.json")}
    ids, previous = set(), 0
    for i, section in enumerate(doc["sections"]):
        path = f"$.sections[{i}]"
        low, high = section["startBeat"], section["endBeat"]
        require(
            previous <= low < high <= doc["durationBeats"],
            path,
            "セクションは曲内の重ならない昇順区間です",
        )
        require(section["id"] not in ids, path + ".id", "セクションIDが重複しています")
        ids.add(section["id"])
        previous = high
        previous_move = low
        for j, move in enumerate(section["moves"]):
            label = path + f".moves[{j}]"
            require(
                previous_move <= move["startBeat"] < move["endBeat"] <= high,
                label,
                "ムーブはセクション内の重ならない昇順区間です",
            )
            previous_move = move["endBeat"]
            require(
                move["move"] in MOVES
                or move["move"] in doc.get("phrases", {})
                or move["move"] in clips,
                label + ".move",
                "未登録の自前ムーブです",
            )
            if move["move"] in doc.get("phrases", {}):
                require(
                    not set(move).intersection(("step", "weightShift", "turnDegrees")),
                    label,
                    "採取フレーズの移動/旋回は素材から指定します",
                )
            if move["move"] in clips:
                require(
                    not set(move).intersection(("step", "weightShift", "turnDegrees", "mirror")),
                    label,
                    "外部クリップでは step / weightShift / turnDegrees / mirror は指定できません",
                )
            if "beatMap" in move:
                _validate_beat_map(move["beatMap"], label + ".beatMap")
            require(
                "upperPose" not in move or move["upperPose"] in poses,
                label + ".upperPose",
                "未登録の上半身ポーズです",
            )
            require(
                "upperMove" not in move or move["upperMove"] in MOVES,
                label + ".upperMove",
                "未登録の上半身ジェスチャームーブです",
            )
    return doc


def load(path):
    return validate(read_json(Path(path)))


def digest(doc):
    """JSONの空白・辞書キー順に依存しないIR内容ハッシュ。外部拍列はコンパイラで追加する。"""
    return hashlib.sha256(canonical(validate(doc))).hexdigest()


def configure_parser(parser):
    subs = parser.add_subparsers(dest="score_command", required=True)
    p = subs.add_parser("validate", help="strict schemaと拍・語彙の参照を検査")
    p.add_argument("input", type=Path)
    p = subs.add_parser("compile", help="IRから外部モーション不要の振付・シーンを生成")
    p.add_argument("input", type=Path)
    p.add_argument("--scene", type=Path, required=True)
    p.add_argument("--node", required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--bake", action="store_true")
    p = subs.add_parser("moves", help="自前語彙とライセンスを一覧")
    del p
    p = subs.add_parser(
        "draft", help="歌詞と拍から複数候補を作る。LLM応答はファイル境界で取り込む"
    )
    p.add_argument("--scene", type=Path, required=True)
    p.add_argument("--node", required=True)
    p.add_argument("--lyrics", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bakes", type=Path, help="内容アドレス付きベイクの共有先")
    p.add_argument(
        "--responses",
        type=Path,
        help="外部LLMが出したscoreの配列JSON。省略時はローカル決定論下書き",
    )
    p.add_argument("--prompt-out", type=Path, help="外部LLM用の入力文を保存")
    p.add_argument("--render", action="store_true", help="代表静止画と比較ページを生成")
    p = subs.add_parser(
        "index-clips", help="外部BVHフォルダをダウンビート頭出し・エネルギー・姿勢署名付きライブラリへ索引化"
    )
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--preset", default="actorcore")
    p.add_argument("--beats", type=int, default=8)
    p.add_argument("--bpm", type=float, default=104.0)
    p.add_argument("--tempo-scale", type=float, default=1.0, help="倍テン同期倍率（例: 2.0で8拍ルーチンを4遅拍枠へ配置）")
    p.add_argument("--license", default="LicenseRef-External-Mocap")
    p = subs.add_parser(
        "hybridize", help="既存scoreにモーションライブラリを反復抑止ビーム探索で合成しハイブリッドscoreを生成"
    )
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--score", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--upper-accents", action="store_true", help="キメ拍の上半身へ自前ジェスチャを重ね掛けする")


def run(args):
    if args.score_command == "validate":
        doc = load(args.input)
        result = {
            "ok": True,
            "scoreSha256": digest(doc),
            "sections": len(doc["sections"]),
        }
    elif args.score_command == "moves":
        from move_library import MOVES

        result = {
            "ok": True,
            "license": "MIT",
            "provenance": "本リポジトリの数式・ポーズを自前制作。購入モーション・推定モデル不使用。",
            "moves": MOVES,
        }
    elif args.score_command == "compile":
        from score_compile import compile_score

        result = compile_score(
            args.input, args.scene, args.node, args.out_dir, bake=args.bake
        )
    elif args.score_command == "index-clips":
        from gltf import Model
        from motion_library import index_directory

        lib = index_directory(
            Model(args.model),
            args.dir,
            args.out,
            preset=args.preset,
            phrase_beats=args.beats,
            target_bpm=args.bpm,
            tempo_scale=args.tempo_scale,
            license_id=args.license,
        )
        result = {"ok": True, "out": str(args.out), "phraseCount": lib["phraseCount"]}
    elif args.score_command == "hybridize":
        import os
        from motion_library import compose_hybrid_score

        lib_doc = read_json(args.library)
        base_doc = load(args.score)
        hybrid = compose_hybrid_score(
            lib_doc,
            base_doc,
            library_dir=args.library.parent,
            out_score_dir=args.out.parent,
            add_upper_accents=args.upper_accents,
        )
        # 元スコア由来の相対素材パス（beatsFile / phrases）を出力先フォルダ基準へ再基準化する
        src_dir = args.score.resolve().parent
        dst_dir = args.out.resolve().parent
        if "beatsFile" in hybrid.get("music", {}):
            hybrid["music"]["beatsFile"] = os.path.relpath(
                (src_dir / hybrid["music"]["beatsFile"]).resolve(), dst_dir
            )
        for pname, pval in list(hybrid.get("phrases", {}).items()):
            hybrid["phrases"][pname] = os.path.relpath(
                (src_dir / pval).resolve(), dst_dir
            )
        validate(hybrid)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(hybrid, ensure_ascii=False, indent=2) + "\n")
        result = {
            "ok": True,
            "out": str(args.out),
            "scoreSha256": digest(hybrid),
            "clips": len(hybrid.get("clips", {})),
        }
    else:
        from score_draft import draft

        result = draft(args)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["ok"] else 3


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    configure_parser(parser)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
