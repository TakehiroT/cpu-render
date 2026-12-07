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
                    not set(move).intersection(("step", "weightShift", "turnDegrees")),
                    label,
                    "外部クリップでは step / weightShift / turnDegrees は指定できません",
                )
            if "beatMap" in move:
                _validate_beat_map(move["beatMap"], label + ".beatMap")
            require(
                "upperPose" not in move or move["upperPose"] in poses,
                label + ".upperPose",
                "未登録の上半身ポーズです",
            )
            require(
                "upperMove" not in move
                or move["upperMove"] in MOVES
                or move["upperMove"] in clips,
                label + ".upperMove",
                "未登録の上半身ムーブまたはクリップです",
            )
            require(
                "upperMirror" not in move or "upperMove" in move,
                label + ".upperMirror",
                "upperMirror は upperMove と併用してください",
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
        "index-clips", help="外部BVHフォルダをダウンビート頭出し・左右ミラー・エネルギー・姿勢署名付きライブラリへ索引化"
    )
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--preset", default="auto", help="リターゲットプリセット（auto / actorcore）")
    p.add_argument("--beats", type=int, default=8)
    p.add_argument("--bpm", type=float, default=104.0)
    p.add_argument("--tempo-scale", type=float, default=1.0, help="倍テン同期倍率（例: 2.0で8拍ルーチンを4遅拍枠へ配置）")
    p.add_argument("--license", default="LicenseRef-External-Mocap")
    p.add_argument("--no-mirror", action="store_true", help="左右ミラー版の自動登録を無効化する")
    p.add_argument("--recursive", action="store_true", help="サブディレクトリ配下のBVHも再帰的に索引化する")

    p = subs.add_parser(
        "hybridize", help="既存scoreにモーションライブラリを反復抑止ビーム探索で合成しハイブリッドscoreを生成"
    )
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--score", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--upper-accents", action="store_true", help="キメ拍の上半身へ自前ジェスチャを重ね掛けする")
    p.add_argument("--remix-upper", action="store_true", help="別BVHの上半身をクロスリミックスしてバリエーションを増幅する")
    p.add_argument("--remix-rate", type=float, default=0.40, help="上下半身クロスリミックスの適用率 0.0〜1.0")
    p.add_argument("--exclude-license", action="append", default=[], help="除外するライセンスID（複数指定可）")
    p.add_argument("--prefer-tag", action="append", default=[], help="優先するスタイルタグ（複数指定可）")
    p.add_argument("--seed", type=int, default=0)

    p = subs.add_parser(
        "arrange", help="Song Structure IR (song_ir.json) とモーションライブラリから全曲ダンス振付を自動編成"
    )
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--song-ir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="出力 score.json のパス")
    p.add_argument("--report-out", type=Path, help="編成レポート JSON の保存先（任意）")
    p.add_argument("--title", default="Auto Arranged Dance")
    p.add_argument("--phrase-beats", type=int, default=None, help="1振付スロットの基準拍数（省略時はライブラリの中央値拍数に自動一致）")
    p.add_argument("--tempo-mult", type=float, default=1.0, help="曲テンポ倍率（倍テン曲には 2.0 を指定）")
    p.add_argument("--clip-speed", type=float, default=1.0, help="クリップ再生速度の目標倍率（例: 1.25でアップテンポにキレを上げる）")
    p.add_argument("--first-beat", type=float, default=None, help="曲の1拍目ダウンビート時刻[秒]を上書き指定")
    p.add_argument("--remix-upper", action="store_true", help="上下半身クロスリミックスを有効化する（既定は全身連動を維持するためOFF）")
    p.add_argument("--remix-rate", type=float, default=0.35)
    p.add_argument("--upper-accents", action="store_true")
    p.add_argument("--exclude-license", action="append", default=[])
    p.add_argument("--prefer-tag", action="append", default=[])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--scene", type=Path, help="指定すると編成済みスコアを即座にシーンへコンパイルする")
    p.add_argument("--node", default="sophia", help="--scene 指定時の対象モデルノード名")
    p.add_argument("--compile-dir", type=Path, help="--scene 指定時のコンパイル出力ディレクトリ")
    p.add_argument("--bake", action="store_true", help="--scene コンパイル後に SpringBone/振付ベイクまで実行")

    p = subs.add_parser(
        "import-aist", help="AIST++ motions.zip または .pkl 群を標準ヒューマノイドBVHへ変換・インポート"
    )
    p.add_argument("source", type=Path, help="motions.zip / .pkl / フォルダ")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--genres", default="", help="取り込むジャンル（カンマ区切り、例: lock,pop,waack,house,street_jazz）")
    p.add_argument("--per-genre", type=int, default=3, help="1ジャンルあたりの最大取り込み数（0で全件）")
    p.add_argument("--fps", type=float, default=60.0)
    p.add_argument("--max-seconds", type=float, default=20.0)
    p.add_argument("--license", default="LicenseRef-AIST-Research-Only")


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
            include_mirror=not args.no_mirror,
            recursive=args.recursive,
        )
        result = {
            "ok": True,
            "out": str(args.out),
            "phraseCount": lib["phraseCount"],
            "includeMirror": lib["includeMirror"],
        }
    elif args.score_command == "hybridize":
        import os
        from motion_library import compose_hybrid_score

        lib_doc = read_json(args.library)
        base_doc = load(args.score)
        hybrid = compose_hybrid_score(
            lib_doc,
            base_doc,
            library_dir=args.library.resolve().parent,
            base_score_dir=args.score.resolve().parent,
            out_score_dir=args.out.resolve().parent,
            add_upper_accents=args.upper_accents,
            remix_upper=args.remix_upper,
            remix_rate=args.remix_rate,
            exclude_licenses=args.exclude_license,
            preferred_tags=args.prefer_tag,
            seed=args.seed,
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
    elif args.score_command == "arrange":
        from motion_library import arrange_score_from_song_ir

        lib_doc = read_json(args.library)
        song_ir_doc = read_json(args.song_ir)
        arranged, report = arrange_score_from_song_ir(
            lib_doc,
            song_ir_doc,
            library_dir=args.library.parent,
            out_score_dir=args.out.parent,
            title=args.title,
            phrase_beats=args.phrase_beats,
            tempo_multiplier=args.tempo_mult,
            clip_speed=args.clip_speed,
            first_beat_override=args.first_beat,
            remix_upper=args.remix_upper,
            remix_rate=args.remix_rate,
            add_upper_accents=args.upper_accents,
            preferred_tags=args.prefer_tag,
            exclude_licenses=args.exclude_license,
            seed=args.seed,
        )
        validate(arranged)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(arranged, ensure_ascii=False, indent=2) + "\n")
        if args.report_out:
            args.report_out.parent.mkdir(parents=True, exist_ok=True)
            args.report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        result = {
            "ok": True,
            "out": str(args.out),
            "scoreSha256": digest(arranged),
            **report,
        }
        if args.scene:
            from score_compile import compile_score

            comp_dir = args.compile_dir or (args.out.parent / f"{args.out.stem}_compiled")
            compiled_res = compile_score(
                args.out, args.scene, args.node, comp_dir, bake=args.bake
            )
            result["compiled"] = compiled_res
    elif args.score_command == "import-aist":
        from aist_import import import_aist_motions

        genres = [g.strip() for g in args.genres.split(",") if g.strip()] if args.genres else None
        result = import_aist_motions(
            args.source,
            args.out_dir,
            genres=genres,
            per_genre=args.per_genre,
            target_fps=args.fps,
            max_seconds=args.max_seconds,
            license_id=args.license,
        )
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
