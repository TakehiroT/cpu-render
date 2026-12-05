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
                move["move"] in MOVES or move["move"] in doc.get("phrases", {}),
                label + ".move",
                "未登録の自前ムーブです",
            )
            if move["move"] in doc.get("phrases", {}):
                require(
                    not set(move).intersection(("step", "weightShift", "turnDegrees")),
                    label,
                    "採取フレーズの移動/旋回は素材から指定します。mirror/intensityで調整してください",
                )
            require(
                "upperPose" not in move or move["upperPose"] in poses,
                label + ".upperPose",
                "未登録の上半身ポーズです",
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
