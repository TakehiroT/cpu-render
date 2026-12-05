"""テイクの代表画像を匿名の総当たりペアにし、VLMの助言を記録する。"""

import hashlib
import io
import itertools
import json
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from frame_cache import fingerprint
from scene_io import read_json, require


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, doc):
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")


def make_pairs(manifest, destination):
    data = manifest.read_bytes()
    doc = json.loads(data)
    ids = doc["topFour"]
    require(2 <= len(ids) <= 4 and len(set(ids)) == len(ids), "$.topFour", "2〜4候補を指定してください")
    root = manifest.resolve().parent
    rows = {}
    for identifier in ids:
        choices = [c for c in doc["candidates"] if c["id"] == identifier]
        require(len(choices) == 1, "$.candidates", "候補を一意に特定できません")
        images = choices[0]["images"]
        require(0 < len(images) <= 12, "$.images", "代表画像は1〜12枚です")
        samples = choices[0].get("samples")
        require(isinstance(samples, list) and len(samples) == len(images),
                "$.samples", "代表画像に対応する描画RGBハッシュが必要です")
        row = Image.new("RGB", (320 * len(images), 180))
        for i, name in enumerate(images):
            path = (root / name).resolve()
            require(path.is_relative_to(root), "$.images", "候補ディレクトリ内の画像を指定してください")
            with Image.open(path) as im:
                require(list(im.size) == doc.get("previewResolution"), "$.images",
                        "代表画像の寸法が描画時の解像度と一致しません: " + name)
                rgb = im.convert("RGB")
                require(digest(rgb.tobytes()) == samples[i].get("rgbSha256"),
                        "$.images", "代表画像が描画時のRGBと一致しません: " + name)
                cell = ImageOps.pad(rgb, (320, 180), method=Image.Resampling.LANCZOS)
            row.paste(cell, (320 * i, 0))
        rows[identifier] = row
    pairs = []
    for index, (a, b) in enumerate(itertools.combinations(ids, 2)):
        if index % 2:
            a, b = b, a
        width = max(rows[a].width, rows[b].width)
        sheet = Image.new("RGB", (width + 30, 360), "#182029")
        draw = ImageDraw.Draw(sheet)
        for y, identifier, label in ((0, a, "A"), (180, b, "B")):
            draw.text((9, y + 80), label, fill="white")
            sheet.paste(rows[identifier], (30, y))
        stream = io.BytesIO()
        sheet.save(stream, format="PNG")
        name = f"pair-{index + 1:02d}.png"
        (destination / name).write_bytes(stream.getvalue())
        pairs.append({"image": name, "sha256": digest(stream.getvalue()), "A": a, "B": b})
    return {"version": 1, "manifestSha256": digest(data), "candidates": ids, "pairs": pairs}


def evaluate(pairs, replies):
    require(isinstance(replies, dict) and replies.get("packetSha256") == fingerprint(pairs),
            "$.packetSha256", "比較画像または候補台本が応答と一致しません")
    require(isinstance(replies.get("model"), str) and replies["model"].strip(), "$.model", "VLM名が必要です")
    votes = replies.get("votes")
    require(isinstance(votes, list) and len(votes) == len(pairs["pairs"]), "$.votes", "全ペアの応答が必要です")
    scores = dict.fromkeys(pairs["candidates"], 0)
    by_image = {v["image"]: v for v in votes}
    for pair in pairs["pairs"]:
        vote = by_image.get(pair["image"], {})
        choice = vote.get("choice")
        require(choice in ("A", "B", "tie") and isinstance(vote.get("reason"), str) and vote["reason"].strip(),
                "$.votes", "各ペアにA・B・tieの選択と理由が必要です")
        for label in ("A", "B"):
            scores[pair[label]] += 1 if choice == "tie" else 2 * (choice == label)
    ranking = sorted(scores, key=scores.get, reverse=True)
    return {"version": 1, "source": "vlm", "manifestSha256": pairs["manifestSha256"],
            "packet": pairs, "ballot": replies, "ranking": ranking, "points": scores}


def ask_judge(executable, model, folder, pairs):
    require(isinstance(model, str) and model.strip(), "$.model", "使用するVLM名を指定してください")
    votes = []
    for pair in pairs["pairs"]:
        prompt = {"image": str(folder / pair["image"]), "model": model,
                  "prompt": "上段Aと下段Bの構図、顔、動きの読みやすさを比較し、choice (A/B/tie) と日本語のreasonをJSONで返してください。"}
        try:
            result = subprocess.run([executable], input=json.dumps(prompt, ensure_ascii=False),
                                    text=True, capture_output=True, check=True, timeout=180)
            answer = json.loads(result.stdout)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise ValueError(f"{pair['image']} のVLM応答を取得できません: {exc}") from exc
        require(isinstance(answer, dict), "$.judge", "VLM応答はJSONオブジェクトで指定してください")
        votes.append({"image": pair["image"], "choice": answer.get("choice"), "reason": answer.get("reason")})
    return {"packetSha256": fingerprint(pairs), "model": model, "votes": votes}


def advise(args):
    output = args.out_dir.resolve()
    require(not output.exists(), "$.outDir", "出力先は新しいディレクトリを指定してください")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        folder = Path(temp) / "pairs"
        folder.mkdir()
        pairs = make_pairs(args.manifest, folder)
        save(folder / "pairs.json", pairs)
        template = {"packetSha256": fingerprint(pairs), "model": "",
                    "votes": [{"image": p["image"], "choice": "", "reason": ""} for p in pairs["pairs"]]}
        save(folder / "ballot-template.json", template)
        ranking = []
        judge = getattr(args, "judge", None)
        if args.ballot or judge:
            replies = read_json(args.ballot) if args.ballot else ask_judge(judge, args.model, folder, pairs)
            result = evaluate(pairs, replies)
            save(folder / "advice.json", result)
            ranking = result["ranking"]
        folder.rename(output)
    return {"ok": True, "pairs": len(pairs["pairs"]), "outDir": str(output), "ranking": ranking}


def selection_reference(path, manifest):
    advice = read_json(path)
    require(advice.get("manifestSha256") == digest(manifest.read_bytes()),
            "$.advice", "助言の対象テイクが一致しません")
    with tempfile.TemporaryDirectory() as temp:
        packet = make_pairs(manifest, Path(temp))
    expected = evaluate(packet, advice["ballot"])
    require(expected == advice, "$.advice", "助言の内容と画像または投票記録が一致しません")
    return {"sha256": digest(path.read_bytes()), "model": advice["ballot"]["model"], "ranking": advice["ranking"]}
