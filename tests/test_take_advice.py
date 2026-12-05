"""実画像の比較、助言の照合、投票と人の採用ログの境界を検査する。"""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from take_advice import advise, selection_reference
from scene_io import SceneError


class TakeAdviceTests(unittest.TestCase):
    def test_pairs_votes_and_source_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ids = ["west", "north", "east", "south"]
            candidates = []
            for i, ident in enumerate(ids):
                name = ident + ".png"
                image = Image.new("RGB", (32, 16), (i * 40, 60, 100))
                image.save(root / name)
                samples = [{"rgbSha256": hashlib.sha256(image.tobytes()).hexdigest()}]
                candidates.append({"id": ident, "images": [name], "samples": samples})
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"topFour": ids, "candidates": candidates, "previewResolution": [32, 16]}))
            args = SimpleNamespace(manifest=manifest, ballot=None, out_dir=root / "sheets")
            result = advise(args)
            self.assertEqual(result["pairs"], 6)
            doc = json.loads((args.out_dir / "ballot-template.json").read_bytes())
            doc["model"] = "fixture"
            for vote in doc["votes"]:
                vote.update(choice="tie", reason="比較テスト")
            args.ballot = root / "votes.json"
            args.ballot.write_text(json.dumps(doc))
            args.out_dir = root / "advised"
            self.assertEqual(advise(args)["ranking"], ids)
            path = args.out_dir / "advice.json"
            self.assertEqual(selection_reference(path, manifest)["ranking"], ids)
            adapter = root / "judge"
            adapter.write_text(
                "#!/usr/bin/env python3\nimport sys,json,pathlib\n"
                "p=json.load(sys.stdin); assert pathlib.Path(p['image']).is_file()\n"
                "print(json.dumps(dict(choice='A',reason='fixture')))\n"
            )
            adapter.chmod(0o700)
            live = SimpleNamespace(manifest=manifest, ballot=None, judge=str(adapter),
                                   model="fixture", out_dir=root / "adapter-result")
            self.assertEqual(len(advise(live)["ranking"]), 4)
            with Image.open(root / "south.png") as original:
                reshaped = Image.frombytes("RGB", (16, 32), original.tobytes())
            reshaped.save(root / "south.png")
            with self.assertRaisesRegex(SceneError, "寸法"):
                selection_reference(path, manifest)
            Image.new("RGB", (32, 16), "yellow").save(root / "south.png")
            with self.assertRaises(SceneError):
                selection_reference(path, manifest)
            args.out_dir = root / "changed"
            with self.assertRaises(SceneError):
                advise(args)
            self.assertFalse(args.out_dir.exists())
            args.ballot = None
            with self.assertRaisesRegex(SceneError, "描画時のRGB"):
                advise(args)
