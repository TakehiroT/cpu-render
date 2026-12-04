"""完成画をショット内で比較し、意図した暗転と要確認の変化を記録する。"""

import numpy as np


class MotionReview:
    def __init__(self, shots, blackouts):
        self.cuts = {shot["start"] for shot in shots}
        self.blackouts = blackouts
        self.previous = None
        self.findings = []

    def black_allowed(self, frame):
        return any(a <= frame < b for a, b in self.blackouts)

    def frame_error(self, frame, rgb):
        if int(rgb.max()) <= 2 and not self.black_allowed(frame):
            return f"未宣言の黒フレーム {frame}"
        return None

    def inspect(self, frame, rgb):
        if self.frame_error(frame, rgb):
            self.findings.append(
                {"frame": frame, "kind": "unexpected_black", "severity": "error"}
            )
        # 画面を小領域に分けて比較する。振り向きや手の動きでも上がるので候補として示す。
        h, w = rgb.shape[:2]
        sample = rgb[:: max(1, h // 96), :: max(1, w // 96)].astype(np.float32)
        luma = sample @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        tiles = np.array(
            [
                tile.mean()
                for row in np.array_split(luma, min(6, h), axis=0)
                for tile in np.array_split(row, min(6, w), axis=1)
            ]
        )
        if (
            self.previous is not None
            and frame not in self.cuts
            and not self.black_allowed(frame)
            and not self.black_allowed(frame - 1)
        ):
            delta = np.abs(tiles - self.previous)
            if np.count_nonzero(delta > 40) >= 3:
                self.findings.append(
                    {
                        "frame": frame,
                        "kind": "brightness_change",
                        "severity": "review",
                        "max_luma_change": round(float(delta.max()), 1),
                    }
                )
        self.previous = tiles


def review_page(video_url, fps, frames, findings):
    """該当箇所を実際の出力動画の上で繰り返し再生する。"""
    spans = []
    padding = max(1, round(fps / 2))
    for item in findings:
        n = item["frame"]
        start, end = max(0, n - padding), min(frames, n + padding + 1)
        if spans and start <= spans[-1][1]:
            spans[-1][1] = end
            spans[-1][2].append(item)
        else:
            spans.append([start, end, [item]])
    buttons = []
    for start, end, items in spans:
        detail = "、".join(
            f"{i['frame']}コマ（{'黒' if i['severity'] == 'error' else '輝度変化'}）"
            for i in items
        )
        buttons.append(
            f'<button data-start="{start / fps}" data-end="{end / fps}">{detail}</button>'
        )
    message = (
        "確認する区間を選んでください。"
        if spans
        else "黒フレームや急な輝度変化の候補はありません。"
    )
    return f"""<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>ダンス映像の検査</title><style>body{{font:16px system-ui;margin:20px}}video{{max-width:100%;max-height:70vh;background:#171717}}button{{padding:.5rem;margin:.25rem}}</style>
<h1>ダンス映像の検査</h1><video controls playsinline src="{video_url}"></video>
<p>{message}</p><button data-start="0" data-end="0">全編を再生</button>{"".join(buttons)}
<script>
const video = document.querySelector('video');
let start = 0, end = 0;
function loop() {{
  if (end && video.currentTime >= end) {{ video.currentTime = start; }}
  if (!video.paused) requestAnimationFrame(loop);
}}
video.addEventListener('play', loop);
video.addEventListener('ended', () => {{ if (end) {{ video.currentTime = start; video.play(); }} }});
for (const button of document.querySelectorAll('button')) {{
  button.onclick = () => {{
    start = Number(button.dataset.start); end = Number(button.dataset.end);
    video.currentTime = start; video.play();
  }};
}}
</script></html>"""
