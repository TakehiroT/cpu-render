# HDR とポスト処理

シーン直下の `post` 配列で処理順を指定する。未指定時はタイルから直接 RGB8 に解決する。`post: []` はリニア RGB float32 に解決してから sRGB に変換する。発光が 1 を超えるネオンは、ブルームをトーンマップより前に置くと、発光色が周囲にも広がる。

```sh
python3 cli.py check examples/neon.json --require hdr_post,bloom,color_grading,lut_3d
python3 scene.py frame examples/neon.json --frame 24 --out output/neon.png
python3 scene.py render examples/neon.json --out output/neon.mp4
```

| op | 入力と動作 |
|---|---|
| `resolve` | 配列の先頭で `mode` を `average` または `karis` に設定。後者は輝度の高いサブサンプルの寄与を下げる。省略時は算術平均。 |
| `bloom` | `radius` は画面高に対する半径、`strength` は散乱光の混合比、`streak` は画面幅に対する水平ストリークの広がり。どれも 0〜1。閾値なしで縮小・拡大し、一定色の入力は同じ明るさを保つ。 |
| `grade` | 線形 RGB にチャンネル別の `lift`、`gain`、逆 `gamma` 指数をこの順に適用し、`saturation` で彩度を調整する。 |
| `lut` | `file` にシーン相対の 3D `.cube` を指定する。2〜128格子、DOMAIN_MIN/MAX、四面体補間に対応する。入力は LUT の定義域にクランプする。 |
| `lens` | `vignette` は周辺減光量、`aberration` は赤と青の放射方向の色ずれ、`grain` はリニア値に加える粒子ノイズ量。すべて 0〜1。 |
| `tone` | `ev` は露出補正（1で2倍）。`curve` に `clamp` または `neutral`（Khronos PBR Neutral）を指定できる。既定はクランプ。 |
| `dither` | 配列の末尾で8bit量子化前の sRGB 値に ±0.5階調のノイズを加える。ディザとグレインは `seed`（32ビット符号なし整数）、フレーム番号、画素座標から決まる。 |

`python3 tests/verify_post.py` は 540p と 1080p のブルーム結果を縮小比較し、40 dB を下限に判定する。Sophia のステージを使い、同一コマ・描画順を入れ替えた対測定で HDR とブルーム・ストリーク・色補正・LUT・ビネット・色収差・グレインの追加時間を個別に検査する。

macOS ではプロセス起動時に `CPU_RENDER_SERIAL=1` を設定すると、ネイティブのタイル、スキニング、ポスト処理、PNG 圧縮を1スレッドで実行する。同じバイナリの通常の GCD 実行と画素を照合するために使う。
