# テロップと歌詞

`captions` で静的テロップ、`lyrics` で時刻付き歌詞を指定できます。フォントファイルをシーン素材として明示し、フォントのSHA-256を有効フレームのキャッシュキーへ含めます。日本語横組みと英数字に対応し、Pillow FreeTypeのBASICレイアウトで字形の被覆率をキャッシュします。

描画はHDRポストのトーンマップ・グレード後に行います。線形RGBに文字、縁取り、影を合成し、映像の黒フェードとディザ量子化へ渡します。

```json
{
  "captions": {
    "font": "fonts/NotoSansJP-Regular.ttf",
    "style": {
      "size": 0.05,
      "position": [0.5, 0.9],
      "anchor": "bottom",
      "color": [1, 1, 1],
      "stroke": 0.0015,
      "strokeColor": [0.015, 0.02, 0.04],
      "shadow": [0.001, 0.002],
      "shadowColor": [0, 0, 0, 0.65],
      "background": [0.005, 0.01, 0.03, 0.7]
    },
    "items": [
      {"text": "光の中で踊る Sophia", "start": 0, "end": 72}
    ]
  }
}
```

`position` は画面幅・高さに対する比率です。`size`、`stroke`、`padding` は画面高さに対する比率です。`shadow` は画面幅・高さに対する移動量です。色はsRGBで、`shadowColor` と `background` の第4要素は不透明度です。`opacity` でテロップ全体の不透明度を設定できます。`anchor` は `center`、`top`、`bottom`、`left`、`right`、`top_left`、`top_right`、`bottom_left`、`bottom_right` を受け付けます。`fontIndex` でTTC内のフォント番号を選べます。

時刻は整数のフレーム番号、`"1.25s"` の秒、`"3:2"` の小節・拍を指定できます。小節・拍はシーンの `timeline.tempo` を参照し、指定がなければ120 BPM・4拍子です。開始を含み、終了を含まない区間として扱います。

歌詞の正本は `lyrics.schema.json` に従います。

```json
{
  "version": 1,
  "style": {"effect": "karaoke_wipe"},
  "cues": [
    {
      "text": "光の中で",
      "start": "1:1",
      "end": "2:1",
      "words": [
        {"text": "光の", "start": "1:1", "end": "1:3"},
        {"text": "中で", "start": "1:3", "end": "2:1"}
      ]
    }
  ]
}
```

シーンに次を追加して描画します。

```json
{
  "lyrics": {
    "file": "lyrics.json",
    "font": "fonts/NotoSansJP-Regular.ttf",
    "style": {"position": [0.5, 0.88], "anchor": "bottom"}
  }
}
```

各歌詞行に `style` を指定すると共通スタイルを上書きできます。`words` の内側、または歌詞行の直下に `chars` を指定すると、文字ごとの開始・終了時刻を保存できます。語や文字の時刻は親区間内の昇順とし、重複は入力エラーになります。

6種類の演出は毎フレームの時刻から直接評価します。

| `effect` | 動き | 調整項目 |
|---|---|---|
| `fade` | 出入りのフェード | `attack`、`release` を秒で指定 |
| `slide` | 余白からの移動とフェード | `distance` を画面比で指定 |
| `scale_pop` | 拡大しながらの出現 | `attack`、`release` |
| `stagger` | 左から文字ごとに出現 | `staggerSeconds` |
| `karaoke_wipe` | 歌唱位置まで色を変更 | `highlight`、語・文字の時刻 |
| `beat_pulse` | 拍に同期した拡大 | `pulse` |

`karaoke_wipe` は文字時刻、語時刻、行内の一様進行の順に使用します。歌唱時刻の進行を行幅に対応させたワイプです。`safe` は `[左, 上, 右, 下]` の画面比で監査領域を指定し、既定値は `[0.05, 0.05, 0.95, 0.95]` です。`TextLayers.bounds(frame)` は縁取り・影・余白を含む矩形を返し、品質監査で使えます。

字幕の取り込みとCC字幕の出力は統合CLIから行えます。

```sh
cpu-render lyrics import song.srt --out lyrics.json
cpu-render lyrics import song.lrc --out lyrics.json --last-duration 4
cpu-render lyrics import alignment.json --format suno --out lyrics.json
cpu-render lyrics check lyrics.json --fps 24 --bpm 120
cpu-render lyrics export lyrics.json --out captions.srt --fps 24 --bpm 120
cpu-render lyrics export lyrics.json --out captions.lrc
cpu-render lyrics export lyrics.json --scene stage.json --profile mv_16x9 --out mv.srt
cpu-render lyrics export lyrics.json --scene stage.json --profile shorts_9x16 --out shorts.srt
```

Suno形式の入力は `alignedWords` 配列の `word`、`startS`、`endS` を読みます。互換形式として `words` 配列の `text`、`start`、`end` も受け付けます。改行で歌詞行を分け、単語時刻を保持します。SRTはミリ秒時刻と本文、LRCは時刻付き行を変換し、LRCに終端がなければ `--last-duration` で最後の尺を補います。SRT書き出しは語・文字時刻から行時刻を使い、YouTube CCへ渡せます。`--scene` を指定すると、シーンの実際の拍グリッド、外部 `beats.json`、テンポ変更、`audio.offsetSeconds` を使って時刻を評価します。`--profile` を併用すると抜粋区間の両端で歌詞をクリップし、抜粋の開始を0秒へ移します。これにより、同じ正本から本編とShortsそれぞれのCCを作れます。`--profile` は `--scene` とともに指定します。出力先に入力JSONやシーン素材を指定すると終了コード2で拒否します。

歌詞の1行を変更すると、その行が有効な区間の入力キーだけ変化します。同じ画像を再利用できるフレームは `plan` が重複排除するので、静的行では最初のフレームを描き、同じ区間の残りを `reuse_after_planned_render` にまとめる場合があります。

検証は次のコマンドで実行できます。

```sh
python3 -m unittest discover -s tests -p test_lyrics.py
python3 tests/verify_lyrics.py
```

実機検証は6演出の動画と静止画、540p・1080p・4Kの画像、実測JSONを `output/phase4/lyrics/` へ保存します。線形RGBで縮小した540p比較のPSNRは35 dB以上、540pの静的テロップ追加コストは、フォントと字形を予熱した後の40回中央値で1.5 ms以下を要求します。
