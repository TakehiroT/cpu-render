# 本編と縦動画を同じシーンから出力する

シーンの `profiles` に用途ごとの解像度を加えます。ショットに `subjects` と `intent` を指定すると、実際にポーズを取ったモデルの頂点を使い、フレームごとに3Dカメラの距離と中心を解きます。`full_body` は被写体全体、`bust` は上半身、`face` は上部の顔周辺を対象にします。VRMでは顔を頭と目、バストを頭・両肩・胴体から求めます。複数の被写体を指定した場合は各被写体の対象頂点を合わせて構図を解きます。`reframe: false` で元のカメラを使用できます。

```json
{
  "mv_16x9": {
    "resolution": [1920, 1080],
    "subjectArea": [0.07, 0.05, 0.93, 0.9]
  },
  "shorts_9x16": {
    "resolution": [1080, 1920],
    "excerpt": ["18:1", "32:1"],
    "subjectArea": [0.06, 0.07, 0.87, 0.76],
    "textArea": [0.065, 0.63, 0.845, 0.80],
    "textPosition": [0.455, 0.71],
    "mastering": {"preset": "tiktok", "fadeInFrames": 6, "fadeOutFrames": 12}
  }
}
```

上は `profiles` プロパティの値です。矩形は画面左上を原点に、左・上・右・下を0〜1で指定します。歌詞とテロップは `textArea` の幅に合わせて行を折り返します。抜粋は `timeline.tempo` の小節・拍のほか、秒文字列またはフレーム番号でも指定できます。モーション、字幕、ステージは元の時刻で動き、抜粋用のフェードは抜粋先頭・末尾から数えます。

```sh
cpu-render bake stage.json
cpu-render render stage.json --profile mv_16x9 --out output/mv.mp4
cpu-render render stage.json --profile shorts_9x16 --out output/short.mp4
cpu-render framing stage.json --profile shorts_9x16
cpu-render master-check output/short.mp4 --scene stage.json --profile shorts_9x16 --out output/short-qa.json --html output/short-qa.html
```

両プロファイルは同じ振付・SpringBone・IBLベイクを読みます。`--workers` による区間分割でもプロファイルを各ワーカーへ渡します。

ダンス中の腕や髪に合わせて画角が細かく変わるときは、ショットの `framingBounds` に構図を固定するワールド座標の範囲を指定します。たとえば `"framingBounds": [[-0.7, 0, -0.4], [0.7, 1.9, 0.4]]` とすると、縦横のカメラは同じ直方体をそれぞれの安全領域へ収めます。ショット全体で見せたい箇所の最小・最大座標から範囲を決めると、手が上がるたびにズームする現象を防げます。構図検査は各コマで実際に動いている被写体を測定します。

動く人物の顔寄りやバストアップには、ショットの `framingSpace` に `target` を指定できます。この場合の範囲はカメラの `targetBone` または `targetNode` の位置を原点とするワールド軸の距離です。踊りに合わせて被写体を追い、ショット内の撮影サイズを保ちます。
