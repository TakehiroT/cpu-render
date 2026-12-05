# プレビューと描画診断

## ブラウザでシーンを再生する

```sh
cpu-render preview examples/orbit.json
```

端末に表示したローカルURLをブラウザで開きます。スライダーでコマを選び、ショット名を選ぶと先頭に移動します。再生中は音声ファイルの再生時刻を基準にします。無音シーンと音声終了後は単調時計を使います。音声の開始位置はシーンの `audio.offsetSeconds` に従います。

「本番設定」はシーンの解像度とサンプル数をそのまま使います。「半解像度・1 spp」は縦横を半分の偶数に丸め、「全解像度・4 spp」は各軸2サンプルで描画します。いずれも同じCPUラスタライザで描き、非圧縮のRGBAをブラウザのCanvasへ転送します。保存済み動画は不要です。

シーンJSONまたは適用中のルックを保存すると、新しい世代の描画結果を表示します。構文エラー中は直前の有効なシーンを表示し、修正後に復帰します。シーンの再評価では内容が同じモデルとモーションを再利用します。新しい大きなモデルを初めて読み込む場合は、デコードと準備の時間が加わります。

サーバーは `127.0.0.1` でHTTPとWebSocketを受け付けます。`--no-open` はブラウザの自動起動を抑え、`--port 8765` は待受ポートを選びます。終了は端末で Ctrl+C です。

## 物体・材質・光をピクセルから調べる

```sh
cpu-render frame examples/orbit.json --frame 12 --out output/orbit.png --aov all
cpu-render inspect examples/orbit.json --frame 12 --pixel 480,270
cpu-render contact-sheet examples/orbit.json --columns 3 --out output/shots.png
```

`--aov depth,normal` のようにチャンネルを選べます。カラーPNGの隣にNumPy配列 `.npy` と `.aov.json` を出力します。マニフェストには配列形状、型、ファイルのSHA-256、IDとノード・材質の対応表が入ります。ピクセル座標の原点は左上です。

| チャンネル | 配列と値 |
|---|---|
| depth | float32・カメラ光軸方向の距離（m） |
| normal | float32のXYZ・世界空間の単位法線。対応する材質の法線マップと両面判定を含む |
| albedo | float32のリニアRGB・照明前のベース色。テクスチャと材質係数を含む |
| objectId | uint32・ノード名に基づくID |
| materialId | uint32・ノード名とglTF材質スロットに基づくID。手続き形状のスロットはnull |

全チャンネルは画素内の同じサブサンプルを表します。各軸のインデックスは `floor((samples-1)/2)` です。透明面は本番のαテストと合成順で最後に寄与した面を指し、鏡は鏡面自体を指します。背景は全チャンネル0、ピクセル診断では `hit: null` です。IDの生成は他ノードの挿入順やフレーム番号に依存しません。ハッシュが衝突した場合はエラーを返します。

`inspect` の `rgb` は表示用8ビット色、`linearRGB` は全サブサンプルを本番と同じ方法で解決したポスト処理前の値です。`lights` は各光源を単独で取り除いたときの符号付きRGB差を返します。追加ライト、平行光、環境光、光束を判別でき、影や反射を通じた変化も含みます。全光源を無効にした `unlitBaseline` には自発光や背景が残ります。光の相互作用による残差を `interactionResidual` に出します。寄与の診断には光源数に応じた再描画が必要です。

コンタクトシートには各ショットの中央のコマと区間を載せます。偶数長のショットでは中央の2コマのうち前を選びます。標準出力の各要素には対応するコマ番号とシート内の矩形があります。

## キャッシュミスを説明する

```sh
cpu-render frame examples/orbit.json --frame 12 --cache output/frames.sqlite --out output/orbit.png
cpu-render explain-cache examples/orbit.json --frame 12 --cache output/frames.sqlite
```

同じシーンパスとコマ番号で、直近に取得したフレームキーの構成要素と現在値を比較します。たとえば `/light/ambient` は環境照明係数の変更です。`changed` にはJSON Pointer、`reason` には `hit`、`inputsChanged`、`corrupt`、`evicted`、`noHistory` のいずれかを返します。過去の版のキャッシュに履歴がない場合や初めてのコマには `noHistory` を返せます。診断でキャッシュを書き換えることはありません。

## 白飛び・顔の露出・見切れを検査する

```sh
cpu-render review examples/stage.json --frame 12 --frame 158 --out output/quality.json
python3 review.py quality examples/stage.json --out output/full-quality.json
```

`--frame` を省略すると全コマを調べます。白飛び率は最終RGBの3成分がすべて250以上の画素率です。5%を超えると指摘します。人物はVRMの頭部・目・首のボーンから顔の範囲を推定して投影します。95%未満しか画面に収まらないと `faceClipped` です。顔領域のうち人物が実際に描かれた画素で平均リニア輝度と白飛び率を計測し、16画素以上を観測した場合に平均輝度0.025未満または白飛び率10%超で指摘します。頭部ボーンを持たないモデルでは顔指標を省きます。見切れ検査は顔ランドマークの投影に基づく推定です。

品質診断の終了コードは正常0、品質指摘あり1、入力エラー2です。従来の2ファイルの映像差分レビューも利用できます。診断結果の構造は [diagnostics.schema.json](../diagnostics.schema.json) に定義しています。

## ルックを使い回す

シーンのルートに `"look": "studio"` を指定すると [studio.json](../looks/studio.json) を使います。`"look": "./looks/concert.json"` で独自の設定を指定できます。`background`、`light`、`lights`、`post`、`volume`、`pbr`、`mtoon`、`textureFilter` が対象です。シーンの値を優先し、辞書は再帰的に上書き、配列は丸ごと置換します。プリセット内の環境マップやLUTの相対パスはプリセットの位置を基準にします。

## 実素材で再検証する

```sh
python3 tests/verify_diagnostics.py examples/stage.json output/diagnostics
python3 tests/verify_preview.py examples/stage.json /path/to/node_modules output/preview.png
```

Sophiaのモデル・BVH・音源はローカルで用意します。プレビューの実機検証は `playwright-core` とChromiumを使います。`HS` にChromiumの実行ファイルを指定できます。スクリプトはシーンを一時ディレクトリに複製し、元の素材とJSONを保持します。
