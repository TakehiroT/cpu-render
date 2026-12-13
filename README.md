# cpu-render

JSONで舞台、登場人物、動作、照明、カメラ、音声を指定すると、同じタイムラインから任意フレームのPNGとH.264のMP4を作れます。3Dの投影・クリッピング・三角形の被覆・深度・シェーディングは自作のCPUラスタライザで処理します。

![同梱のorbitシーンの24コマ目。水色の球と赤い直方体が床に影を落としている](docs/orbit.png)

## 最初の動画を作る

Apple Silicon搭載Macで動作を確認しています。C++17、make、zlib（Xcode Command Line ToolsのSDKに付属）、Python 3.11以降、FFmpegとffprobeを使います。FFmpegにはH.264の `libx264` エンコーダが必要です。Homebrewでは `brew install ffmpeg` で導入できます。

```sh
git clone https://github.com/TakehiroT/cpu-render.git
cd cpu-render
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make test
python scene.py render examples/orbit.json --out output/orbit.mp4
```

`output/orbit.mp4` を開くと、2つのカメラで撮った2秒間のアニメーション（960×540、24 fps）が見られます。この例は同梱の図形だけで描画できます。

購入モーションを使わず、振付スコアから横版MV・縦版Shortsを作る手順は[スタジオで仕上げる完パケ制作例](docs/phase5-package.md)にまとめています。

## cpu-render v4 で描く

シーンに `v4` を追加すると、MToonの材質別シェーディング、間接光、時間方向のアンチエイリアス、被写体ごとの露出補正を組み合わせられます。[設定とSophiaでの比較手順](docs/v4.md)に、各機能の適用範囲と負荷をまとめました。シーン形式は `"version": 1` のままです。

```sh
python3 cli.py bake examples/v4.json
python3 cli.py frame examples/v4.json --frame 24 --out output/v4-sample.png
```

[同梱サンプル](examples/v4.json)では、照明の間を移動する金属球と床への映り込みを外部素材なしで確認できます。

## Sophiaのステージを再現する

以下は開発時に使った外部素材でステージを再現する例です。SophiaのVRM・BVH、ロボットのGLB、BGMは各自で用意してください。素材パスはJSONの場所が基準です。

```sh
python3 scene.py inspect ../ai-render/examples/robot.glb
python3 scene.py check examples/stage.json
python3 scene.py frame examples/stage.json --frame 112 --out output/stage-frame-112.png
python3 scene.py render examples/stage.json --out output/stage.mp4 --manifest output/stage.manifest.json
python3 scene.py render examples/trailer.json --out output/trailer.mp4
```

`inspect` はGLBのクリップ名、ノード名、VRMのボーン名、使用できるExpression名と視線の方式を返します。BVHを指定すると関節名・fps・フレーム数を返します。`check` は入力と参照を検査し、全コマを本番解像度・同じサンプル数で評価します。ショットの `subjects` に指定したノードかその子孫が見えなくなると、該当するショットとフレームを報告します。半透明がある場合は、最終画素への寄与率が1/255以上の箇所で可視性を判定します。空舞台や意図的な画面外移動は `subjects` を省略して指定できます。CLIは成功時に標準出力へJSONを返し、入力エラー時には標準エラーへ `ok / path / error` を返して終了コード2で終了します。

複数人の配置・互いの注視先・観客ペンライトは[フォーメーションと観客](docs/formation.md)で指定できます。

顔アップの陰影・瞳ハイライト・髪影を整える設定は[顔ルックパック](docs/face-look.md)を参照してください。`faceLook` と `v4` の両方を省略すると従来の顔の描画を保ちます。

## ショットを修正して再描画する

カメラ・照明・アニメーションを直したら、`plan` で再描画区間を調べられます。Blenderにも連番を使う再開手順があります。ここでは自作シーンの各フレームが使う入力を評価し、別の編集版で使える画素まで自動で探します。[Blenderの連番ワークフロー](https://docs.blender.org/manual/en/5.3/render/output/animation.html)

```sh
python3 scene.py render examples/stage.json --cache output/frames.sqlite --out output/take01.mp4
# シーンを編集してから同じキャッシュを指定する
python3 scene.py plan examples/stage.json --cache output/frames.sqlite
python3 scene.py render examples/stage.json --cache output/frames.sqlite --out output/take02.mp4
```

`render_ranges` と `reuse_ranges` は0始まりの半開区間です。`plan` は読み取り専用で、同じ実行の先行コマから流用できる分も `reuse_after_planned_render` に示します。中断したときは同じコマンドを実行すると、保存済みのコマを照合して残りを描きます。`frame` と `check` も同じキャッシュを使えます。

キャッシュには圧縮したRGBと検査用ハッシュを1コマずつSQLiteに保存します。キーは描画と共通のフレーム評価、素材の内容、エンジンのコード・ネイティブライブラリ、実行環境から生成します。音声だけの変更は映像を再利用し、音声とMP4は毎回書き出します。不可視ノードの変更などで保守的に再描画することがあります。キャッシュ容量は保存する異なるフレーム数に応じて増えます。

## Blenderの完成画も同じ手順でレビューする

`review.py` は、PNG同士、PNG連番のディレクトリ同士、動画同士を比較します。Blenderから出力した素材をそのまま渡せます。FFmpegとffprobeを使い、ローカルで開けるHTMLと、AI・CI用のJSONを生成します。各変更区間について、変更前・変更後・画素差、代表コマとその変更領域を確認できます。

```sh
python3 review.py ../ai-render/verification/portrait-before/image.png \
  ../ai-render/verification/portrait-after/image.png --review-only \
  --out output/blender-portrait-review.json --html output/blender-portrait-review.html

python3 tests/verify_revision.py
python3 review.py output/stage.mp4 output/stage-portrait-revision.mp4 \
  --shots output/stage.manifest.json --allow 0:24 --threshold 5 --min-pixels 300 \
  --out output/stage-revision-review.json --html output/stage-revision-review.html
```

- **番号**　PNG連番はファイル名末尾の番号を使います。たとえば `shot_1001.png` から始まる素材で1003番だけの変更を許可する指定は `--allow 1003:1004` です。単一PNGと動画は0始まりです。`end` は含みません。`bbox` も右端・下端を含まない画素座標です。
- **判定**　既定はデコードしたRGBAの完全一致です。RGBAを各16ビットで比較し、アルファだけの変化も拾います。`--threshold` は0〜255換算のチャンネル差、`--min-pixels` はそれを超えた最小画素数です。非可逆圧縮やサンプリングノイズがある場合は用途に合わせて指定します。入力の解像度・形式・色管理、連番の欠落、動画の表示時刻を照合します。浮動小数点EXRやHDR動画はSDRの表示用素材に変換してから比較してください。
- **終了コード**　映像と音声が条件内なら0、比較不能なら2、許容区間外の画素変更または音声変更があれば3です。`--allow` は複数指定でき、省略時は映像の変更を許可しません。`--allow-audio` は音声変更を許可します。`--review-only` は差分を記録して、比較できれば0を返します。映像は先頭の映像トラック、音声は全トラックのデコード済みPCMと時刻を比較します。
- **ショット**　`--shots` に元動画のマニフェストか、`frames` と `shots: [{start, camera}]` を持つ編集表を指定できます。ショット境界で報告を分け、`blender_start` があれば該当するBlenderタイムラインの番号も表示します。HTMLは許容範囲外を優先して最大8区間の対照画像を載せ、JSONには全区間を残します。

## プレビューと描画診断

`cpu-render preview examples/orbit.json` でブラウザから本番描画を再生・スクラブできます。シーンを保存すると表示を更新します。物体ID・材質・照明を画素から調べるには `cpu-render inspect examples/orbit.json --frame 12 --pixel 480,270` を使います。[AOV、キャッシュ診断、品質検査、ルックの使い方](docs/preview-and-diagnostics.md)

`cpu-render studio stage.json` は同じ描画コアで波形・ビート付きタイムライン、A/B比較、音声同期再生、カメラ・照明・表情・時刻・余白のライブ編集とundo/redoを提供します。差分を確認して台本へ原子的に保存できます。[撮影スタジオの操作とAPI](docs/studio.md)

## シーンの書き方

機械可読な入力仕様は [scene.schema.json](scene.schema.json)、完成例は [stage.json](examples/stage.json) です。

| 要素 | 指定と評価 |
| --- | --- |
| 時間 | `frames` は総コマ数。`fps` と整数フレームから時刻を決定します。区間は0始まりの半開区間です。BVH内の `firstFrame / lastFrame / referenceFrame` のみ1始まり・両端を含みます。 |
| ノード | `nodes` のキーがIDです。`parent` でグループ化し、`model` で埋め込みGLB/VRM、`shape` でbox・plane・cylinder・sphereを配置します。基本形状は一辺または直径・高さが1メートル、中心が原点です。 |
| 変換 | 右手系・Y上、メートル。`translation`、XYZWの `rotation`、各成分が正の `scale` を親の座標系で適用します。`visible: [start,end]` は子孫にも作用します。 |
| キー | 値を定数、または `{"keys":[{"frame":0,"value":…},{"frame":24,"value":…}],"interpolation":"LINEAR"}` で指定します。キー外は端の値を保ちます。回転は最短弧の球面補間、`STEP` は次のキーまで保持します。 |
| クリップ | 同一ノードの `clips` は重ならない順に記述します。境界で次の動作に切り替わり、空白区間は既定姿勢です。埋め込みglTFはTRS・モーフ値、STEP・LINEAR・CUBICSPLINEに対応します。モデル内でモーフ→スキニングを評価し、その外側にシーンの親子変換を適用します。 |
| BVH | `bvh` でモーションファイルを指定します。既定はSophiaのダンス素材用です。`mapping` はVRMヒューマノイド名からBVH関節名への対応表、`positionMode` は位置チャンネルの解釈（絶対ローカル位置 `absolute` ／OFFSETからの変位 `offset`）です。Y上のBVHを使います。基準姿勢で向きと脚長比を補正し、端数時刻は各軸の最短角で補間します。`ground` を有効にすると変形後の最下点と元の足の上がり方で高さを合わせます。 |
| 再生 | `speed` で速度を変更し、`loop` で素材区間を繰り返します。ループを省略すると素材の終端姿勢を保持します。glTFは `offsetSeconds` で素材内の開始秒を選べます。 |
| 表情・視線 | VRMを置いたノードの `expressions` に、Expression名ごとの0〜1のweightを定数またはキー（STEP・LINEAR）で指定します。`lookAt.target` は `"camera"`（そのコマのカメラ位置）かワールド座標です。VRM 1.0のExpressionとVRM 0.xのBlendShapeGroupに対応します。詳細は [表情と視線](docs/expressions.md)。 |
| カメラ | `eye` と `target` はワールド座標です。`targetNode` またはそのVRMの `targetBone` を指定すると `target` は追従点からワールド軸で測るオフセットになります。`fov` は垂直画角（度）。`shots` の `start` で即時にカメラを切り替えます。 |
| 光・材質 | 色はリニアRGB。`background`、平行光の方向（被写体から光源へ）・色・拡散強度・環境光をキーで変更できます。`shadowMap` で影の解像度を指定します。形状の `color / emission / alpha` とモデルのテクスチャを扱います。 |
| 音声 | `audio.file` に音源、`offsetSeconds` に素材内開始秒、`volume` に音量倍率を指定します。短い音源は無音で補い、長い音源は映像の長さで切ります。 |

シーンをまたぐ編集は [trailer.json](examples/trailer.json) のように `sequence` にシーンと `in / out` を並べます。同じfps・解像度のシーンを連結でき、同じシーンから別区間を再利用できます。音声も指定区間を取り出して48kHzステレオで連結します。シーケンスにも同じ `check / frame / render` が使えます。[シーケンス仕様](sequence.schema.json)

## 表情・視線・まばたきを付ける

```sh
python3 cli.py inspect model.vrm
python3 cli.py blink --scene scene.json --node sophia --seed 7 --out scene-blink.json
python3 cli.py frame scene-blink.json --frame 30 --out output/blink-30.png
```

`inspect` でモデルが持つExpression名を確認し、シーンのノードに `"expressions": {"happy": 1, "aa": {"keys": [...]}}` と `"lookAt": {"target": "camera"}` を記述します。`blink` は乱数seedから自然な間隔のまばたきキーを作り、元のシーンを書き換えずに、指定ノードへトラックを足した新しいシーンJSONを出力します。描画時はトラックを読むだけなので、同じシーンJSONからは常に同じ絵になります。`--frames` と `--fps` を指定するとトラック単体のJSONを出力します。override規則、bindの扱い、視線の角度の決め方、未対応の範囲は [表情と視線](docs/expressions.md) にまとめています。

## 検証と対応範囲

`--manifest` にはシーン・素材・MP4のSHA-256と、符号化前の各コマのRGBハッシュを記録します。

`check` と `render` が返す `frames_sha256` はフレーム順に連結したRGBハッシュ列のSHA-256です。同じ環境での再描画を照合でき、H.264の非可逆圧縮による画素差と切り分けられます。実素材の検証は次のコマンドで再実行できます。検証用のステージ動画・マニフェスト・112フレーム目のPNGを `output/` に書き出します。

```sh
make test
python3 tests/verify_stage.py
python3 tests/verify_expression.py
```

`verify_expression.py` は同じステージに表情・視線・自動まばたきを足し、単独評価・連続評価・並列検査・キャッシュ経由のRGBが一致することを確かめて `output/expression/` に結果を書き出します。

シーン描画ではOPAQUE・MASK・BLENDを扱います。半透明はシーン全体の三角形を重心の奥行き順に合成するため、交差する透明面では順序が近似です。平行光と最大2灯のスポットライトがOPAQUE・MASKの形状から影を作ります。クリップ間はカット接続です。シェーダーは拡散照明、unlit、MToonに対応します。シーンで `"mtoon": true` を指定すると、輪郭線・法線マップ・リム・MatCapも描画します。髪や衣装に設定されたVRMのばねは事前にベイクできます。glTFアニメの補間は[公式仕様](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#animations)に従います。

## ビルドと描画

このディレクトリで実行します。C++17コンパイラ、make、Python 3、NumPy、Pillowを使います。macOSのApple Siliconで確認しました。

```sh
make
python3 render.py ../Sophia-R94-ProRig/exports/Sophia-R94-ProRigCloth.vrm \
  --out output/sophia.png --buffers output/buffers.npz
python3 render.py ../Sophia-R94-ProRig/exports/Sophia-R94-ProRigCloth.vrm \
  --face --width 900 --height 900 --out output/sophia-face.png
make test
```

全身は変形後の全頂点が収まる距離に透視カメラを置きます。顔寄りはVRMのheadボーンを基準にしています。`--yaw` は+Z側を0度としたカメラの水平角、`--samples 2` は縦横2倍の解像度で描く4サンプルのスーパーサンプリングです。

## 三角形が画素になるまで

1. `gltf.py` が既定シーンのノード階層とアクセサを読みます。モーフを適用してから、関節のワールド行列と逆バインド行列でスキニングし、法線には逆転置行列を使います。
2. `render.py` が透視射影した頂点をC++へ渡します。`raster.cpp` は三角形を同次座標のまま視錐台の6平面で切り、残った多角形を三角形に分けます。
3. 画面座標を1/256画素単位に丸め、64ビット整数の辺関数とtop-left規則で各サンプルの所有者を決めます。Zバッファには画面上で線形補間したNDC深度を使い、UV・法線・頂点色には透視補正をかけます。
4. ベース色・陰色・発光テクスチャをリニア色空間でバイリニアサンプリングし、ライティングと縮小の後にsRGBへ変換します。Sophiaの瞳の星形は元の発光テクスチャです。

静止画用の `render.py` では埋め込み画像を使う三角形リスト、既定姿勢、OPAQUEとMASKが対象です。`render.py` 単体の材質表現はMToonの明暗色・境界・発光です。詳細なMToon材質を使う場合はシーンJSONを `cpu-render frame` に渡してください。[MToonの材質仕様](https://github.com/vrm-c/vrm-specification/blob/master/specification/VRMC_materials_mtoon-1.0/README.md)

## 検証結果

`Sophia-R94-ProRigCloth.vrm` の36メッシュノード・54プリミティブ・173,060三角形を読み込みました。全身画像（1000×1100、4サンプル）には33,349種類の三角形IDが残りました。保存したNPZの `triangle_id` はクリップ前の入力三角形の通し番号、`ndc_depth` はそのサンプルの深度です。背景はそれぞれ−1と正の無限大です。配列の形状はどちらも2200×2000です。

テストは共有辺をちょうど1回だけ覆うこと、視点の後ろ・遠平面をまたぐ面と交差面の描画順、透視補正したUV、裏面カリングとアルファ破棄、アクセサ、モーフとスキニングの適用順を検査します。被覆・深度・UVの照合には、C++の描画コードとは独立なPythonのレイ・平面交差も使います。

## Sophiaのダンスを動画にする

FFmpegを用意し、このディレクトリで次を実行します。フレーム番号は1始まりです。

```sh
make
python3 dance.py ../Sophia-R94-ProRig/exports/Sophia-R94-ProRigCloth.vrm \
  ../Sophia-R94-ProRig/mocap/bn_dance_long_001.bvh \
  --start-frame 2040 --frames 90 --out output/sophia-dance.mp4
```

このBVHの位置チャンネルは親から見た関節位置です。記録順に回転を合成し、先頭フレームの腰の左右軸をSophiaに合わせます。腕と脚の基準方向をそろえてから各フレームの回転差を21本のVRMボーンに適用し、腰の移動量を脚長比で換算します。靴底の高さは変形後の頂点で測り、区間中の足の持ち上がりを反映します。各フレームの全身が収まる固定カメラを一度決め、同じCPUラスタライザで全コマを描いてFFmpegに渡します。

BVHのボーン名・位置チャンネルの解釈・靴メッシュ名はこの素材に合わせています。指・表情の個別の動き、補助ボーンのVRM制約、髪・衣装の二次物理は評価しません。

### ダンスに合わせてカメラを切り替える

`--auto-camera` で、Fableが腕と足の速さ、左右の足の高低差、顔の向きからカット割りを作ります。認証済みのClaude Code CLIでモデル `fable` が使える環境が必要です。Fableに渡すのは短い区間ごとの動作・可視性の計測値です。標準出力のJSONには各カットの開始秒、画角、選択理由が残ります。

```sh
mkdir -p output
python3 dance.py ../Sophia-R94-ProRig/exports/Sophia-R94-ProRigCloth.vrm \
  ../Sophia-R94-ProRig/mocap/bn_dance_long_001.bvh \
  --auto-camera --start-frame 2040 --frames 300 --out output/sophia-dance-auto.mp4 > output/sophia-dance-auto.json
```

足や腕の速度変化からカットの候補点を選びます。顔アップでは正面と左右35度の候補について、区間の先頭・中央・末尾を低解像度で描き、左右の虹彩がともに見える方向を調べます。全身カットでは全頂点が収まる距離を保ち、大きく移動する場面だけ水平方向に追従します。バストアップと顔アップでは両目の中点を滑らかに追い、カットの境界で即座にカメラを切り替えます。

## Sophiaの自動撮影を保存して部分修正する

`dance_take.py prepare` はカット割り、各コマで追従を解決したカメラ行列、接地補正、VRMとBVHのハッシュをテイクJSONに保存します。既存のカット割りを使う例です。新しくFableに選ばせるときは `--edit ...` の代わりに `--auto-camera` を指定します。保存済みテイクの修正・描画はオフラインで実行できます。

```sh
D=output/dance-studio
python3 dance_take.py prepare ../Sophia-R94-ProRig/exports/Sophia-R94-ProRigCloth.vrm \
  ../Sophia-R94-ProRig/mocap/bn_dance_long_001.bvh --edit output/sophia-dance-auto.json \
  --out "$D/original.take.json"
python3 dance_take.py render "$D/original.take.json" --cache "$D/frames.sqlite" --out "$D/sophia.mp4"
python3 dance_take.py revise "$D/original.take.json" --shot 0 --scale 0.88 --out "$D/face-wide.take.json"
python3 dance_take.py plan "$D/face-wide.take.json" --cache "$D/frames.sqlite"
python3 dance_take.py render "$D/face-wide.take.json" --cache "$D/frames.sqlite" --out "$D/face-wide.mp4"
python3 dance_take.py render "$D/original.take.json" --range 25:36 --cache "$D/frames.sqlite" \
  --out "$D/cut-loop.mp4" --loop-html "$D/cut-loop.html"
python3 dance_take.py audit "$D/face-wide.take.json" "$D/face-wide.mp4" --html "$D/review.html"
```

- カット番号・出力コマ番号は0始まりです。`25:36` は25〜35コマを含みます。`--scale` は現在の投影の拡大率で、0.88は人物を約12%小さく写します。編集理由や他カットの変更は、そのコマの画素キーに入りません。
- プレビューと全編は同じ描画器・解像度・サンプリングを使い、マニフェストに符号化前のRGBハッシュを記録します。H.264の圧縮結果は区間長やキーフレーム位置で変わります。
- キャッシュは1コマごとに確定します。中断したときは同じテイク・キャッシュを指定して再実行します。MP4は完了時に交換します。描画は1ワーカーで、`--memory-mib` を指定すると、素材サイズ・画像ヘッダから得た展開後のテクスチャ容量・サンプル数を含む概算が予算を超えた場合に開始前に知らせます。完了時の `peak_rss_mib` は描画プロセスの実測ピークです。FFmpegの使用量は別です。
- 各コマのRGBと、書き出した動画を検査できます。未宣言の黒コマはエラーです。意図した暗転はテイク直下の `"blackouts": [[開始, 終了]]` に記入します。ショット内の急な輝度変化は、動きや演出でも起こるため目視確認の候補になります。動画の検査は異常時に終了コード3を返します。`--html` を指定すると、候補前後を完成動画上でループ再生できます。
- 汎用シーンの `shots` には任意の `"shadowBounds": [[xmin,ymin,zmin],[xmax,ymax,zmax]]` を指定できます。ワールド座標で影の投影に必要な範囲を囲みます。平行光の影マップが有効なショットではこの範囲から投影を決め、中心をテクセルの格子に合わせます。動く被写体・投影先・影を落とす物体の全区間が収まる範囲を指定してください。省略時は従来の各コマの範囲を使います。
- `python3 tests/verify_dance.py` は保存済み実テイクと移行前のRGBハッシュを使い、中断再開、プレビュー、顔アップの差し替え、意図した暗転と黒コマ異常を検証します。`python3 tests/verify_shadow.py` は固定カメラの舞台にSophiaと静止物を置き、影の揺れと輪郭を比較します。

## Sophiaのステージに霧と差し込み光を入れる

`examples/stage-volume.json` は、既存のステージ・ダンス・3カット・BGMに、暖色2本と青色1本の光束を加えた10秒のシーンです。

```sh
make
python3 scene.py render examples/stage-volume.json \
  --out output/stage-volume/sophia-light-shafts.mp4 \
  --manifest output/stage-volume/manifest.json
python3 tests/verify_volume.py
```

シーン直下の `volume.bounds` で霧のワールド座標の下限・上限（m）、`density` で1 mあたりの消散係数、`color` で霧に回り込む環境光のリニアRGBを指定します。各 `shafts` の `start`・`end` は光束の中心線の両端、`radius` は半径（m）、`radiance` は散乱光の色と強さです。`surfaceStrength` を指定すると、同じ形の光が舞台や人物の拡散面にも当たります。霧だけのシーンでは `shafts` を省略できます。

描画器は各サンプルの視線と媒質の交差を求め、面までの距離で光を減衰させます。光束の内部だけを決定的に積分し、半透明面もそれぞれの深度で合成します。ショットをまたぐ蓄積や乱数は使いません。対応範囲は均質な霧と有限の光束の単一散乱近似です。光束ごとの遮蔽は次節の設定で有効になります。多重散乱は計算対象外です。

検証では全240コマの実カメラで霧の成分を取り出し、独立した数値積分と照合します。切替直前・直後の完成画も逆順に個別描画し、連続描画のRGBと比較します。`output/stage-volume/verification.json` に測定値、`cut-check.jpg` に完成MP4から抜き出した切替前後のコマが残ります。

## Sophiaが光束に落とす影

`examples/stage-volume-shadow.json` は、前節の3本の光、カメラ、ダンス、BGMをそのまま使い、各光束に `"shadowMap": 128` を加えた10秒のステージです。

```sh
make
python3 scene.py render examples/stage-volume-shadow.json \
  --out output/stage-volume-shadow/sophia-shadow.mp4 \
  --manifest output/stage-volume-shadow/manifest.json
python3 tests/verify_volume_shadows.py
```

各光束の始点から終点までを固定した直交投影で見て、毎コマのスキニング後の形状から深度マップを作ります。霧の中の各位置には、そこへ届く光のうち形状に遮られた割合を記録します。深度マップの4×4サンプルを集約し、散乱を積分するときは隣接する格子点の値を三線形補間します。光の計算はコマごとに完結するので、カット直後も直前のカメラや姿勢を参照しません。物体表面に当たる光束の直接光には、同じ光源での高解像度の深度を使います。

`shadowMap` は光束ごとに0・64・128・256・512を選べます。省略時と0は影なしです。OPAQUEとアルファ判定を通ったMASKの面が影を落とします。BLENDの面による部分的な光の吸収や色付き透過は対象外です。

検証用の `comparison.mp4` は、左から本番と同じ霧の遮蔽、Sophiaだけが霧の光を遮らない対照、両者の画素差を6倍にした映像です。3面は同時刻で、左と中央では人物・床への直接光や他の物体が落とす影も一致します。検査結果は同じフォルダの `verification.json` に保存します。


## 貢献とライセンス

バグ報告や改善案はGitHubのIssuesで受け付けています。変更の検証方法とPRの送り方は [CONTRIBUTING.md](CONTRIBUTING.md)、脆弱性の非公開報告は [SECURITY.md](SECURITY.md) を参照してください。

自作のエンジン、同梱サンプル、テストは [MITライセンス](LICENSE) で配布しています。接線生成に同梱した MikkTSpace には[原著者のライセンス](third_party/mikktspace/mikktspace.h)が適用されます。字幕テストに同梱したフォントには [SIL Open Font License 1.1](tests/fixtures/OFL.txt) が適用されます。別途取り込むモデル、モーション、音源には各素材の利用条件が適用されます。

線形 HDR とネオンの光のにじみを試すには、[ポスト処理の設定とサンプル](docs/post.md)を参照してください。


## ダンスステージに照明・反射・表情を加える

外部素材なしで追加ライトは [lights.json](examples/lights.json)、濡れ床は [wet-floor.json](examples/wet-floor.json) で試せます。SophiaのVRM、BVH、BGMの場所を `nodes.sophia.model`、`clips[].bvh`、`audio.file` に設定してください。無音で描く場合は `audio` を削除できます。次のコマンドで、輪郭線・床の反射・表情・髪の揺れを含む10秒のステージを描画できます。

```sh
python3 cli.py bake examples/sophia-neon.json
python3 cli.py render examples/sophia-neon.json --out output/neon.mp4
```

[拍とタイムライン](docs/timeline.md)・[ステージの材質と照明](docs/stage-lighting.md)・[SpringBone ベイク](docs/spring-bone-bake.md)・[表情と視線](docs/expressions.md)

カメラの軌道・ボーン追従・拍同期シェイクと構図検査の使い方は[カメラ演出](docs/camera-motion.md)を参照してください。

レンズと合焦距離の設定、目への追従、フォーカス送りは[被写界深度](docs/depth-of-field.md)を参照してください。

歌詞と音声からの口パク生成と監査は[リップシンク](docs/lipsync.md)を参照してください。

長尺MVの区間並列、再開、メモリ予算、ミップマップと実測値は[長尺書き出し](docs/long-export.md)を参照してください。

GLBの金属・粗さとHDRの環境反射は[物理ベース材質と環境ベイク](docs/pbr.md)を参照してください。

## 1本の振付台本から本編とShortsを仕上げる

購入モーションを使わず、36の自前語彙から全曲の振付を組む場合は `cpu-render score draft` / `score compile` を使います。歌詞と拍から複数案を生成し、接地・角速度を検査して既存のテイク比較へ接続できます。[振付スコアとコンパイラ](docs/score.md)。自分の短い動画から語彙を採取する場合は [動画フレーズ採取](docs/video-phrase.md) を参照してください。

複数のモーションを拍でつなぎ、足の接地と上半身のポーズをベイクできます。同じシーンに横・縦の出力プロファイルを定義すると、各ショットの全身・バスト・顔の指定に合わせて3Dカメラが構図を取り直します。[振付の書き方](docs/choreography.md)・[出力プロファイル](docs/output-profiles.md)

```sh
cpu-render bake stage.json
cpu-render render stage.json --profile mv_16x9 --out output/mv.mp4
cpu-render render stage.json --profile shorts_9x16 --out output/shorts.mp4
cpu-render master-check output/shorts.mp4 --scene stage.json --profile shorts_9x16 \
  --out output/shorts-qa.json --html output/shorts-qa.html
```

歌詞の表示、映像の色変換、音量やピークの調整、書き出した動画の再測定までをCLIで行えます。[歌詞とテロップ](docs/lyrics.md)・[配信向けマスタリング](docs/mastering.md)・[完成動画の検査項目](docs/master-check.md)

ライブ演出にはLEDスクリーン・粒子・接地影・モーションブラーを指定できます。カットごとの撮り方を選びたいときは、候補を描画して上位4案を動画で比較し、採用した設定を次回の撮影に引き継げます。[ステージ演出](docs/stage-effects.md)・[モーションブラー](docs/motion-blur.md)・[演出候補の比較](docs/take-tournament.md)
