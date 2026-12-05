# 2〜4拍の動画を自分の振付語彙にする

`cpu-render phrase` は動画の全曲変換を行わず、2〜4拍だけを採取します。MediaPipeのPose/Hand Landmarkerをローカルで実行し、平滑化した人体・指の方向トラックを固定JSONへ保存します。以後の `score compile` / `.choreo` / レンダーは推定モデルを呼びません。

## 準備

```sh
python3 -m pip install -r requirements-phrase.txt
cpu-render phrase models
cpu-render phrase models --download
```

SDKを別の仮想環境へ入れた場合は、そのPythonで `python cli.py phrase ...` を起動してください。重みは明示的な `models --download` 時だけGoogleの配布元から取得します。`capture` はローカルの動画と重みを読み取り、動画・フレーム・人体情報を外部サービスへ送りません。重みを変更するとSHA検証で拒否します。

## 採取・登録・描画

```sh
cpu-render phrase capture your-dance.mp4 --start 0.5 --beats 2 --bpm 120 \
  --input-license LicenseRef-User-Owned --out output/gesture.phrase.json \
  --landmarks-out output/gesture.landmarks.json
cpu-render phrase register output/gesture.phrase.json \
  --score examples/score/eight-beats.json --name video_gesture --replace step_touch \
  --out output/registered-score.json
cpu-render score compile output/registered-score.json --scene your-stage.json \
  --node sophia --out-dir output/registered-stage --bake
cpu-render render output/registered-stage/stage.json --out output/gesture.mp4
```

90度単位のスマートフォン回転タグは表示向きに復号します。復号エラーは診断を残して拒否します。

元動画、スコア、登録済み語彙を上書きしません。新しい出力先を指定します。`--replace` を省略すれば語彙の参照だけを登録します。同名の組込語彙・登録済み語彙を上書きすることはできません。元動画のライセンスは利用者が確認し、`--input-license` で宣言してください。ユーザーが権利を持つ非公開動画は `LicenseRef-User-Owned`、CC BY や MIT 等の明示された素材はそのSPDX名（`CC-BY-3.0`、`CC-BY-4.0`、`MIT` 等）を使います。宣言自体を権利調査の代わりにはしません。生成アセットの利用条件には入力の宣言を引き継ぎます。

`score.json` の `phrases` は語彙名から固定JSONへの相対パスです。コンパイラは内容を検証し、素材のSHAをベイクキーへ含めます。左右反転・強度・拍による伸縮・上半身・手指・視線の既存レイヤーに対応します。採取フレーズへの `step` / `weightShift` / `turnDegrees` の別指定は拒否します。移動・旋回を変更するときは素材を分けて再採取してください。

## 欠測とスケール

全身の観測率80%以上を求め、全身の連続欠測は3フレームまで補間します。手指は左右を別々に評価し、観測率50%以上・連続欠測8フレーム以内であれば通常補間を行います。さらに、背中側や体前クロス等の部分遮蔽がある場合でも、観測率30%以上かつ有効な連続観測が6フレーム以上あれば近傍姿勢で補間して保持します。条件を満たさない未観測側はレスト姿勢を保持し、長い欠測を隠して指を作りません。どちらの手も条件を満たさなければ失敗し、全身のみ欲しい場合に限り `--allow-no-hands` を明示します。判定結果と補間理由は `.capture.json` に残ります。

手は全身画像で検出し、可視性・存在確率を満たす手首だけを対応候補にします（存在確率をSDKが返さない場合は可視性を使います）。必要なら前腕の先へ寄せた領域を拡大して再検出し、クロップ座標を元画像へ戻してから、重複除去と距離に基づく一対一対応を行います。同じ検出を左右両手に流用しません。手のひら・拳の向きは手首→中指付け根と小指付け根→人差し指付け根の2軸（`leftPalmLateral` / `rightPalmLateral`）で手首ロールまで記録します。重なった手は欠測になる場合があります。手の小さな低解像度映像、手袋、装飾、遮蔽、激しいブラーは不向きです。体全体が見えて、手が十分な画素数で写る短い区間を選んでください。

姿勢の基準座標には MediaPipe の重力整列カメラワールド座標系をそのまま用いるため、開始フレームが斜め向きやターン中でも全体の向き・傾きがずれにくくなります。単眼のZとスケールは推定値ですが、接地足の画面移動速度から接地を判定する接地アンカー方式のハイブリッド `rootTranslation`（水平・前後ルート移動）を採取し、両足が浮いている区間のみピンホールスケール変化をブレンドします。再生時は骨の長さをターゲットVRMから得て、各フレームで足裏最下点を `y = 0` へ自動接地したうえで、既存の接地IKをベイク時に適用します。`choreo` 内でルート移動付きフレーズを連続再生する場合も開始位置へ巻き戻らず連続します。サンプル列は固定窓で平滑化し、ムーブの両端を滑らかにつなぎます。全身・手指の推定精度や衣装の非貫通を保証するものではありません。実画と `master-check` の接地・角速度で確認してください。

## 採用したモデルと確認した条件

SDKのライセンスだけで重みの条件を推定せず、下記2配布物を別々に確認しました。Google配布のGCS世代を固定し、配布カードのSHAと実ダウンロードを照合しています。SDKは任意依存のMediaPipe、検証時の版は0.10.35です。

| 配布物 | 固定GCS世代 | SHA256 |
| --- | --- | --- |
| Pose Landmarker Full、9,398,198 bytes | `1682642787774579` | `4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad` |
| Hand Landmarker Full、7,819,105 bytes | `1682480005356399` | `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1` |

[Pose配布カード](https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Full)と[Hand配布カード](https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full)には配布物ごとのApache-2.0表記と上流Google PDFへの参照があります。PDF自体でもApache License, Version 2.0の明記を確認しました。PDFの実SHAはPoseが `e982460cedece5ad9a46aa8f13523328e9ab95d7d5b2b8c99b33f13f6a79ca86`、Handが `43127ff8a92e22717f0d8c30dab3efef4641a29cbf50b15ae3de001be94ab76b` です。固定URLとカード情報は `phrase_models.py` および採取アセットの `source.models` に残します。

Poseの上流カードは、同意を得たAR画像・フィットネスポーズ画像、およびGHUMによる合成奥行き教師を使ったと説明しています。ただし学習元画像ごとのライセンスは公開されておらず、個別監査はできていません。Handも実画像と合成データを使い、各画像の許諾一覧は公開していません。配布済み重みをApache-2.0の推論用途として採用する判断と、元の学習素材を商用の再学習へ使えるかという判断を区別します。GHUMモデル本体や学習データを取り込んだり再配布したりしていません。

[Google Pose公式説明](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker)と[Google Hand公式説明](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker)にも出力・制約が説明されています。PoseのZは腰を基準とする推定値で、厳密な実寸奥行きではありません。上流Handカードは手袋や強い装飾を含む手を適用対象外としています。こうした条件で検出できなかった側は、実測ログに欠測として残します。
