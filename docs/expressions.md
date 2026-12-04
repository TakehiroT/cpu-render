# 表情と視線

VRMのExpression（笑顔・母音・まばたき・視線）を、シーンJSONのトラックから評価して描画に反映します。
評価は `expression.py` の純関数で行い、前のコマの状態を持ちません。
同じシーンJSONの同じフレームは、単独で描いても連続で描いても同じRGBになります。

## シーンでの指定

VRMを置いたノードに `expressions` と `lookAt` を指定します。

```json
"sophia": {
  "model": "sophia.vrm",
  "expressions": {
    "happy": 1,
    "aa": {"keys": [{"frame": 0, "value": 0}, {"frame": 6, "value": 1}], "interpolation": "LINEAR"},
    "blink": {"keys": [{"frame": 28, "value": 0}, {"frame": 30, "value": 1}, {"frame": 34, "value": 0}]}
  },
  "lookAt": {"target": "camera"}
}
```

- `expressions` のキーはExpression名です。使える名前は `cpu-render inspect model.vrm` の `expressions` で確認できます。モデルにない名前は読み込み時にエラーになります。
- 値は0〜1のweightです。定数、または他のキーと同じ `keys` 形式で指定します。補間は `LINEAR`（既定）と `STEP` です。キーの外側は端の値を保ちます。
- `lookAt.target` は `"camera"` かワールド座標 `[x, y, z]` です。座標はキーで動かせます。`"camera"` はそのコマで使うショットのカメラの `eye` を見ます。
- weightがすべて0で `lookAt` もないコマは、表情を指定しないノードと同じ経路で描きます。

## 評価の順序

1コマの評価は次の順です。入力はフレーム番号とシーンだけです。

1. トラックからそのコマのweightを求め、0〜1に収めます。
2. `isBinary` のExpressionは、weightが0.5を超えれば1、それ以外は0にします。
3. override規則で、まばたき・視線・口のExpressionを弱めます（次節）。
4. `morphTargetBinds` をノードごとのモーフweightへ足し込みます。土台はメッシュの既定weight、埋め込みglTFアニメが動いていればその値です。
5. `materialColorBinds` と `textureTransformBinds` を材質ごとに足し込みます。
6. 視線の角度を求め、目のボーンを回すか、`lookLeft` などのweightへ変換します。
7. モーフ→スキニングの順で頂点を作り、ノードの配置を適用します。

BVHクリップで `ground` を使うノードに `lookAt` を付けた場合、接地の高さは視線を当てる前の姿勢で決めます。
注視点はその高さで置いたモデルから測ります。このときだけ頂点を2回作ります。

## override規則

`overrideBlink` / `overrideLookAt` / `overrideMouth` は、次の分類のExpressionを弱めます。

| 分類 | 対象 |
| --- | --- |
| Blink | `blink` `blinkLeft` `blinkRight` |
| LookAt | `lookUp` `lookDown` `lookLeft` `lookRight` |
| Mouth | `aa` `ih` `ou` `ee` `oh` |

- `block` は、そのExpressionのweightが0より大きければ1、`blend` はweightそのものを「打ち消し量」とします。`none` は0です。
- 分類ごとに全Expressionの打ち消し量を合計し、`max(0, 1 − 合計)` を対象のweightに掛けます。
- 同じ分類を指定するoverrideは無効です。たとえば `blink` の `overrideBlink: block` は `blinkLeft` にも影響しません。
- `isBinary` のExpressionは、掛けた結果が1未満になったら0にします。中間値では適用しません。
- ボーン方式の視線では、LookAtの残り率を目の回転角に掛けます。

VRM 0.xにはoverrideがないので、すべて `none` として扱います。

同じ分類からのoverrideを無効にする規則と、減衰したバイナリ表情を0にする規則はVRM 1.0に従います。ボーン方式の視線は、この描画器では残り率を回転角に掛けます。[VRM 1.0 Expression仕様](https://github.com/vrm-c/vrm-specification/blob/master/specification/VRMC_vrm-1.0/expressions.md#procedural-override)

## bindの扱い

| bind | 描画への反映 |
| --- | --- |
| `morphTargetBinds` | `weight × 実効weight` をモーフweightに加算します。複数のExpressionが同じターゲットを指せば合計します。 |
| `materialColorBinds` の `color` | `baseColorFactor`（RGBA）を `初期値 + (目標値 − 初期値) × weight` で動かします。 |
| 同 `emissionColor` | `emissiveFactor` を同じ式で動かし、`KHR_materials_emissive_strength` を掛けます。 |
| 同 `shadeColor` | MToonの `shadeColorFactor` を同じ式で動かします。 |
| 同 `matcapColor` `rimColor` `outlineColor` | シーンの `"mtoon": true` で MatCap、リム、輪郭線の色を変えます。 |
| `textureTransformBinds` | UVを使うテクスチャに適用します。フルMToonでは各テクスチャの初期スケール・オフセットに、各bindの `(目標値 − 初期値) × weight` を足し、元のUVセットと回転を保ちます。MatCapは視線と法線からサンプル位置を求めます。 |

色は合計後に0未満を0へ、アルファは1以下へ収めます。
共有している材質とUVは書き換えず、そのコマ用の複製を作ります。

### VRM 0.xの読み替え

| VRM 0.x | 扱い |
| --- | --- |
| `presetName` | `joy→happy` `sorrow→sad` `fun→relaxed` `a/i/u/e/o→aa/ih/ou/ee/oh` `blink_l/blink_r→blinkLeft/blinkRight` `lookup…→lookUp…`。`unknown` は `name` をそのまま使います（`Surprised` は `surprised`）。 |
| `binds` | メッシュ番号を、そのメッシュを使う全ノードへ展開します。weightは100で割ります。 |
| `materialValues` の `_Color` `_ShadeColor` `_EmissionColor` | `materialName` が一致する全材質へ適用します。`_Color` と `_ShadeColor` はsRGBからリニアへ変換します。 |
| 同 `_MainTex_ST` `_MainTex_ST_S` `_MainTex_ST_T` | `[scaleX, scaleY, offsetX, offsetY]` をUV変換にします。V軸の原点を上へ移すため、オフセットYは `1 − offsetY − scaleY` です。 |
| その他のプロパティ | 反映しません。 |
| 同名のグループ | 先に書かれたものを使います。 |

フルMToon（`"mtoon": true`）では、VRM 0.xの材質を読み込み、`_ShadeColor` が明暗境界の影側に反映されます。発光を含む色の目標は初期材質と同じ2.2乗でリニア化します。従来モードでは発光色の数値をそのまま使います。

## 視線

視線の原点は、headボーンに `offsetFromHeadBone`（VRM 0.xは `firstPersonBoneOffset`）を足した点です。
注視点への向きを、頭の静止姿勢に揃えた座標で測ります。頭が回れば座標も一緒に回ります。
ヨーはモデルから見て左が正、ピッチは上が正です。VRM 1.0は+Z、VRM 0.xは−Zを正面とします。

レンジマップは `min(角度, inputMaxValue) ÷ inputMaxValue × outputScale` です。
VRM 0.xは `xRange` を入力上限、`yRange` を出力上限として使い、カーブは線形として扱います。

| 方式 | 動かし方 |
| --- | --- |
| `bone` | 左右の目のボーンを、目の位置を中心に回します。外向きは `rangeMapHorizontalOuter`、内向きは `rangeMapHorizontalInner`、上下は `rangeMapVerticalUp / Down` の出力（度）を使います。目の子ノードも一緒に回ります。 |
| `expression` | `lookLeft / lookRight` に `rangeMapHorizontalOuter`、`lookUp / lookDown` に上下のレンジマップの出力をweightとして足します。トラックで同じExpressionを指定していれば合計し、1で頭打ちにします。 |

レンジマップを省略したモデルでは、入力上限90度、出力はボーン方式10度・Expression方式1.0を使います。

## 自動まばたき

`cpu-render blink` は生成層のコマンドです。乱数seedからまばたきのキーを作ってJSONに書き出します。
描画側は書き出されたトラックを読むだけで、乱数を使いません。

```sh
# 既存のシーンに足した新しいシーンJSONを作る（元のファイルは書き換えない）
cpu-render blink --scene scene.json --node sophia --seed 7 --out scene-blink.json
# トラック単体を作る
cpu-render blink --seed 7 --frames 240 --fps 24 --out blink.json
```

- 間隔は「最小間隔＋指数分布」で、平均が `--mean-interval`（既定3.6秒）になります。`--min-interval`（1.2秒）と `--max-interval`（9秒）で範囲を決めます。
- 1回のまばたきは、閉じる約0.075秒・閉じたまま約0.035秒・開く約0.14秒です。それぞれ±15%の揺らぎを付け、フレームに丸めます。
- `--double-rate`（既定0.12）の割合で、0.08〜0.18秒後にもう一度まばたきします。
- シーンの終わりをまたぐまばたきは作りません。
- `--expression` で書き込み先のExpression名を変えられます（既定 `blink`）。同じノードの他のトラックは残ります。

同じ引数からは同じJSONができます。seed 7・240コマ・24fpsのまばたき区間は `[28,34] [89,95] [98,104]` で、単体テストがこの系列を固定しています。

## キャッシュ

フレームキャッシュのキーには、トラック全体ではなく、そのコマで評価したweightと注視点を入れます。
キーを1つ直しても、値が変わらないコマは描き直しません。
`"camera"` の視線はカメラ位置で決まるので、カメラを動かしたコマは描き直します。

## 検証

- `tests/test_expression.py`：自作の最小VRM（`tests/expression_fixture.py`、VRM 1.0と0.xの両方）で、主要プリセットの画素、override規則、全種類のbind、視線の角度、単独評価と連続評価のRGB SHA-256の一致、キャッシュ、生成CLIを検査します。期待値はフィクスチャの寸法から計算したもので、描画結果を写したものではありません。
- `tests/verify_expression.py`：手元の実素材（VRM 1.0・ボーン方式の視線）で同じ一致を確かめます。素材がない環境では実行できません。

## 未対応

- VRM 0.xの実モデルでの確認（検査は自作フィクスチャのみ）。
- VRM 0.xの視線カーブ（線形として扱います）。
- `cpu-render render model.vrm --motion …` と `take` の経路（`dance.py` / `dance_take.py`）への接続。表情と視線はシーンJSONとシーケンスで使えます。
- 音声からの口パク生成、表情同士のなめらかな遷移の自動生成。
