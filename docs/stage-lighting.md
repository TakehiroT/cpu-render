# ダンスステージの照明・濡れ床・MToon

`python3 cli.py frame examples/lights.json --frame 24 --out output/lights.png` で点・スポット・チューブの照明を試せます。`examples/wet-floor.json` に替えると、床に映る被写体と波紋を確認できます。どちらもモデル素材は不要です。

## ライトを配置する

シーン直下の `lights` に一意な文字列の `id` と `type` を持つ光源を並べます。`point` は `position`、`spot` は `position` と `target`、`tube` は両端の `start`・`end` と半径 `radius` で配置します。`color` はリニアRGB、`intensity` は強度、`range` は到達距離です。スポットの内角・外角は軸からの角度を度で指定します。

位置・色・強度はキーで動かせます。ライトは最大64灯で、スポットのうち2灯まで `shadowMap` を設定できます。描画器は各タイルに影響する光源を深度範囲で絞り、`id` 順に光量を足します。配列中のライトを並べ替えても画素は一致します。

## 濡れ床を作る

床の形状をシーンに置き、同じ平面に `reflectors` を配置します。`position` は中心、`normal` は反射面の表向き、`size` は平面上の幅と高さです。必要に応じて幅方向を `tangent` で指定できます。

```json
{
  "reflectors": [{
    "position": [0, 0, 0], "normal": [0, 1, 0], "size": [8, 6],
    "reflectivity": 0.25, "roughness": 0.18, "wetness": 0.8,
    "puddles": {"coverage": 0.25, "scale": 1, "seed": 11},
    "ripple": {"amplitude": 0.003, "scale": 0.25, "speed": 0.04}
  }]
}
```

各フレームでカメラを平面に対して鏡映し、元の各辺の半分の解像度・1サンプルで再描画します。鏡面の裏側で形状と霧の積分区間を切ります。反射先が床から離れるほど、粗さによるぼけが広がります。完全鏡面は `reflectivity: 1`、`roughness: 0`、`wetness: 1` です。

## VRM の材質とアニメーション

シーン直下に `"mtoon": true` を置くと、VRM 1.0 の MToon と VRM 0.x の MToon 材質で、反転ハル輪郭線、リム、MatCap、法線マップ、UVアニメーションを描画します。輪郭線はモデルに設定したワールド幅または画面幅と幅テクスチャを使います。法線マップにはモデルの `TANGENT` を優先し、欠けていればMikkTSpace で生成します。位置や法線をモーフで動かした場合は変形後の形状から生成します。各テクスチャのUVは `texCoord` で選び、`KHR_texture_transform.texCoord` があればそちらを使います。MatCapは視線と法線から座標を求めます。接線の継ぎ目には頂点とウェイトを複製し、姿勢と接線を同じスキン行列で変換します。

床と照明を組み合わせた実素材の例は [sophia-neon.json](../examples/sophia-neon.json) です。表情と視線の指定は[表情トラック](expressions.md)、時刻を飛び越えて髪の揺れを再現する方法は[SpringBone ベイク](spring-bone-bake.md)にあります。

## 参照画像と性能の確認

`make test` は三角形、カメラ、光量、材質を共有した three-vrm の球と比較します。背景の余白を除いた中央128×128を8×8の領域に分け、RGBごとのSSIMの平均が0.98以上であることを確かめます。機能別には輪郭線の両方の幅モード、MatCap、リム、法線、明暗境界、2時刻のUVアニメーションの画素ハッシュを照合します。

リムを付けた球に加え、青チャネルで回転とスクロールをマスクしたテクスチャを1秒進めて比較します。

同梱の参照PNGは three 0.187.0、@pixiv/three-vrm 3.5.5 の `MToonMaterial` を Chromium の WebGL 2 で描いた結果です。作り直す場合は以下を実行します。第1引数で参照レンダー専用の依存関係を置くディレクトリを選べます。`HS` には手元の Chromium 実行ファイルも指定できます。

```sh
npm install --prefix output/three-reference three@0.187.0 @pixiv/three-vrm@3.5.5 playwright-core@1.65.2
output/three-reference/node_modules/.bin/playwright-core install chromium
node tests/mtoon_reference.mjs output/three-reference
```

Sophiaの素材がある環境では `python3 tests/verify_stage_budget.py` で32灯、濡れ床、MToonをそれぞれ無効にした場合との時間差を測れます。`python3 tests/verify_neon_stage.py` はベイクから10秒の動画を作り、単独描画と動画生成時の9コマのRGBを照合します。

接線生成には [MikkTSpace](https://github.com/mmikk/MikkTSpace/tree/3e895b49d05ea07e4c2133156cfa94369e19e409) の C 実装を同梱しています。同梱版は縮退したグリッドとメモリ確保失敗時の頂点参照を修正しています。ライセンス表示は[元のヘッダー](../third_party/mikktspace/mikktspace.h)にあります。
