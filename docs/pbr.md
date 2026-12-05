# 金属と環境反射を描く

シーンのルートに `"pbr": {}` を指定すると、GLBのMetallic-Roughness材質が金属度・粗さに応じて平行光、ポイント、スポット、チューブライトを反射します。金属度はテクスチャのB、粗さはG、環境遮蔽はR成分をデータ値として読みます。法線マップは接線空間で適用します。unlit材質は照明の影響を受けません。MToonは従来のシェーダーを使い、`"includeMToon": true` を明示したときにPBRへ切り替わります。

HDR環境を使うには、Radiance RGBE形式の正距円筒画像を指定します。例の `studio.hdr` はシーンJSONからの相対パスです。

```json
{"pbr":{"intensity":0.75,"environment":{"file":"studio.hdr","resolution":128,"samples":128}}}
```

```sh
cpu-render bake stage.json
cpu-render frame stage.json --frame 0 --out stage.png
```

`intensity` は環境光の倍率です。ベイクは拡散用の球面調和9係数、粗さ別のGGX鏡面反射マップ、Split-Sum用のBRDF積分表を生成します。実行時は法線と視線から各画素の反射方向を求め、八面体マップの隣接レベルを補間します。鋭いローブには光源の立体角に応じた重要度サンプリングを使い、広いローブには環境の緯度帯の面積を使った求積を使います。単一のハイライトが占めるエネルギーをBRDF表で求め、粗い金属の多重散乱を補償します。

`resolution` は八面体の最高解像度で、16・32・64・128・256を指定できます。既定は64です。`samples` はベイク時の鋭い反射の積分密度を指定し、既定は128です。成果物はHDRの内容・設定・ベイク形式から識別し、読み込み時に配列の長さとチェックサムを検証します。ベイク先の変更には描画・ベイクで同じ `--bakes` を指定してください。

## 参照画像との比較

KhronosのGLBをThree.js r187と自作ラスタライザにそれぞれ直接読み込み、512×512・同一のカメラと照明で比較しました。PSNRは2枚の被写体マスクの和集合に含まれるsRGB画素から計算しています。輪郭のIoUは照明を外して白一色で別に描画して測りました。

| モデル | 平行光のみ | 環境のみ | 平行光＋環境 | 輪郭IoU |
| --- | ---: | ---: | ---: | ---: |
| MetalRoughSpheres | 31.80 dB | 28.36 dB | 28.24 dB | 0.9987 |
| DamagedHelmet | 25.40 dB | 22.40 dB | 22.2 dB | 0.9997 |

高輝度の細い反射の形状やテクスチャの縮小処理には差が残ります。比較スクリプトは4×4画素ごとにリニア光量を平均したPSNRと色の偏りも記録します。`make test` は白色炉のエネルギー、別方式の半球積分に対するBRDF表の誤差、SH9の一次環境の解析解、八面体の折り返し、3種の追加ライト、半透明材質を検査します。

実モデルの確認には、次の3ファイルを同じ作業ディレクトリへ用意します。配布元のライセンスは各モデル・HDRのページに記載されています。[MetalRoughSpheres](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/MetalRoughSpheres)・[DamagedHelmet](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/DamagedHelmet)・[Studio Small 09](https://polyhaven.com/a/studio_small_09)

```sh
npm install --prefix output/three-reference three@0.187.0 playwright-core@1.65.2
output/three-reference/node_modules/.bin/playwright-core install chromium
python3 tests/verify_pbr.py path/to/assets output/three-reference/node_modules output/pbr-comparison
```

入力ファイル名は `MetalRoughSpheres.glb`、`DamagedHelmet.glb`、`studio_small_09_1k.hdr` です。参照側はThree.jsのGLTFLoader・HDRLoaderとWebGLを使います。Chromiumの実行ファイルを指定する場合は環境変数 `HS` に設定します。
