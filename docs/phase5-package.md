# 自作振付でSophiaのMVを仕上げる

この実制作例では、音源、公式歌詞、拍列、モデルを用意したシーンを入力にします。元のシーンのカメラ、ステージ、音声、歌詞を引き継ぎ、Sophiaの動きは採用したスコアからコンパイルします。出力先には新しいディレクトリを指定します。この制作例は指定した出演者1人のポーズから構図を計算します。ほかの出演者や別ノードの小道具も収めるショットは、Studioで構図を確認してください。

```sh
python3 tests/verify_phase5_package.py prepare path/to/stage.json path/to/score.json --out-dir output/phase5/mv
cpu-render studio output/phase5/mv/stage.json --profile mv_16x9
```

準備処理は顔ルックとLED連動光を設定し、振付と揺れをベイクします。元の振付で決めた構図は、新しい振付の各ショットの全ポーズから計算し直します。Studioのタイムラインでショットを選び、カメラ、照明、表情、カット時刻、プロファイルの構図を確認します。A/B表示で前後を見比べ、差分を確認して保存します。

```sh
cpu-render check output/phase5/mv/stage.json
for profile in mv_16x9 shorts_9x16; do
  cpu-render render output/phase5/mv/stage.json --profile "$profile" \
    --out "output/phase5/mv/$profile.mp4" --manifest "output/phase5/mv/$profile.manifest.json" \
    --cache "output/phase5/mv/$profile.sqlite" --external-blobs --workers 2 --chunk-frames 90
  cpu-render master-check "output/phase5/mv/$profile.mp4" --scene output/phase5/mv/stage.json \
    --profile "$profile" --manifest "output/phase5/mv/$profile.manifest.json" \
    --out "output/phase5/mv/$profile.audit.json"
done
python3 tests/verify_phase5_package.py verify --out-dir output/phase5/mv
```

監査は配信用MP4のハッシュを検証してから、色タグ、デコード、輝度・輪郭のちらつき、音声、接地と関節角速度、構図と字幕を調べます。最後に各プロファイルを開き直し、逆順で全コマを再描画して、非圧縮RGBのSHA-256を照合します。ハッシュ照合の対象となったコマ数は監査JSONの `checks` 配列にある `code: "determinism"` の `samples` に記録されます。

## Sophiaでの実制作

Apple M5 Proで、1人のSophiaに自作語彙のスコアを適用しました。5セクション・82ムーブを41ショットで撮影し、24枚の自作LED連番から照明色を求めています。Studioでカメラ、環境光、表情、カットの開始時刻、縦版の被写体領域を調整しました。スコアと拍ファイルから再コンパイルし、保存済みの編集差分を適用すると、台本・振付・LED画像24枚の内容が元の制作結果と一致しました。

| 出力 | 解像度・フレーム数 | 尺 | 書き出し実測 | 完成AACのラウドネス |
| --- | --- | ---: | ---: | ---: |
| 横版本編 | 1920×1080・5,651コマ | 188.37秒 | 683.12秒 | −14.24 LUFS |
| 縦版Shorts | 1080×1920・975コマ | 32.50秒 | 120.83秒 | −14.05 LUFS |

いずれも30fpsです。所要時間は描画・キャッシュ・音声・エンコードを含むプロセス全体の実測で、同じマシンでほかのテストも走らせています。モデル、音源、字幕と完成動画は制作環境に保存しています。
