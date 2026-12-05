# 自作振付でSophiaのMVを仕上げる

この実制作例では、音源、公式歌詞、拍列、モデルを用意したシーンを入力にします。元のシーンのカメラ、ステージ、音声、歌詞を引き継ぎ、Sophiaの動きは採用したスコアからコンパイルします。出力先には新しいディレクトリを指定します。この制作例は指定した出演者1人のポーズから構図を計算します。ほかの出演者や別ノードの小道具も収めるショットは、Studioで構図を確認してください。

```sh
python3 tests/verify_phase5_package.py prepare path/to/stage.json path/to/score.json --out-dir output/phase5/mv
cpu-render studio output/phase5/mv/stage.json --profile mv_16x9
```

準備処理は顔ルックとLED連動光を設定し、振付と揺れをベイクします。元の振付で決めた構図は、新しい振付の各ショットの全ポーズから計算し直します。Studioのタイムラインでショットを選び、カメラ、照明、表情、カット時刻、プロファイルの構図を確認します。A/B表示で前後を見比べ、差分を確認して保存します。

保存後、次の `finalize` で構図を確定してから書き出します。スコアは再コンパイルせず、保存済みの `shots[].start` から各カットの終了直前まで全ポーズを検査します。顔・胸の対象点は固定カメラでも人体の部位から選び、カメラに合わせてworldまたはtarget座標に変換します。必要な点を3mmの余白込みで覆う正しい箱は、ユーザーが加えた余白も含めて保持します。変更が不要なら台本のバイト列・SHA-256・更新時刻も変えません。

```sh
python3 tests/verify_phase5_package.py finalize --scene output/phase5/mv/stage.json --node sophia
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

カットを延ばして点が箱から出た場合や、顔・胸に不要な下半身を含む古い全身箱が残っている場合は、対象カットの箱を更新します。前回の確定記録から自動計算した箱だと確認できる場合は、カットの短縮や胸から顔への変更などによって不要になった領域も包絡から除きます。ユーザーが広げた箱は、現在の対象点と構図の意図に合う限り保持します。この処理はこの完パケ手順専用で、通常のStudio保存には検査を追加しません。

`stage.framing.json` に確定後の台本SHA-256、素材ハッシュ、検査した出演者・全カットの範囲と箱を記録します。最後の `verify` はこの記録と台本、動画、マニフェスト、監査を照合します。確定後にStudioで再編集した場合は、もう一度確定し、変更した台本から動画を書き出して監査してください。

監査は配信用MP4のハッシュを検証してから、色タグ、デコード、輝度・輪郭のちらつき、音声、接地と関節角速度、構図と字幕を調べます。最後に各プロファイルを開き直し、逆順で全コマを再描画して、非圧縮RGBのSHA-256を照合します。ハッシュ照合の対象となったコマ数は監査JSONの `checks` 配列にある `code: "determinism"` の `samples` に記録されます。

## Sophiaでの実制作

Apple M5 Proで、1人のSophiaに自作語彙のスコアを適用しました。5セクション・82ムーブを41ショットで撮影し、24枚の自作LED連番から照明色を求めています。Studioでカメラ、環境光、表情、カットの開始時刻、縦版の被写体領域を調整しました。スコアと拍ファイルから再コンパイルし、保存済みの編集差分を適用すると、台本・振付・LED画像24枚の内容が元の制作結果と一致しました。

| 出力 | 解像度・フレーム数 | 尺 | 書き出し実測 | 完成AACのラウドネス |
| --- | --- | ---: | ---: | ---: |
| 横版本編 | 1920×1080・5,651コマ | 188.37秒 | 683.12秒 | −14.24 LUFS |
| 縦版Shorts | 1080×1920・975コマ | 32.50秒 | 120.83秒 | −14.05 LUFS |

いずれも30fpsです。所要時間は描画・キャッシュ・音声・エンコードを含むプロセス全体の実測で、同じマシンでほかのテストも走らせています。モデル、音源、字幕と完成動画は制作環境に保存しています。

上記の保存済み台本に `finalize` を適用した確認では、5,651コマ・41ショットすべてを検査し、箱の更新は0件、元の台本SHA-256も不変でした。確定記録を加えて既存の横版・縦版を再照合し、それぞれ27項目の監査と全コマのRGB一致を確認しています。この台本にはカメラや動きの変更は発生していません。
