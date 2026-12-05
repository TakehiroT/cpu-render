# 演出候補を比較して採用する

`cpu-render direct` は1カットのカメラ軌道・照明・モーション開始位置を探索し、540pの実描画から顔の露出、構図、被写体占有率、白飛びを数値評価します。候補間の違いを確保した4案の比較ページと仮動画を出し、採用する案を人が選びます。

```sh
cpu-render direct propose stage.json --shot 1 --count 24 --seed 7 \
  --bakes .cpu-render/bakes --out-dir output/verse-takes
```

`--shot` は0始まりです。候補数は4〜128、既定24です。`out-dir` は新しいフォルダを指定します。`comparison.html` に選抜4案の540p動画と1080p台本へのリンクが並びます。比較用の仮動画には音声を付けず、選んだカットの全コマを描画します。

探索の前半は指定範囲を広く試し、後半は最良候補の近傍を狭めて試します。各案では元カメラの軌道に対して左右角・距離・上下位置を変え、選んだカット内の平行光の強さと方向も変えます。BVH／glTFのクリップおよび `choreo.json` のソース区間には、利用できる範囲内で開始フレームのオフセットを試します。長さに余裕がなくオフセットできなかった案は `motionOffsetApplied: false` と記録します。同じモーション区間が複数カットにまたがっている場合、そのモーションへの変更は同じ区間全体に適用されます。

数値評価はカット先頭・中間・末尾で行います。数値評価順の `qualityRank` と比較ページの `selectionRank` を別に保存します。最良候補から評価順に選び、既選候補との正規化パラメータ距離0.25以上を確保します。距離条件で4案が揃わない場合は残る候補の評価順で補い、その距離も記録します。顔と被写体を AOV の可視領域から測り、各測定値と RGB SHA-256 を `manifest.json` に記録します。顔の領域を持たない被写体では構図・占有率・白飛びを主に使います。比較ページで動きを確認し、採用候補を指定してください。

## 人の選択を記録する

```sh
cpu-render direct choose output/verse-takes/manifest.json \
  --candidate take-012 --selected-by takehiro \
  --preferences output/preferences.json --out output/accepted.json
cpu-render bake output/accepted.json
cpu-render render output/accepted.json --out output/accepted.mp4
```

`choose` は、比較ページの4案から指定した候補を1080pの通常シーンJSONへ保存します。フォント・モデル・振付などの相対パスを保存先に合わせて移すため、通常の `bake` と `render` へそのまま渡せます。元のカット以外のカメラは台本に保持します。候補生成だけでは選択ログを作成しません。

`selected-by` には選択した人の識別名を指定します。ログは選択者、候補、比較した4案、台本のハッシュを保持します。同じ選択を再実行してもログは重複しません。並列保存のため `preferences.json` と同じ場所にロックファイルを置きます。

次の曲では同じログを渡します。

```sh
cpu-render direct propose next-song.json --shot 0 --count 24 \
  --preferences output/preferences.json --out-dir output/next-song-takes
```

選んだ案と比較4案のパラメータ平均との差から、次の探索の初期値を更新します。数値評価と、人の選んだ演出の傾向の両方を使って候補を生成します。

## 過去のテイクを再生成する

```sh
cpu-render direct reproduce output/verse-takes/manifest.json \
  --candidate take-012 --bakes .cpu-render/bakes \
  --out-dir output/verse-reproduced
```

候補のJSON、素材、エンジン指紋を照合してから再描画し、サンプル静止画と比較動画の全コマの RGB SHA-256 が保存値と一致することを検査します。成功時は `reproduction.json` と再生成動画を保存します。候補フォルダと参照素材を保持し、同じエンジン実装・実行環境で再生成してください。実装や入力が更新されていると終了コード `2` でハッシュ不一致を報告します。成功前の一時出力は保存先に公開しません。

`manifest.json` には元台本の場所とハッシュ、モデルや振付などの入力ハッシュ、各候補の本番JSON、仮描画JSON、探索パラメータ、評価値、比較4案、全コマのRGBハッシュが含まれます。仮動画はエンコーダーを使うため、再生成の合格判定はデコード前のRGBで行います。

## 検証

```sh
python3 -m unittest discover -s tests -p test_take_tournament.py
```

テストでは候補生成から比較HTML、人による選択のテストログ、1080p単独描画、次曲の初期値への反映、全コマの完全再生成をCLIで確認します。テストの選択者は一時フォルダ内の `test-human` です。台本やエンジンの変更を注入すると再生成が拒否されることも確認します。

## VLMで候補をペア比較する

`direct advise` は `direct propose` の上位候補から総当たりの比較画像を作ります。各画像では上段がA、下段がBで、左から同じ時刻の代表コマを並べます。

```sh
cpu-render direct advise output/takes/manifest.json --out-dir output/pairs
```

VLMには比較画像と撮影意図を渡し、構図、顔の見え方、ポーズの読みやすさから各組についてA・B・同等（`tie`）とその理由を求めます。`ballot-template.json` にモデル名と回答を記入して別名で保存します。画像の送信先やモデルは利用者が選べます。

```sh
cpu-render direct advise output/takes/manifest.json --ballot output/votes.json --out-dir output/advised
cpu-render direct choose output/takes/manifest.json --candidate take-002 --selected-by director \
  --advice output/advised/advice.json --preferences output/preferences.json --out output/selected.json
```

勝ち2点・引き分け1点で順位を出し、同点は元の上位候補順です。比較画像または台本が変わると投票の取り込みは失敗します。人が選択した際、助言のハッシュ・使用モデル・候補順位を選考ログに残します。好みの学習には人の選択を使用し、完パケの合否は従来の決定論監査が判定します。

推論を自動化する場合は、`--ballot` の位置に `--judge /path/to/vlm-adapter --model 使用モデル名` を渡します。各組についてアダプターが1回起動し、標準入力JSONの `image`（比較PNGの絶対パス）、`prompt`、`model` を読みます。標準出力に `{"choice":"A","reason":"上段の方が顔を確認しやすい"}` の形式で返すと、そのまま順位と判断理由を保存します。
