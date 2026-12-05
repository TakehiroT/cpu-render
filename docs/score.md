# スコアから自前の振付を作る

`cpu-render score` は外部モーションを必要としない振付の入口です。スコアはゼロ始まりの絶対拍で記述し、コンパイラがVRMヒューマノイドの局所姿勢・手指・視線・表情へ変換します。描画には既存の接地IKと `.choreo` ベイクを使います。購入クリップ・人体推定モデル・生成AIの重みは同梱していません。

## まず8拍を検査する

```sh
cpu-render score validate examples/score/eight-beats.json
cpu-render score moves
cpu-render score compile examples/score/eight-beats.json \
  --scene your-stage.json --node sophia --out-dir output/eight-beats --bake
cpu-render render output/eight-beats/stage.json --out output/eight-beats/dance.mp4
```

入力シーンは8拍以上の尺が必要です。`--out-dir` は新しいフォルダを指定します。元のシーン、モデル、音楽は上書きしません。出力は検証用の `score.json`、レンダー入力の `dance.json` と `stage.json`、内容ハッシュを記録した `compile.json` です。モデルノードの旧クリップ・旧振付を生成結果に置き換え、カメラ、照明、音声、歌詞、口パク、まばたき、出力プロファイルを引き継ぎます。

## スコアの時刻と検証

`score.schema.json` は未知のキーを拒否します。`score.validate` はさらにセクションの重複、拍の逆転・範囲外、語彙・上半身ポーズの未登録参照、非有限値を拒否します。小節番号やフレーム番号を混在させず、`startBeat: 0` を最初の拍とします。区間は開始を含み、終了を含みません。

`music` は `bpm`、`beatsPerBar`、`offsetSeconds`、`changes` を扱います。`beatsFile` は `{"beats": [秒, ...]}` の外部拍列をスコアからの相対パスで参照します。外部拍列と `changes` は併用できません。外部拍列の非一様な間隔と、シーンの `audio.offsetSeconds` を保ったままフレームへ変換します。外部拍列がある場合の `bpm` はメタデータで、シーン側には拍列のみを書き出します。

`durationBeats` が曲尺を超えるスコア、1コマ未満へ丸められるムーブはコンパイルを拒否します。ムーブのない区間はニュートラルの小さなリズムで埋めます。表情は既存VRM表情名を指定し、表情名の適合性は生成シーンの読み込み時に検証します。

各ムーブには語彙名・開始拍・終了拍のほか、`intensity`、`mirror`、`weightShift`、`step`、`turnDegrees` を指定できます。`upperPose` は既存 `poses/`、`hand` は `open` / `fist` / `point` / `peace` / `mic_hold`、`gaze` は `camera` / `left` / `right` / `down` に接続します。`expression: {"name": "blinkLeft", "weight": 0.8}` をウインクのポーズと組み合わせられます。

JSONの空白と辞書キー順に依存しない `score.digest` を提供します。振付にはIRハッシュと自前ソースの値を埋め込み、外部拍列がある場合はその内容もハッシュ化します。ベイクキーには語彙評価器の実装、モデル、拍列、レイヤー、配置を含めます。生成後はLLMへ問い合わせません。

## 36の自前フレーズ

基本リズム12、ダイナミクス8、アイドル表現16を `move_library.py` に同梱しています。各語彙は脚・腰・胸・腕を動かす数式レシピで、4拍を標準として2〜8拍へ伸縮でき、`mirror` で左右のボーンと回転を反転します。人体の左右・上下・前後から正規化基底を作り、レスト時の骨軸を介して各関節へ変換するため、Y軸が腕の長手方向になっているモデルでもTポーズに固まりません。頭・胸に触れるジェスチャーは2ボーン腕IKで手の目標位置を指定します。指差し・ピース・マイク・波打つ手などは対応する手指プリセットも自動で重ねます。明示した `hand` が優先します。

ムーブの両端は共通のニュートラルに戻します。ステージ上の継続的な移動経路を解く機能ではなく、`step` は区間内の踏み出し幅です。ターンは離地を伴う往復の旋回フレーズです。予備動作で両足を離し、回転を終えて正面で着地するため、接地を解放した瞬間に足首の向きが跳びません。

全語彙の左右反転・90/120/160 BPMで既存 `master-check` と同じ接地ドリフト1.5cm・関節角速度1200度/秒を検査します。`score_quality.py` は手首・前腕中点と胴体のカプセルによる粗い自己貫通検査です。衣装・指・全三角形の衝突を保証する検査ではありません。特殊な体格や衣装では実画像の確認も必要です。既存の接地IKは両脚・両足・両つま先のボーンを必要とします。

語彙と数式は本リポジトリで自前制作したMITライセンスのコードです。ActorCore、参考動画のトレース、モーションキャプチャ、推定用モデルの学習データを使っていません。

## 歌詞と拍から候補を作る

```sh
cpu-render score draft --scene stage.json --node sophia --lyrics lyrics.json \
  --count 4 --seed 55 --out-dir output/score-takes --render
```

既定は外部LLMを使わない決定論下書きです。歌詞の区間と語句、ビート、曲尺から `idol` / `rhythm` / `dynamic` / `mixed` のスタイルで候補を組みます。同じ入力とseedならIRは一致します。品質を保証する自動作曲・振付AIではなく、人が映像で選ぶための出発点です。

外部LLMが出力した複数スコアの配列JSONは `--responses responses.json` で取り込めます。音楽グリッド・曲尺は入力の正本と一致する必要があります。無効スキーマや物理ゲート不合格は `manifest.json` の `rejected` に理由を残して選考から外します。LLMをネットワーク経由で呼び出す機能はありません。`--prompt-out` はスキーマ・拍・歌詞を含む入力文をローカル保存する機能なので、非公開歌詞が含まれる場合は外部送信せず、利用条件を確認したメタデータだけに置き換えてください。

`--render` は代表3コマ、4秒の比較動画、HTMLを作ります。構図・露出の採点には既存 `take_tournament.scores` を使い、`direct choose` と同じ採用ログへ接続します。数値評価は助言であり、映像の最終採用は人が行います。

```sh
cpu-render direct choose output/score-takes/manifest.json --candidate score-000 \
  --selected-by YOUR_NAME --preferences output/preferences.json --out output/accepted-stage.json
cpu-render direct reproduce output/score-takes/manifest.json --candidate score-000 \
  --out-dir output/reproduced
```

`--render` を省略した候補はIR・ベイク・物理検査までを生成します。比較動画の再生成には `--render` 付きで作った候補が必要です。スコア候補はカメラ・照明パラメータを変えないため、既存の学習ログのカメラパラメータは中立値です。振付スタイルとIRハッシュは候補マニフェストに残ります。

## Phase 5完パケへ渡す

Phase 4の公式歌詞と拍を参照する場合も、上記 `draft` の `--scene` と `--lyrics` を対象へ変えるだけです。`score compile` が作ったシーンには元の音声・公式歌詞・リップシンク・まばたき・横/縦プロファイルが残ります。スタジオビューアで仕上げた後、通常の `bake` / `render --profile` / `master-check --manifest` を使います。顔ルック・LED連動光は別機能として設定します。

完パケの全項目合格は最終MP4の実デコードと両プロファイルの監査で確認してください。このレーンの物理ゲート通過だけで完パケ合格とは扱いません。
