# 複数のモーションで踊らせる

シーンのモデルノードに `"choreo": "dance.json"` を指定します。振付内の素材パスは振付JSONからの相対パスです。テンポはシーンの `timeline.tempo` から読み取り、省略時は4/4拍子・120 BPMになります。

```json
{
  "version": 1,
  "sources": {
    "step": {"file": "step.bvh", "preset": "actorcore"},
    "turn": {"file": "turn.bvh", "preset": "auto"},
    "wave": {"file": "gestures.glb", "animation": "Wave"}
  },
  "base": [
    {"source": "step", "start": "1:1", "end": "3:2"},
    {"source": "turn", "start": "3:1", "end": "5:1", "crossfadeBeats": 1}
  ],
  "upper": [{"source": "wave", "start": "2:1", "end": "2:4"}],
  "footLock": {"floor": 0, "height": 0.055, "maxSpeed": 0.35},
  "resetAt": ["3:1"]
}
```

各区間は開始を含み終了を含みません。元クリップの先頭から末尾までを区間の拍数に合わせて再生します。BVHの `firstFrame`、`lastFrame` は1始まりで両端を含みます。上の例では3小節目の最初の1拍に2素材が重なります。この間は腰の水平位置を合わせ、親から見た各関節の回転を最短弧で補間します。上半身の上書きの重みは腰・脚が0、背骨が0.3、胸が0.7、上胸・腕・頭が1です。

ActorCoreの `CC_Base_*`、VRM標準名、Mixamo系（全身および左右30本の指ボーン `LeftHandThumb1..Pinky3` 等）の骨名を扱えます。明示する場合は素材に `mapping` を書き、VRM標準ボーン名から元のボーン名への対応を指定します。基準姿勢には素材のバインド姿勢を使用します。特定のコマで較正する場合は `referenceFrame` を指定します。BVHの位置チャンネルがバインドオフセットへの加算値なら `positionMode: "offset"` を選びます。外部glTFモーションはアニメーションを内包するGLBを指定してください。負スケールを含む姿勢の回転抽出では、評価行列のX列を反転して鏡映を取り除いてから直交化します。反転軸を固定し、等しい特異値を持つ姿勢でもフレーム間で180度反転しない規約にしています。`choreo` 経由でベイクした姿勢には、胴体・腕間の自己貫通回避とコライダー境界の平滑化が自動適用されます。

`footLock` は配置後のワールド座標でかかと・つま先の接地を検出し、接地中の足首の位置・向きを2ボーンIKで固定します。床の高さと高さ閾値の単位はm、速度閾値はm/sです。足を上げたり到達範囲を離れたりすると固定が外れます。急なワープを含むカットでは `resetAt` にカット先頭を指定します。SpringBoneを有効にしている場合は同じ位置でリセットし、新しい姿勢でプリロールします。既存のクリップを使うシーンでも `springBone.resetFrames` へ追加リセットのフレーム番号を指定できます。フレーム0では開始時の初期化が自動で行われます。追加リセットは `1` から `frames - 1` までの番号を、重複なしの昇順で指定します。

```sh
cpu-render bake scene.json
cpu-render check scene.json
cpu-render render scene.json --out output/dance.mp4
```

ベイクはモデル・素材・台本・テンポ・実装から決まるアドレスに保存されます。レンダー時は指定コマの姿勢を読み取ります。フレームキャッシュはそのコマの姿勢の内容に依存するため、上半身トラックを編集して再ベイクした後も、姿勢・物理・カメラが同じコマを再利用できます。

## 歌唱ポーズ・呼吸・手指の演出

`sources` の `inPlace: true` はクリップ全体の水平移動を差し引きます。その場のステップや腰の細かな揺れは残ります。ステージ中央で複数のステップをつなぐときに使います。

`layers` には開始・終了・強度と種類を指定します。次の指定はベースクリップと上半身マスクを評価した後で処理されます。バウンス・呼吸・歌唱ポーズを重ねてから足を固定し、その後で手指と視線を適用します。

```json
[
  {"type": "bounce", "start": "1:1", "end": "9:1", "wave": "pulse", "periodBeats": 1, "metres": 0.02, "intensity": [{"at":"1:1","value":0.2},{"at":"8:1","value":0.6}]},
  {"type": "breath", "start": "1:1", "end": "9:1", "periodSeconds": 3.5, "intensity": 0.4},
  {"type": "gaze", "mode": "scan", "start": "3:1", "end": "5:1", "periodSeconds": 4, "fadeFrames": 5},
  {"type": "fingers", "side": "right", "pose": "mic_hold", "start": "1:1", "end": "9:1", "fadeFrames": 4},
  {"type": "poses", "start": "5:1", "end": "7:1", "intensity": 0.8, "keys": [
    {"at": "5:1", "pose": "hand_on_heart", "ease": "easeInOut"},
    {"at": "6:1", "pose": "reach_out"},
    {"at": "7:1", "pose": "listen"}
  ]}
]
```

視線は `camera`（台本のカメラ位置へ首を向ける）、`scan`、`side` から選べます。指のプリセットは `open`、`fist`、`point`、`peace`、`mic_hold` です。両目の細かな視線と表情はシーンのVRM LookAt・Expressionで引き続き指定できます。

`poses/` に基本歌唱ポーズ10種を同梱しています。追加ポーズは `poseFiles` に名前とJSONファイルを登録します。ファイルはVRM上半身ボーン名からレストローカル座標での追加回転 `[x,y,z,w]` への辞書です。キー間は符号を合わせた最短弧で補間します。

上半身クリップの `fadeFrames` は、ジェスチャーの入りと抜けでベースの踊りへ滑らかに接続するフレーム数です。素材の `firstFrame` と `lastFrame` を狭めると、同じ拍数に詰め込む動作を短くできます。

BVH振付は整数キーの局所回転をクォータニオンで補間します。同じ姿勢を別のオイラー角で表したキーの中間でも、手首や腕が一周する現象を防ぎます。ポーズの片方だけにあるボーンは、指定のないキーに近づくほどベースの動きへ戻ります。
