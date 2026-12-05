# ローカル撮影スタジオ

`cpu-render studio stage.json` でブラウザを開きます。540p・1 sppの下描きと台本どおりの本番設定を切り替え、スクラブ・音声同期再生ができます。両方とも通常の `frame` と同じ `Scene.frame`、`libraster.so` を使います。

```bash
cpu-render studio stage.json --bakes .bakes --cache .cpu-render/studio.sqlite
cpu-render studio stage.json --profile shorts_9x16 --no-open --port 8080
```

本番設定のPNGは `/frame?quality=scene&generation=1&frame=30&format=png` から取得できます。同じ入力・ベイク・本番設定なら `cpu-render frame` と復号後のRGB画素が完全一致します。PNG圧縮バイト列はエンコーダーにより異なります。

フレームキー・整合性検査・SQLite保存には既存の `FrameCache` を使います。入力の更新時にも、評価したカメラ・照明・表情・依存素材が変わらなかったコマを再利用します。クライアントとサーバーにそれぞれ容量上限付きメモリキャッシュを持ちます。キャッシュ表示は `render`、`disk`、`memory` を区別します。

音声は台本の音量・素材オフセット・プロファイル抜粋を反映した48 kHzの試聴WAVです。配信用のLUFS調整・AAC符号化は本番 `render` で行います。ブラウザは音声の実再生位置を基準に表示フレームを決め、描画が間に合わない場合はコマを飛ばして追従します。

サーバーは127.0.0.1だけで待ち受け、異なるOriginからのアクセスを拒否します。終了時はWebSocket・SQLite・専用ワーカー・試聴用の一時WAVを閉じます。永続フレームキャッシュは次回のために残します。外部の台本・参照素材の更新を監視し、不正な更新時は直前の有効なシーンを保持します。
