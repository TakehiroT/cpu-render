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

## タイムラインと比較

波形の下に小節・拍、ショット境界、字幕区間を表示します。タイムラインのクリック・ドラッグ、フレームスライダー、ショット一覧、左右キーで移動できます。スペースキーで再生・一時停止します。表示フレームごとのDOM要素は作りません。波形は最大2048点、タイムラインはCanvas1枚で描きます。

Aは起動時の比較基準、Bは現在の台本です。A/B比較を有効にすると同じ時刻を並べます。「現在のBをAに固定」で新しい比較基準にできます。台本の外部保存後もAを保持するため、修正前後を比較できます。AとBで尺が異なる場合は両方に存在する区間で比較してください。

ガイドは被写体枠を水色、字幕枠を黄色で表示します。プロファイル設定、中央の16:9、中央の9:16、非表示から選べます。ガイドは画面上の補助線で、本番PNGや保存する台本に焼き込みません。

## ライブ編集と保存

対象一覧からカメラ、ライト、表情、ショット時刻、タイムラインイベント、プロファイルの余白を選びます。数値・ベクトル・既存キーの値を変更するとBを再構築します。ノードの追従先やモデル階層、ボーン、メッシュは編集対象に含めません。

ショットの開始時刻にはフレーム番号または `2:1` のような小節・拍を指定できます。保存時には整数フレームへ変換します。タイムラインのキー時刻 `t` は既存のフレーム・秒・拍の指定を保ちます。「JSON Pointerの差分を入力」では同じ5項目へ `add`、`replace`、`remove` を適用できます。外部の振付・歌詞ファイルへの書き込みは行いません。

変更後は保存前の差分を確認し、最大100操作をundo/redoできます。差分は元台本との意味上の変更です。既存の値だけを変更した場合、保存時にそのJSONトークンだけを置き換え、他の空白・改行・キー順・数値表記を保持します。キーの追加・削除や配列長の変更では、最小の親オブジェクト／配列だけを再整形します。元台本が既に持つ設定を既定値で埋めて保存することはありません。

「台本に保存」は入力の検証を済ませてから同じフォルダの一時ファイルへ書き、fsyncと原子的な交換で公開します。起動／前回保存時の元バイト列と参照素材の更新を照合し、外部編集と競合したときは保存を拒否します。未保存の編集がある間、ファイル監視が勝手に編集を破棄することはありません。差分を控えたうえで「外部台本を再読み込み」を使ってください。

撮影パラメータの変更で評価値が変わらないコマは既存キャッシュを再利用します。クリップの時刻変更でSpringBone入力が変わった場合は、本番と同じベイクを専用ワーカーで再計算します。長尺の再ベイク中もHTTPサーバーは接続を維持します。

保存は台本としての妥当性を検査します。実映像の白飛び・フリッカー・接地などは、本番レンダー後に `master-check` で確認してください。
選択していないプロファイルも余白の向き・抜粋範囲などを検証します。編集時は各ショットの両端、保存時は全フレームを本番の幾何評価で調べ、途中のキー補間でカメラ位置と注視点が一致する入力も拒否します。画素レンダーは行いませんが、長尺では保存前の検証に時間がかかることがあります。失敗時は元ファイルと未保存の差分を保持します。

```bash
cpu-render check stage.json --bakes .bakes
cpu-render render stage.json --profile mv_16x9 --bakes .bakes --out edited.mp4
cpu-render master-check edited.mp4 --scene stage.json --profile mv_16x9 \
  --bakes .bakes --out edited.audit.json --html edited.audit.html
```

## API

`GET /api/meta` は世代・品質別解像度・拍・ショット・字幕・編集トークンを返します。`GET /api/document` は元台本からの差分・未保存フラグ・undo/redo数を返します。`GET /api/audio` は抜粋に合わせたWAVの識別子と波形を返します。

編集系のPOSTは同一Originと `X-Studio-Token`、JSON本文内の最新 `generation` が必要です。`/api/edit` は `{patch:[...]}` または `{action:"undo"}`、`{action:"redo"}`、`/api/save` は保存、`/api/reference` はBをAへ固定、`/api/profile` は `{profile:"shorts_9x16"}`、`/api/reload` は外部台本の再読込に使います。古い世代は409、不正な入力は422です。シーケンスは再生・比較できます。編集時は対象の子シーンを直接開いてください。

## AI 連携（赤入れピン・Context Pack・安全試着・品質診断）

ブラウザ画面は `100dvh` 固定の 3 ペイン構成（左: プレビュー＆フレーム HUD、右: `AI連携` / `クイック調整` / `差分・詳細` ドック、下: トランスポート＆タイムライン）で動作します。

- **キーボード操作**: `Space` 再生/一時停止、`←`/`→`（`Shift` で ±10 コマ）コマ送り、`A` 長押しで単画面 A/B フリップ比較、`I`/`O` で区間指定、`L` で区間ループ、`M` で赤入れメモ入力、`Shift+クリック` でプレビュー上の 3D 座標・ノード/材質を採取。
- **赤入れメモ（`GET/POST /api/notes`）**: フレーム／区間・正規化座標 `(u, v)`・3D ヒット（ノード／材質名）を台本横のサイドカー `<台本名>.notes.json` へ保存します。
- **AI コンテキストパック（`GET /api/context`, `POST /api/context/export`）**: 現在フレーム／区間・小節拍・アクティブショット／カメラ JSON Pointer・表情ウェイト・自動品質診断・赤入れメモを構造化 Markdown で返します。トークン付き `POST /api/context/export` で `<台本フォルダ>/.studio/context/latest.md` と下描き PNG も書き出します。
- **AI パッチ安全試着（`POST /api/proposal`, `POST /api/proposal/decide`, `cpu-render studio-propose --base-generation <gen>`）**: 適用直前の状態を自動で A へ固定し、提案パッチを B へ仮適用（Undo 1 単位）します。画面上部の試着バーから `Enter` で採用（紐づくピンを解決済み）、`Esc` で差し戻しできます。
- **自動品質診断・3D ピクセル検査（`GET /api/check`, `GET /api/inspect`）**: `shot_quality.measure()` による現在フレームの顔見切れ・露出警告 HUD と顔投影ボックス表示、`scan=1` による全編スキャン＆タイムライン警告ティック、クリック座標の 3D ノード・材質名取得を提供します。
- **ショット境界ドラッグ**: タイムライン上のショット境界ハンドルを左右ドラッグ（`Shift` で最寄りの拍にスナップ）してカット位置を直接調整できます。
- **A/B スプリットワイプ・直接 Orbit/Dolly・顔ベスト収め・ルック試着**:
  - ヘッダーまたは試着バナーの `ワイプ` で縦めくり棒ドラッグ（フォーカス時は `←`/`→`）による重ね比較ができます。
  - `画面ドラッグ` 有効時はプレビューのドラッグでカメラ回転（Orbit）、ホイールで寄り引き（Dolly）ができます（軌道キー付きカメラは保護されます）。
  - `🎯 顔ベスト収め`（`POST /api/camera/fit-face`）は `shot_quality.face_quad` から顔が収まるカメラ位置を逆算し、安全試着（自動 A 固定・影響区間ハイライト＆自動ループ）します（軌道キー・`targetNode` 付きカメラでは位置を書き換えず、スカラー FOV のみ広角側へ補正します）。
  - `✨ ルック試着`（`GET /api/looks`, `POST /api/look/try`）は `looks/*.json` の組み込みプリセット（`studio`, `cyber_neon`, `live_stage`, `sunset_warm`, `pastel_pop`）を連続 A/B 試着できます。
- **コピペゼロ MCP 連携（`studio.lock.json` / `cpu-render studio-mcp`）**:
  - Studio 起動時に `<台本フォルダ>/.cpu-render/studio.lock.json`（権限 `0600`、`pid`/`url`/`token`/`scene`）を自動出力し、終了時に片付けます。
  - `python3 cli.py studio-mcp`（標準ライブラリのみのステートレス MCP サーバー `studio_mcp.py`）を MCP クライアントに登録すると、`studio_discover` / `studio_get_context` / `studio_list_notes` / `studio_propose_patch` / `studio_decide_proposal` / `studio_check_quality` / `studio_fit_face` / `studio_try_look` をコピペなしで直接呼び出せます。
- **Studio 内 MP4 / Shorts 書き出し（`GET /api/exports`, `POST /api/export`, `DELETE /api/export/{id}`）**:
  - `差分・詳細` タブから固定世代スナップショットを別サブプロセスでレンダリング（`long_export.py --progress` の NDJSON 進捗を WebSocket でリアルタイム表示）し、完了後に `master-check` 自動監査まで実行できます。プレビュー描画ワーカーを一切ブロックしません。
- **字幕・ダンスクリップ・Auto-Director v2 試着（Phase 3）**:
  - タイムライン最下段の紫レーンで、インライン字幕（`captions.items`）の移動・伸縮ドラッグ（`Shift` 拍スナップ）ができます。外部歌詞ファイル（`lyrics.file`）は原本保護のため読み取り専用表示になります。
  - `クイック調整` タブの `💃 ダンスクリップ編集` からインライン `clips` の開始・終了・再生速度（`speed`）・`loop`・`mirror` を直接調整できます（外部 `choreo` ファイルは読み取り専用表示）。
  - `🎬 Auto-Director v2 ドラフト試着`（`POST /api/director/draft`）は、任意のショットを `🔒 ロック` で保護したまま別サブプロセス（`studio_director.py`）で楽曲・テンポからカット割りを生成し、自動 A 固定付きで B に試着します。
