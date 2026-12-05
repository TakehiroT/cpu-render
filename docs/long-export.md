# 長尺動画を書き出す

```sh
cpu-render render examples/stage.json --out stage.mp4 --manifest stage.json.out \
  --workers 2 --chunk-frames 90 --memory-mib 8192 --progress \
  --chunk-dir build/chunks --cache build/stage.sqlite --external-blobs
```

ワーカーはフレーム区間ごとに独立したプロセスで描画し、FFmpegにRGBをストリーミングします。各区間をキーフレームから始まる閉じたGOPにしてH.264で符号化し、最後に映像を再圧縮せずに結合します。音声は結合時にシーン・シーケンスの指定を適用します。シーン、素材、エンジン、FFmpeg、区間長が同じコマンドを再実行すると、映像とメタデータのハッシュが一致した区間を再利用します。最終の動画とマニフェストは正常終了した時点で置き換えます。

`--progress` を指定すると標準エラーに進捗をNDJSONで書き出します。`completed` は完了コマ数、`percent` は進捗率、`etaSeconds` は推定残り秒です。`peakRssBytes` は親・全ワーカー・FFmpegを含むプロセスツリーのRSS合計の標本最大値です。`--memory-mib` を超えたことを観測すると処理を終了します。共有メモリも各プロセスのRSSに含まれます。

`--external-blobs` ではSQLiteにキーと検査値を格納し、圧縮RGBを隣の `<DB名>.blobs/` に保存します。従来のDB内の画素と混在でき、破損したコマは再度描きます。キャッシュを移す場合はDBとBLOBディレクトリを一緒に移してください。

```sh
cpu-render cache gc build/stage.sqlite
cpu-render cache gc build/stage.sqlite --keep-scene examples/stage.json
```

最初のコマンドは参照を失ったBLOBを回収します。`--keep-scene` を指定すると現在のシーンから参照されないコマも削除します。区間動画は別のキャッシュで、置き場は `--chunk-dir` で指定できます。

遠景の模様のちらつきは、シーンのルートに `"textureFilter": "trilinear"` を指定して抑えられます。テクスチャごとにミップ列を作り、透視投影後のUVの変化量に応じて隣接レベルを補間します。カラー画像はリニア光量で縮小し、法線・マスク等はデータ値で縮小します。

## Sophiaステージでの実測

Apple M5 Pro、2ワーカー、区間90コマ、30 fps、サンプル倍率1、予算8192 MiBで計測しました。SophiaのBVHをループし、同じ固定カメラでステージと音声を出力しています。下記の時間は描画・エンコード・結合を含む壁時計時間をコマ数で割った値です。

| 書き出し | コマ数 | ms/コマ | プロセスツリーのピークRSS |
| --- | ---: | ---: | ---: |
| 1920×1080 通し | 5400 | 16.71 | 4911.7 MiB |
| 1920×1080 再開（180コマ再利用） | 5400 | 16.30 | 5014.2 MiB |
| 3840×2160 通し | 240 | 65.61 | 6716.8 MiB |

独立した2回目を180コマでSIGKILLして再開し、5,400コマそれぞれの描画RGB SHA-256が通し書き出しと一致しました。両MP4をFFmpegでRGB24へデコードし直した5,400コマのハッシュ列も一致しました。素材がローカルにある環境では `python3 tests/verify_long_export.py <新しい作業ディレクトリ>` で書き出しと再開を検証できます。
