# 配信向けの映像・音声マスタリング

シーンまたはシーケンスの `mastering` に出力設定を書くと、`cpu-render render` が映像の仕上げと音声マスターをまとめて書き出す。通常の書き出しと `--workers` を使う長尺書き出しの両方に適用される。

```json
{
  "mastering": {
    "preset": "youtube",
    "dither": true,
    "seed": 39,
    "fadeInFrames": 12,
    "fadeOutFrames": 12,
    "audio": {
      "targetLufs": -14,
      "maxTruePeakDb": -1,
      "fadeInSeconds": 0.25,
      "fadeOutSeconds": 0.5,
      "tailSeconds": 0.1
    }
  }
}
```

`preset` は `youtube` または `tiktok`。両方とも H.264 High、CRF 17、`yuv420p`、2秒の closed GOP、`faststart` を使用する。sRGB入力を12bitの中間画像を介してリニア化し、BT.709の伝達特性と行列でlimited-range YUVへ変換し、コンテナとH.264 SPSにBT.709の原色・伝達特性・行列とlimited rangeを明示する。GOP分割出力では指定した区間ごとにclosed GOPを作る。

`dither` の既定値は `true`、`seed` は `0`。固定の64×64 void-and-clusterランクテーブルをフレーム番号とseedで平行移動し、sRGBへ変換した浮動小数点値へ半LSB幅のブルーノイズを加えて8bitに丸める。テーブルは周期ガウシアンσ1.5、初期密度10%、seed177039から生成した。画像履歴を持たないため、任意の1コマと並列書き出しでRGBハッシュが一致する。

合成順序は3D描画、HDRポスト、テロップ、黒フェード、ディザと8bit量子化。映像フェードはフレーム番号から求め、最初と最後のコマが黒になる。シーケンスの `mastering` は連結後の全体フレーム番号を使う。各子シーンのポストと字幕を処理した後で、シーケンスの仕上げを適用する。

音声は48 kHz・ステレオにデコードして既存の `audio.volume` と使用区間を適用する。音声フェードと尺内の無音テールを加えた後、BS.1770統合ラウドネスと4倍補間トゥルーピークを自前測定する。K-weighting、400 ms窓・100 ms間隔、絶対ゲート−70 LUFS・相対ゲート−10 LUを使用する。48 kHzの2段フィルタ係数とトゥルーピーク補間係数はITUの表に従う。[ITU-R BS.1770-5](https://www.itu.int/rec/R-REC-BS.1770-5-202311-I)

線形ゲインの上限をトゥルーピークで決めるため、クレストファクタが大きい音源は−14 LUFSに届く前に−1 dBTPへ達する。その場合は到達ラウドネスと `peakLimited: true` をマニフェストの `audioMaster` に記録する。400 ms未満など積分ラウドネスを測定できない音声はLUFSを `null` で報告し、トゥルーピークの制御を続ける。AAC-LC・256 kbpsへ符号化した音声を復号して再測定し、ピークの増加があればゲインを下げて再符号化する。最終MP4へは検証したAACをそのままmuxする。

`tailSeconds` は動画の末尾に確保する無音区間で、映像の尺を延長しない。`fadeOutSeconds` は無音区間の直前に適用する。音声設定だけを変えた場合、描画済みの映像フレームはキャッシュから再利用される。

## 検証

```sh
python3 -m unittest discover -s tests -p test_mastering.py
cpu-render render scene.json --out output/master.mp4 --manifest output/master.json
cpu-render render scene.json --out output/long.mp4 --workers 2 --chunk-frames 120 --manifest output/long.json
ffprobe -v error -show_streams -of json output/master.mp4
```

テストは正弦波とピンクノイズの解析的な期待値、ゲート、サンプル間ピーク、AAC復号後の値、MP4の再現性と色タグ、およびsRGBからBT.709へ変換した画素値の解析的な期待値を検査する。ディザは低周波成分と暗部グラデーションの局所平均誤差で評価する。シーケンス全体のフェード、並列描画、および音声だけの変更後の映像キャッシュ再利用も実際の入口で検査する。
