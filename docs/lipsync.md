# ボーカルから口パクを作る

`cpu-render lipsync` は、ボーカルステムと歌詞からVRM 1.0／0.xの口の表情 `aa`、`ih`、`ou`、`ee`、`oh` を作ります。各コマの時刻はステムの先頭を0秒として数えます。音声を使うのは生成時と監査時です。シーンの音声トラックは別途、同じ時刻合わせで指定してください。

```sh
cpu-render lipsync vocal.wav --alignment phones.json --scene stage.json --node sophia --out singing.json
cpu-render render singing.json --out singing.mp4
cpu-render lipsync vocal.wav --lyrics lyrics.txt --fps 30 --out mouth.json
cpu-render lipsync-audit vocal.wav mouth.json --reference human.lab
```

| 用意できる素材 | 入力と処理 |
| --- | --- |
| 音素の時刻 | `--alignment` に `{"phonemes":[{"start":0.10,"end":0.18,"phone":"m"},{"start":0.18,"end":0.50,"phone":"a"}]}` またはHTKの単音素 `.lab` を渡します。JSONは秒、HTKは100 ns単位です。両唇音の区間では閉口します。 |
| 歌詞の時刻 | 歌詞SRT、`words` の配列、またはSuno形式の `data.alignedWords`（`word`, `startS`, `endS`）を `--alignment` に渡します。各区間内で歌詞の発音を音声と整列します。 |
| 歌詞だけ | `--lyrics lyrics.txt` を指定します。10 msごとの有声強度・母音コストと、歌詞の音素順を使った動的計画法で歌の区切りを推定します。長い曲はSRTでフレーズを区切るとメモリ使用量を減らせます。 |
| ボーカルだけ | 引数は音声だけです。プリエンファシスとLPCで推定したスペクトル包絡の第1・第2共鳴から母音を選び、音声エネルギーで開口量を決めます。強い伴奏がある場合はボーカルを分離してから入力してください。 |

かなの歌詞は基本の依存関係で処理できます。漢字にはかな読み用の `pykakasi`、英単語には発音辞書の `cmudict` が必要です。必要なものをCLIと同じPython環境にインストールしてください。特殊な読みや辞書にない単語には、音素の時刻を直接指定できます。開く前の先読み時間は `--attack`、母音の余韻は `--release`（秒）、1秒当たりの最大開閉量は `--max-speed` で調整します。

シーンに書き込むときは元のシーンと別の出力先を指定します。母音5種のトラックを差し替え、他の表情とノードを引き継ぎます。シーンを指定しない場合は `fps`、`frames`、`expressions` を持つJSONになります。`expressions` は5種類すべての母音を定義したモデルのノードにそのまま設定できます。一部の母音だけを持つモデルには `--scene` と `--node` を使うと、使わない母音を省いて設定できます。単体出力は既定24 fpsで、音声の尺を覆うコマ数です。

## 精度と同期を調べる

`lipsync-audit` は音声エネルギーと合計開口量の相互相関を取り、`lagFrames` が正なら口の遅れ、負なら口の先行を表します。無音など相関が定義できない場合は `null` です。音素正解を指定すると、母音区間のフレーム中心で正解と最大weightの母音を比較します。開口量0.05以下は不一致として数えます。

PJS ver.1.1の歌唱005・006を順に連結し、先頭30秒（30 fpsの900コマ、正解母音526コマ）を測りました。歌詞はMusicXMLから時刻を外して取り出しています。母音一致率は音声のみ73.8%、歌詞付き81.6%、人手音素時刻を入力した場合99.8%でした。最後の値は入力済みの音素をトラックが保った割合です。3経路とも相関の最大点は0コマ、2回生成したJSONはバイト一致しました。結果はこの歌手・区間での実測です。

歌唱コーパスのzipと、人手修正ラベルv2の `pjs005.lab`、`pjs006.lab` を別途用意して次のコマンドで再現できます。音源とラベルには各配布元のライセンスが適用されます。[PJS歌唱コーパス](https://sites.google.com/site/shinnosuketakamichi/research-topics/pjs_corpus)・[人手音素ラベルの固定版](https://github.com/UtaUtaUtau/pjs-manual-labels/tree/022d09bffeda9ca122d59a9e5ebfcedd98f5709a/v2)

```sh
python3 tests/verify_lipsync.py /path/to/PJS_corpus_ver1.1.zip /path/to/pjs-manual-labels/v2
```
