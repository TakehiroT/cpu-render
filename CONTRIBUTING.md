# cpu-render への貢献

バグ報告・改善提案・プルリクエストを歓迎します。通常の不具合は [Issues](https://github.com/TakehiroT/cpu-render/issues) へ、第三者に悪用され得る不具合は [非公開の報告窓口](SECURITY.md) へお送りください。

## 手元で確認する

[READMEのセットアップ](README.md#最初の動画を作る) で仮想環境とツールを用意し、プロジェクトのルートで実行します。

```sh
make test
python scene.py frame examples/orbit.json --frame 24 --out output/orbit-24.png
python scene.py render examples/orbit.json --out output/orbit.mp4
```

単体テストと `orbit.json` は第三者の素材を必要としません。Sophiaを使う統合検証は、対応するモデル・モーション・音源が手元にある場合に実行できます。

## プルリクエストを送る

リポジトリをフォークし、最新の `main` から作業ブランチを作ります。PRには変更の目的、動かしたコマンド、結果を記載してください。描画を変えた場合は、共有できる最小シーンと変更前後の画像があるとレビューしやすくなります。高速化を比較する場合は、機種、シーン、解像度、サンプル数、キャッシュの有無、計測に含めた範囲を添えてください。

生成された動画・キャッシュ・ネイティブライブラリはGitの対象外です。テスト用の素材には自作または再配布可能なものを使い、出典と条件を明記してください。提出するコードには本プロジェクトの [MITライセンス](LICENSE) が適用されます。

メンテナーはPR用の自動チェックとレビューの結果を確認し、GitHub上で `main` にマージします。
