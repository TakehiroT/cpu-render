# テロップ検証用フォント

`text-test.ttf` は Noto Sans JP の400ウェイトから、テストで使う日本語とASCIIを抽出したフォントです。公開テストを同じ字形で再実行するために同梱しています。フォントのライセンスは同じフォルダの `OFL.txt` です。名前は `cpu-render Test Sans` に変更しました。

取得元は Google Fonts の [Noto Sans JP](https://github.com/google/fonts/tree/main/ofl/notosansjp) です。取得した元ファイルの SHA-256 は `c2f3b4d463500a2ddcd3849cded1fceeb9fd6d1c32e6cbecd568453ba50fc68f` です。fontTools の `instantiateVariableFont(..., {"wght": 400})` と `subset.Subsetter` で400ウェイトを固定し、ASCIIと「光の中で踊る世界ソフィア歌詞影日本語全身顔アップ」の文字を残しました。フォントの著作権表示とライセンスを保持しています。

本番字幕には必要な文字を含むフォントファイルを `font` に指定します。
