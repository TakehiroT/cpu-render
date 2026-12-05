"""音素ラベル・歌詞・SRTを調音状態と秒単位の区間に変換する。"""

import functools
import json
import math
import re
import unicodedata

VOWEL_MAP = dict(zip("aiueo", range(5)))
CLOSED = -2
REST = -1
OTHER = -3
ENGLISH = {
    "AA": "a",
    "AE": "a",
    "AH": "a",
    "AO": "o",
    "AY": "ai",
    "AW": "au",
    "EH": "e",
    "ER": "a",
    "EY": "ei",
    "IH": "i",
    "IY": "i",
    "OW": "ou",
    "OY": "oi",
    "UH": "u",
    "UW": "u",
}
SILENCE = {"sil", "sp", "pau", "ap", "br", "spn", "silb", "sile", "exh", "gs", "cl"}


def phones(label):
    token = re.sub(r"[012]$", "", label.strip())
    lower = token.lower()
    if lower in ("p", "b", "m", "py", "by", "my"):
        return [CLOSED]
    if lower in SILENCE:
        return [REST]
    if token in ("aa", "ih", "ou", "ee", "oh"):
        return [("aa", "ih", "ou", "ee", "oh").index(token)]
    if lower in VOWEL_MAP:
        return [VOWEL_MAP[lower]]
    return [VOWEL_MAP[c] for c in ENGLISH.get(token.upper(), "")] or [OTHER]


@functools.lru_cache(maxsize=1)
def english_dictionary():
    try:
        import cmudict
    except ImportError as exc:
        raise ValueError(
            "英語の単語を読むには cmudict をインストールしてください"
        ) from exc
    return cmudict.dict()


@functools.lru_cache(maxsize=1)
def kana_converter():
    try:
        import pykakasi
    except ImportError as exc:
        raise ValueError(
            "漢字の読みを求めるには pykakasi をインストールしてください"
        ) from exc
    return pykakasi.kakasi()


KANA = {
    c: i
    for i, chars in enumerate(
        (
            "あぁかがさざただなはばぱまゃやらわゎ",
            "いぃきぎしじちぢにひびぴみりゐ",
            "うぅくぐすずつづぬふぶぷむゅゆるゔ",
            "えぇけげせぜてでねへべぺめれゑ",
            "おぉこごそぞとどのほぼぽもょよろを",
        )
    )
    for c in chars
}


def lyric_symbols(text):
    """日本語はかな読み、英単語は発音辞書から母音と両唇閉鎖を得る。"""
    text = unicodedata.normalize("NFKC", text)
    symbols = []
    for word in re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)*|[ぁ-ヿ一-鿿々ー]+", text):
        if word.isascii():
            readings = english_dictionary().get(word.lower())
            if not readings:
                raise ValueError(
                    f"発音辞書にない単語です。音素列で指定してください: {word}"
                )
            symbols.extend(s for p in readings[0] for s in phones(p) if s != OTHER)
            continue
        if re.search("[一-鿿々]", word):
            word = "".join(v["hira"] for v in kana_converter().convert(word))
        for char in word:
            if "ァ" <= char <= "ヶ":
                char = chr(ord(char) - 96)
            if char == "ー" and symbols and symbols[-1] >= 0:
                symbols.append(symbols[-1])
            elif char in "んっ":
                symbols.append(REST)
            elif char in KANA:
                if char in "ゃゅょぁぃぅぇぉ" and symbols and symbols[-1] >= 0:
                    symbols.pop()
                if char in "ばびぶべぼぱぴぷぺぽまみむめも":
                    symbols.append(CLOSED)
                symbols.append(KANA[char])
    if not symbols:
        raise ValueError("歌詞から発音を読み取れません")
    return symbols


def srt_time(text):
    hour, minute, second = text.replace(",", ".").split(":")
    return int(hour) * 3600 + int(minute) * 60 + float(second)


def timing(path):
    """(開始秒, 終了秒, 種類, 発音または歌詞) の列。"""
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".srt":
        rows = []
        for block in re.split(r"\n\s*\n", text.strip()):
            lines = block.splitlines()
            if not lines:
                raise ValueError("タイムスタンプが空です")
            i = 1 if lines[0].strip().isdigit() else 0
            if len(lines) <= i + 1 or "-->" not in lines[i]:
                raise ValueError("SRTのキューには時刻と歌詞が必要です")
            start, end = lines[i].split("-->")
            rows.append(
                (
                    srt_time(start.strip()),
                    srt_time(end.strip()),
                    "text",
                    " ".join(lines[i + 1 :]),
                )
            )
    elif path.suffix.lower() == ".lab":
        rows = []
        for line in text.splitlines():
            if line.strip():
                start, end, ph = line.split()
                rows.append((int(start) / 1e7, int(end) / 1e7, "phone", ph))
    else:
        data = json.loads(text)
        if isinstance(data, dict):
            data = data.get("data", data)
        if isinstance(data, dict):
            data = next(
                (
                    data[key]
                    for key in ("phonemes", "alignedWords", "words", "segments")
                    if key in data
                ),
                None,
            )
        if not isinstance(data, list):
            raise ValueError(
                "タイムスタンプには phonemes・alignedWords・words・segments の配列が必要です"
            )
        rows = []
        for item in data:
            if not isinstance(item, dict):
                raise TypeError(
                    "タイムスタンプの各要素には開始・終了と音素または単語が必要です"
                )
            label = item.get("phoneme") or item.get("phone")
            start = item.get("start", item.get("startS"))
            end = item.get("end", item.get("endS"))
            rows.append(
                (
                    float(start),
                    float(end),
                    "phone" if label else "text",
                    label or item.get("word") or item.get("text"),
                )
            )
    previous = 0.0
    for start, end, kind, value in rows:
        if not (
            math.isfinite(start)
            and math.isfinite(end)
            and previous <= start < end
            and isinstance(value, str)
            and value.strip()
        ):
            raise ValueError(
                "タイムスタンプは重複しない昇順の有限区間とラベルで指定してください"
            )
        previous = end
    if not rows:
        raise ValueError("タイムスタンプが空です")
    return rows
