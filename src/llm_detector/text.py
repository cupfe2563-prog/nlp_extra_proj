from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter
from urllib.parse import urlsplit

import numpy as np

from llm_detector.config import TRAINING_CONFIG as CONFIG


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return " ".join(text.lower().split())


def text_hash(text: str) -> str:
    return hashlib.sha256(normalize(text).encode()).hexdigest()


def clean_format(text: str) -> str:
    text = re.sub(r"(?m)^\s*(?:#{1,6}\s+|[-*+]\s+|\d+[.)]\s+|>\s+)", "", text)
    text = text.replace("```", "")
    text = re.sub(r"(\*{1,2}|_{1,2})(.+?)\1", r"\2", text)
    text = text.replace("`", "")
    return " ".join(text.split()).lower()


def canonical_url(url: str) -> str:
    parsed = urlsplit(url)
    host = (parsed.hostname or "").removeprefix("www.")
    return host.lower() + parsed.path.rstrip("/") + ("?" + parsed.query if parsed.query else "")


def domain(url: str) -> str:
    host = urlsplit(url).hostname or ""
    return host.removeprefix("www.").lower()


def language(text: str) -> str:
    russian = len(re.findall("[а-яё]", text.lower()))
    english = len(re.findall("[a-z]", text.lower()))
    total = russian + english
    if total < 20:
        return "other"
    if russian / total > 0.6:
        return "ru"
    if english / total > 0.8:
        return "en"
    return "other"


def truncate_text(text: str) -> str:
    limit = CONFIG["max_chars"]
    if len(text) > limit:
        left = limit // 2
        text = text[:left] + " " + text[-(limit - left - 1) :]
    return text


def prepare_text(text: str) -> str:
    return truncate_text(clean_format(text))


def input_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


FEATURE_NAMES = [
    "log_chars",
    "log_words",
    "word_mean",
    "word_std",
    "word_median",
    "word_q90",
    "unique_words",
    "hapax_words",
    "repeat_bigrams",
    "repeat_trigrams",
    "char_entropy",
    "char_diversity",
    "log_sentences",
    "sentence_mean",
    "sentence_std",
    "en_stopwords",
    "ru_stopwords",
    "long_words",
    "short_words",
    "digits",
    "latin",
    "cyrillic",
    "spaces",
    "other_chars",
    "url_count",
    "dot",
    "comma",
    "semicolon",
    "colon",
    "question",
    "exclamation",
    "double_quote",
    "single_quote",
    "dash",
    "bracket",
    "slash",
]

EN_STOP = set(
    "the a an and or but is are was were be been being to of in on for with at by from as that this it its we you they he she have has had not can will would if so than then".split()
)

RU_STOP = set(
    "и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только ее мне было вот от меня еще нет о из ему теперь когда даже ну вдруг ли если уже или ни быть был него до вас нибудь опять уж вам ведь там потом себя ничего ей может они тут где есть надо ней для мы тебя их чем была сам чтоб без будто чего раз тоже себе под будет ж тогда кто этот того потому какой совсем ним здесь этом один почти мой тем чтобы сейчас были куда зачем всех никогда можно при наконец два об другой хоть после над больше тот через эти нас про всего них какая много разве три эту моя впрочем хорошо свою этой перед иногда лучше чуть том нельзя такой им более всегда конечно всю между".split()
)


def repetition(words: list[str], size: int) -> float:
    grams = [tuple(words[i : i + size]) for i in range(len(words) - size + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def text_features(text: str) -> list[float]:
    words = re.findall(r"\w+", text)
    counts = Counter(words)
    lengths = np.array([len(word) for word in words] or [0], dtype=float)
    n = max(1, len(text))
    w = max(1, len(words))
    chars = Counter(text)
    entropy = -sum((count / n) * math.log2(count / n) for count in chars.values())
    sentences = [part for part in re.split(r"[.!?]+", text) if part.strip()]
    sentence_lengths = [len(re.findall(r"\w+", part)) for part in sentences] or [0]
    return [
        np.log1p(len(text)),
        np.log1p(len(words)),
        lengths.mean(),
        lengths.std(),
        np.median(lengths),
        np.quantile(lengths, 0.9),
        len(counts) / w,
        sum(v == 1 for v in counts.values()) / w,
        repetition(words, 2),
        repetition(words, 3),
        entropy,
        len(chars) / n,
        np.log1p(len(sentences)),
        np.mean(sentence_lengths),
        np.std(sentence_lengths),
        sum(word in EN_STOP for word in words) / w,
        sum(word in RU_STOP for word in words) / w,
        float((lengths >= 10).mean()),
        float((lengths <= 3).mean()),
        sum(char.isdigit() for char in text) / n,
        len(re.findall("[a-z]", text)) / n,
        len(re.findall("[а-яё]", text)) / n,
        sum(char.isspace() for char in text) / n,
        sum(not char.isalnum() and not char.isspace() for char in text) / n,
        len(re.findall(r"https?://|www\.", text)),
        text.count(".") / n,
        text.count(",") / n,
        text.count(";") / n,
        text.count(":") / n,
        text.count("?") / n,
        text.count("!") / n,
        (text.count('"') + text.count("«") + text.count("»")) / n,
        text.count("'") / n,
        (text.count("-") + text.count("—")) / n,
        sum(text.count(char) for char in "()[]{}") / n,
        text.count("/") / n,
    ]


def feature_matrix(texts: list[str]) -> np.ndarray:
    matrix = np.array([text_features(text) for text in texts], dtype=np.float32)
    if matrix.size and matrix.shape[1] != len(FEATURE_NAMES):
        raise ValueError("Feature names do not match the extracted columns")
    if not np.isfinite(matrix).all():
        raise ValueError("Text features contain NaN or infinity")
    return matrix


def page_ngrams(text: str) -> str:
    """Preserve paragraph boundaries through sklearn whitespace normalization."""

    def word_shape(match: re.Match[str]) -> str:
        word = match[0]
        if word.isupper():
            return "A"
        return "W" if word[0].isupper() else "w"

    shape = re.sub(r"\d+", "0", text)
    shape = re.sub(r"[^\W\d_]+", word_shape, shape)
    return (text + "\n\n" + shape).replace("\n", "¶")


def layout_features(text: str) -> list[float]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    lengths = [len(line) for line in lines] or [0]
    n = len(lengths)
    markers = [
        r"(?m)^#{1,6} ",
        r"(?m)^ *[-+*] ",
        r"(?m)^ +\S",
        r"(?m)^\d+[.)] ",
        r"\n\n",
        r"(?<!\n)\n(?!\n)",
        r"\n{3,}",
        r"(?<! ) \n",
        r"(?<! )  \n",
        r" {3,}",
        r"\n +\n",
        r"\S\n\n\S",
        r"[.!?]\n",
        r"[:;]\n",
        r"\*\*",
        r"\|",
        r"—",
        r"–",
        r"---",
        r"[“”’]",
        r"[«»]",
        r"\\[^\w]",
        r"\b[A-ZА-ЯЁ]{2,}\b",
        r"\b[A-ZА-ЯЁ]\w+",
        r"[\u2000-\u200f\u202f\xa0]",
        r"\S {2,}\S",
        r"\w [.,!?;:]",
        r"[.,!?;:][^\s\d]",
        r"(?m)^.{1,24}$",
    ]
    counts = [len(re.findall(pattern, text)) for pattern in markers]
    return [
        len(text),
        n,
        max(lengths),
        np.mean(lengths),
        np.std(lengths),
        lengths[0],
        lengths[-1],
        len(set(lines)) / n,
        int(text.endswith((".", "!", "?"))),
        int(text.startswith("#")),
        *counts,
        *[count / n for count in counts],
    ]
