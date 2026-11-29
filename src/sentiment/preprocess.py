"""Tweet-aware text preprocessing profiles for neural and transformer tracks."""

from __future__ import annotations

import html
import re
from typing import Iterable

_URL_RE = re.compile(r"(?i)(?:https?://\S+|www\.\S+)")
_MENTION_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_]+")
_HASHTAG_RE = re.compile(r"#([A-Za-z0-9_]+)")
_REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}")
_WHITESPACE_RE = re.compile(r"\s+")

_URL_SENTINEL = "\x00url\x00"
_USER_SENTINEL = "\x00user\x00"


def _preprocess_neural_tweet(text: str) -> str:
    if not text or not isinstance(text, str):
        return "<EMPTY>"
    s = html.unescape(text)
    s = s.replace("\u2019", "'").replace("\u2018", "'")
    s = _URL_RE.sub(f" {_URL_SENTINEL} ", s)
    s = _MENTION_RE.sub(f" {_USER_SENTINEL} ", s)
    s = _HASHTAG_RE.sub(r"\1", s)
    s = s.lower()
    s = _REPEAT_CHAR_RE.sub(r"\1\1", s)
    s = s.replace(_URL_SENTINEL, "<URL>").replace(_USER_SENTINEL, "<USER>")
    s = _WHITESPACE_RE.sub(" ", s).strip()
    return s if s else "<EMPTY>"


def _preprocess_transformer_tweet(text: str) -> str:
    if not text or not isinstance(text, str):
        return "."
    s = html.unescape(text)
    s = _MENTION_RE.sub("@user", s)
    s = _URL_RE.sub("http", s)
    s = _WHITESPACE_RE.sub(" ", s).strip()
    return s if s else "."


def preprocess_text(text: str, profile: str = "neural_tweet") -> str:
    """Normalize a single tweet according to the requested profile."""
    if profile == "neural_tweet":
        return _preprocess_neural_tweet(text)
    if profile == "transformer_tweet":
        return _preprocess_transformer_tweet(text)
    raise ValueError(f"Unsupported preprocess profile: {profile!r}")


def preprocess_batch(texts: Iterable[str], profile: str = "neural_tweet") -> list[str]:
    """Normalize a batch of tweets according to the requested profile."""
    if profile == "neural_tweet":
        fn = _preprocess_neural_tweet
    elif profile == "transformer_tweet":
        fn = _preprocess_transformer_tweet
    else:
        raise ValueError(f"Unsupported preprocess profile: {profile!r}")
    return [fn(t) for t in texts]
