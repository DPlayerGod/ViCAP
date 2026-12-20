"""Chuẩn bị text (cell 16, 17, 55 của notebook): làm sạch transcript, ghép ``text_all``, tách caption / hashtag.

Encoder PhoBERT dùng chung với hệ thống: ``vicap.features.text.PhoBert`` (đã so với cache ``.npz`` của Kaggle).
"""

from __future__ import annotations

import re

import pandas as pd

from vicap.features.text import word_segment

ASR_JUNK = re.compile(r"(ghiền\s+mì\s+gõ|đăng\s*ký\s+kênh|subscribe|bấm\s+chuông|"
                      r"cảm\s+ơn\s+các\s+bạn\s+đã\s+(xem|theo\s+dõi)|thank\s+you\s+for\s+watching|"
                      r"hẹn\s+gặp\s+lại\s+các\s+bạn)", re.I)
HASH_RE = re.compile(r"#\S+")


def asr_tag(asr_model: str) -> str:
    """``vinai/PhoWhisper-medium`` → ``PhoWhisper_medium`` (một phần tên cache)."""
    return re.sub(r"\W+", "_", asr_model.split("/")[-1])


def clean_transcript(t: object, max_words: int = 180) -> str:
    """Bỏ vòng lặp từ do hallucination, câu < 3 từ, câu rác (đăng ký kênh, ...), câu trùng; cắt ``max_words`` từ."""
    t = re.sub(r"\b(\w+)(\s+\1){3,}\b", r"\1", str(t))
    out: list[str] = []
    for s in re.split(r"[.!?\n]+", t):
        s = s.strip()
        if len(s.split()) >= 3 and not ASR_JUNK.search(s) and s not in out:
            out.append(s)
    return " ".join(" ".join(out).split()[:max_words])


def build_text_all(row: pd.Series) -> str:
    parts = [word_segment(row["caption_hashtag"])]
    if row["ocr_text"]:
        parts.append("OCR : " + word_segment(row["ocr_text"]))
    if row["transcript_clean"]:
        parts.append("Audio : " + word_segment(row["transcript_clean"]))
    return " </s> ".join(p for p in parts if p.strip())


def caption_only(caption: str) -> str:
    """Caption bỏ ``#hashtag`` (đợt 2: hashtag phụ thuộc kênh bao nhiêu)."""
    return re.sub(r"\s+", " ", HASH_RE.sub(" ", caption)).strip()


def hashtag_only(hashtags: list[str], caption: str) -> str:
    return " ".join(dict.fromkeys([t.strip() for t in hashtags if t.strip()] + HASH_RE.findall(caption)))


def add_text_columns(df: pd.DataFrame, max_words: int, with_text_all: bool = False) -> pd.DataFrame:
    """Thêm ``transcript_clean``, ``caption_only``, ``hashtag_only`` (và ``text_all`` nếu cần: chậm vì pyvi)."""
    df["transcript_clean"] = df["transcript_raw"].apply(lambda t: clean_transcript(t, max_words))
    df["caption_only"] = df["caption"].apply(caption_only)
    df["hashtag_only"] = [hashtag_only(h, c) for h, c in zip(df["hashtag"], df["caption"], strict=True)]
    if with_text_all:
        df["text_all"] = df.apply(build_text_all, axis=1)
    return df
