"""OCR bằng EasyOCR (cell 13, 14 của notebook): thumbnail + frame 25% / 75%; slideshow thì OCR mọi slide.

Kết quả gộp các lần trước (``ocr_v2.csv`` ở input / cache / work_dir), chỉ chạy video còn thiếu, ghi nối tiếp.
``clean_ocr`` bỏ chuỗi quá ngắn, chỉ có số / ký hiệu, watermark (TikTok, CapCut, @user, follow, ...).
"""

from __future__ import annotations

import csv
import os
import re

import pandas as pd
from loguru import logger

from model.paths import Finder

OCR_DROP = re.compile(r"^@|tik\s*tok|capcut|douyin|follow|đăng\s*ký|subscribe", re.I)


def clean_ocr(tokens: list[str]) -> str:
    out: list[str] = []
    for t in tokens:
        t = re.sub(r"\s+", " ", str(t)).strip()
        if len(t) < 2 or OCR_DROP.search(t) or not re.search(r"[^\W\d_]", t):
            continue
        if t not in out:
            out.append(t)
    return " ".join(out)


def load_ocr(finder: Finder) -> pd.DataFrame:
    parts = [pd.read_csv(p, dtype={"video_id": str}, encoding="utf-8-sig") for p in finder.find("ocr_v2.csv")]
    if not parts:
        return pd.DataFrame(columns=["video_id", "ocr_raw", "ocr_status"])
    t = pd.concat(parts, ignore_index=True)
    t["ocr_raw"] = t["ocr_raw"].fillna("").astype(str)
    return t[t["ocr_status"] == "ok"].drop_duplicates("video_id", keep="last")


def ocr_frames_of(frame_paths: list[str | None], media_type: str | None, n_frames: int,
                  ocr_frames: list[int]) -> list[str]:
    ks = range(n_frames) if media_type == "slideshow" else ocr_frames
    return list(dict.fromkeys(frame_paths[k] for k in ks if frame_paths[k]))


def run_ocr(vids: list[str], frame_paths: list[list[str | None]], media_type: dict[str, str], finder: Finder,
            work_dir: str, n_frames: int, ocr_frames: list[int], device: str) -> None:
    old = load_ocr(finder)
    done = set(old["video_id"])
    todo = [(i, v) for i, v in enumerate(vids)
            if v not in done and ocr_frames_of(frame_paths[i], media_type.get(v), n_frames, ocr_frames)]
    logger.info("OCR đã có: {} | cần chạy: {}", len(done), len(todo))
    out = os.path.join(work_dir, "ocr_v2.csv")
    os.makedirs(work_dir, exist_ok=True)
    if len(old):  # gộp OCR cũ rồi ghi đè -> output lần này luôn đủ OCR cũ + mới
        old.to_csv(out, index=False, encoding="utf-8-sig")
    if not todo:
        finder.refresh()
        return
    import easyocr
    from tqdm.auto import tqdm

    reader = easyocr.Reader(["vi", "en"], gpu=(device == "cuda"), verbose=False)
    new_file = not os.path.exists(out)
    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["video_id", "ocr_raw", "ocr_status"])
        for i, v in tqdm(todo, desc="OCR"):
            texts: list[str] = []
            try:
                for p in ocr_frames_of(frame_paths[i], media_type.get(v), n_frames, ocr_frames):
                    texts += reader.readtext(p, detail=0, width_ths=0.7, height_ths=0.7)
                w.writerow([v, " ||| ".join(map(str, texts)), "ok"])
            except Exception as e:  # noqa: BLE001 — ảnh hỏng: ghi error, lần sau thử lại
                logger.warning("[OCR lỗi] {}: {}", v, str(e)[:200])
                w.writerow([v, "", "error"])
            f.flush()
    del reader
    finder.refresh()


def attach_ocr(df: pd.DataFrame, finder: Finder) -> pd.DataFrame:
    vids = df["video_id"].tolist()
    ocr = load_ocr(finder)
    df = df.drop(columns=["ocr_raw"], errors="ignore").merge(ocr[["video_id", "ocr_raw"]], on="video_id", how="left")
    df["ocr_raw"] = df["ocr_raw"].fillna("")
    df["ocr_text"] = df["ocr_raw"].apply(lambda s: clean_ocr(s.split(" ||| ")) if s else "")
    assert df["video_id"].tolist() == vids
    logger.info("Video có OCR (sau lọc): {}/{}", int((df["ocr_text"] != "").sum()), len(df))
    return df
