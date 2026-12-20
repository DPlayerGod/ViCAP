"""Transcript PhoWhisper cho dataset huấn luyện (cell 10, 11 của notebook).

Gộp transcript cũ (mọi ``*transcript*.csv`` có cột ``video_id`` + ``transcript_raw``) và các lần chạy trước
(``transcript_full_v2.csv``, ``transcript_v2.csv``), chỉ chạy ASR cho video còn thiếu, ghi nối tiếp vào
``transcript_v2.csv`` của ``work_dir`` sau mỗi nhóm file nên bị ngắt vẫn chạy tiếp được. Model, tham số sinh và cách
chia nhóm dùng chung ``vicap.features.asr`` với pipeline hệ thống.
"""

from __future__ import annotations

import csv
import glob
import os

import numpy as np
import pandas as pd
from loguru import logger

from model.paths import Finder, index_dir

TRANSCRIPT_COLS = ["video_id", "transcript_raw", "transcript_status", "asr_model"]
FINAL_STATUS = ("ok", "empty_or_music")  # như notebook: "missing" được kiểm lại ở lần sau
NEW_OUTPUTS = ("transcript_v2.csv", "transcript_full_v2.csv")


def _old_transcript_files(input_root: str) -> list[str]:
    out = []
    for p in sorted(glob.glob(os.path.join(input_root, "**", "*transcript*.csv"), recursive=True)):
        if os.path.basename(p) in NEW_OUTPUTS:
            continue
        try:
            cols = pd.read_csv(p, nrows=0, encoding="utf-8-sig").columns
        except Exception:  # noqa: BLE001 — csv hỏng / không đọc được thì bỏ
            continue
        if {"video_id", "transcript_raw"} <= set(cols):
            out.append(p)
    return out


def read_transcript_csv(p: str, default_model: str) -> pd.DataFrame:
    t = pd.read_csv(p, dtype={"video_id": str}, encoding="utf-8-sig")
    t["video_id"] = t["video_id"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    t["transcript_raw"] = t["transcript_raw"].fillna("").astype(str)
    if "transcript_status" not in t.columns:  # không có status: có chữ = ok, rỗng = chạy lại
        t["transcript_status"] = np.where(t["transcript_raw"].str.split().str.len() > 0, "ok", "unknown")
    t["transcript_status"] = t["transcript_status"].fillna("unknown")
    if "asr_model" not in t.columns:
        t["asr_model"] = default_model
    return t[TRANSCRIPT_COLS]


def load_transcripts(finder: Finder, input_root: str, asr_model: str, final_only: bool = True) -> pd.DataFrame:
    parts = [read_transcript_csv(p, asr_model) for p in _old_transcript_files(input_root)]
    parts += [read_transcript_csv(p, asr_model) for p in finder.find("transcript_full_v2.csv")]
    parts += [read_transcript_csv(p, asr_model) for p in finder.find("transcript_v2.csv")]
    if not parts:
        return pd.DataFrame(columns=TRANSCRIPT_COLS)
    t = pd.concat(parts, ignore_index=True)
    t = t[t["asr_model"] == asr_model]
    # ưu tiên bản final (ok / empty_or_music), trong cùng loại lấy bản mới nhất
    t = t.assign(_final=t["transcript_status"].isin(FINAL_STATUS), _ord=np.arange(len(t)))
    t = t.sort_values(["_final", "_ord"]).drop_duplicates("video_id", keep="last")
    if final_only:
        t = t[t["_final"]]
    return t.drop(columns=["_final", "_ord"])


def run_asr(vids: list[str], finder: Finder, input_root: str, audio_dir: str, work_dir: str,
            asr_model: str, device: str) -> None:
    have = load_transcripts(finder, input_root, asr_model)
    done = set(have["video_id"])
    todo = [v for v in vids if v not in done]
    logger.info("ASR {} | đã có transcript: {}/{} | cần chạy bù: {}", asr_model, len(vids) - len(todo),
                len(vids), len(todo))
    if not todo:
        return
    aidx = index_dir(audio_dir)
    audio_map: dict[str, str] = {}
    if "audio_index.csv" in aidx:
        ai = pd.read_csv(aidx["audio_index.csv"], dtype={"video_id": str})
        audio_map = dict(zip(ai["video_id"], ai["audio_filename"].astype(str), strict=True))
    pre_status: dict[str, str] = {}
    if "audio_extract_errors.csv" in aidx:
        er = pd.read_csv(aidx["audio_extract_errors.csv"], dtype={"video_id": str})
        m = {"missing_video_file": "missing", "too_short": "empty_or_music"}
        pre_status = {v: m[s] for v, s in zip(er["video_id"], er["status"], strict=True) if s in m}

    def audio_path(v: str) -> str | None:
        return aidx.get(os.path.basename(audio_map.get(v, "")))

    rows = {v: ("", pre_status[v]) for v in todo if v in pre_status}
    rows.update({v: ("", "missing") for v in todo if v not in rows and audio_path(v) is None})
    runnable = [v for v in todo if v not in rows]
    logger.info("  không có audio: {} | audio quá ngắn: {} | chạy ASR: {}",
                sum(s == "missing" for _, s in rows.values()), sum(s == "empty_or_music" for _, s in rows.values()),
                len(runnable))

    out = os.path.join(work_dir, "transcript_v2.csv")
    os.makedirs(work_dir, exist_ok=True)
    new_file = not os.path.exists(out)
    n_err = 0
    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(TRANSCRIPT_COLS)
        for v, (text, status) in rows.items():
            w.writerow([v, text, status, asr_model])
        f.flush()
        if runnable:
            from tqdm.auto import tqdm

            from vicap.features.asr import FILE_BATCH, load_asr, status_of, transcribe

            asr = load_asr(asr_model, device)
            for g in tqdm(range(0, len(runnable), FILE_BATCH), desc=f"ASR (batch {FILE_BATCH} file)"):
                group = runnable[g:g + FILE_BATCH]
                results = transcribe(asr, [audio_path(v) for v in group])
                for v, (text, err) in zip(group, results, strict=True):
                    if err:
                        n_err += 1
                        logger.warning("[ASR lỗi] {}: {}", v, err)
                    w.writerow([v, text, status_of(text, err), asr_model])
                f.flush()
            del asr
    if n_err:
        logger.warning("{} video ASR lỗi (status=error, lần chạy sau sẽ thử lại)", n_err)
    finder.refresh()


def attach_transcripts(df: pd.DataFrame, finder: Finder, input_root: str, asr_model: str,
                       work_dir: str) -> pd.DataFrame:
    """Gắn ``transcript_raw`` / ``transcript_status`` vào ``df`` và ghi ``transcript_full_v2.csv`` (cell 11)."""
    vids = df["video_id"].tolist()
    tr_all = load_transcripts(finder, input_root, asr_model, final_only=False)
    os.makedirs(work_dir, exist_ok=True)
    tr_all[tr_all["video_id"].isin(set(vids))].to_csv(
        os.path.join(work_dir, "transcript_full_v2.csv"), index=False, encoding="utf-8-sig")
    df = df.drop(columns=["transcript_raw", "transcript_status"], errors="ignore").merge(
        tr_all[["video_id", "transcript_raw", "transcript_status"]], on="video_id", how="left")
    df["transcript_raw"] = df["transcript_raw"].fillna("")
    df["transcript_status"] = df["transcript_status"].fillna("missing")
    assert df["video_id"].tolist() == vids
    logger.info("transcript_status: {}", df["transcript_status"].value_counts().to_dict())
    # như notebook: transcript_v2.csv của lần này chứa đủ transcript cũ + mới -> lần sau chỉ cần output này
    tr_all.to_csv(os.path.join(work_dir, "transcript_v2.csv"), index=False, encoding="utf-8-sig")
    return df
