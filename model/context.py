"""``Ctx``: mọi thứ một experiment cần, thay cho biến toàn cục của notebook.

``build_ctx(cfg)`` làm đúng phần đầu notebook (cell 4–24):

1. Tìm dữ liệu (dataset, audio, frames) dưới ``input_root``, đọc ``dataset.csv`` + ``label_list.json``.
2. Transcript ASR và OCR: đọc từ CSV đã có (input / cache / work_dir); ``compute_features`` và ``run_asr`` / ``run_ocr``
   bật thì chạy bù video còn thiếu.
3. Cột text phụ (``transcript_clean``, ``caption_only``, ``hashtag_only``).
4. Fold: đọc ``cv_folds_bal.json`` nếu phủ đủ video có nhãn, không thì tạo mới; ghi lại vào ``work_dir``.
5. ``ResultStore``: nạp ``ablation_out.pkl`` cùng ``folds_hash``.

Đặc trưng (``ctx.feat``) nạp lười theo tên, chỉ khi một cấu hình phải train hoặc một bảng cần embedding.
"""

from __future__ import annotations

import glob
import os
import shutil
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from model.config import TrainingConfig
from model.data import Dataset, load_dataset
from model.folds import check_folds, folds_hash, load_folds, make_folds, save_folds
from model.paths import Finder, ensure_dir, resolve_dataset_dir, resolve_dir
from model.store import ABL_FILE, ResultStore

CACHE_PATTERNS = ["*__{tag}.npz", "ocr_v2.csv", "transcript_v2.csv", "transcript_full_v2.csv"]


@dataclass
class Ctx:
    cfg: TrainingConfig
    finder: Finder
    data: Dataset
    folds: dict[str, list[dict[str, np.ndarray]]]
    store: ResultStore
    device: str
    audio_dir: str = ""
    frames_dir: str = ""
    shared: dict[str, Any] = field(default_factory=dict)  # kết quả truyền giữa các mục (λ, FINAL, hiệu chỉnh, …)
    written: list[str] = field(default_factory=list)  # file output của lần chạy (cho manifest)

    @cached_property
    def feat(self):
        from model.features.build import Features

        return Features(self)

    @cached_property
    def creator_t(self):
        import torch

        return torch.tensor(pd.factorize(self.data.creator)[0], device=self.device)

    @property
    def work_dir(self) -> str:
        return self.cfg.work_dir

    def path(self, fname: str) -> str:
        return os.path.join(self.cfg.work_dir, fname)

    def show(self, t: pd.DataFrame, fname: str, index: bool = True) -> pd.DataFrame:
        """Ghi bảng ra ``work_dir/fname`` (utf-8-sig như notebook) và in ra log."""
        t.to_csv(self.path(fname), encoding="utf-8-sig", index=index)
        self.written.append(fname)
        with pd.option_context("display.max_columns", 30, "display.width", 200, "display.max_colwidth", 60):
            logger.info("{}\n{}", fname, t.head(60).to_string())
        return t

    def savefig(self, fig, fname: str, dpi: int = 150) -> None:
        import matplotlib.pyplot as plt

        fig.tight_layout()
        fig.savefig(self.path(fname), dpi=dpi)
        plt.close(fig)
        self.written.append(fname)


def copy_cache_to_work(cfg: TrainingConfig) -> int:
    """Kaggle: chép cache từ input sang output của version này, lần sau chỉ cần add output mới nhất (cell 24)."""
    n = 0
    for pat in CACHE_PATTERNS:
        for p in glob.glob(os.path.join(cfg.input_root, "**", pat.format(tag=cfg.cache_tag)), recursive=True):
            dst = os.path.join(cfg.work_dir, os.path.basename(p))
            if not os.path.exists(dst):
                shutil.copy(p, dst)
                n += 1
    logger.info("[output] chép {} file cache từ input sang work_dir", n)
    return n


def build_ctx(cfg: TrainingConfig, with_text: bool = True) -> Ctx:
    ensure_dir(cfg.work_dir)
    finder = Finder([cfg.input_root, *cfg.cache_dirs], cfg.work_dir)
    dataset_dir = resolve_dataset_dir(cfg.dataset_dir, cfg.input_root)
    audio_dir = resolve_dir(cfg.audio_dir, "audio_dir", cfg.input_root, marker="audio_index.csv")
    frames_dir = resolve_dir(cfg.frames_dir, "frames_dir", cfg.input_root, marker="frames_manifest.csv",
                             name_glob="*frames*")
    data = load_dataset(dataset_dir, frames_dir, cfg.n_frames)
    device = cfg.resolved_device()
    logger.info("Device: {}", device)

    if with_text:
        _attach_text(cfg, finder, data, audio_dir, device)

    # ── fold ──
    F = load_folds(finder.find(cfg.folds_file), data.pos_of, data.has_label)
    if F is None:
        logger.info("Tạo fold mới ({} phương án mỗi kiểu)", cfg.fold_tries)
        F = make_folds(data.Y, data.creator, data.EL, cfg.n_folds, cfg.seed, cfg.fold_tries)
    save_folds(F, data.ids, os.path.join(cfg.work_dir, cfg.folds_file))
    check_folds(F, data.creator, data.Y, data.label_list)
    h = folds_hash(F, data.ids)
    logger.info("folds_hash = {}", h)

    # ── kết quả đã có ──
    store = ResultStore(os.path.join(cfg.work_dir, ABL_FILE), h)
    if cfg.reuse_ablation:
        srcs = finder.find(ABL_FILE)
        store.load_from(srcs)
        own = os.path.abspath(store.path)
        if store.out and any(os.path.abspath(p) != own for p in srcs):
            store.save()  # như notebook: output lần này luôn chứa đủ kết quả cũ

    return Ctx(cfg=cfg, finder=finder, data=data, folds=F, store=store, device=device, audio_dir=audio_dir,
               frames_dir=frames_dir)


def _attach_text(cfg: TrainingConfig, finder: Finder, data: Dataset, audio_dir: str, device: str) -> None:
    from model.features.asr import attach_transcripts, run_asr
    from model.features.ocr import attach_ocr, run_ocr
    from model.features.text import add_text_columns

    if cfg.copy_cache_to_work:
        copy_cache_to_work(cfg)
        finder.refresh()
    if cfg.compute_features and cfg.run_asr:
        run_asr(data.vids, finder, cfg.input_root, audio_dir, cfg.work_dir, cfg.asr_model, device)
    data.df = attach_transcripts(data.df, finder, cfg.input_root, cfg.asr_model, cfg.work_dir)
    if cfg.compute_features and cfg.run_ocr and data.has_frames:
        run_ocr(data.vids, data.frame_paths, data.media_type, finder, cfg.work_dir, cfg.n_frames, cfg.ocr_frames,
                device)
    data.df = attach_ocr(data.df, finder)
    data.df = add_text_columns(data.df, cfg.max_transcript_words)
    finder.refresh()
