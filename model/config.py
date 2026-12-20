"""Cấu hình của ``model``: thay khối CONFIG ở cell 3, 24, 57, 61, 67 của mainnotebook.

Giá trị mặc định đúng như notebook đã chạy ra kết quả của luận văn. Đổi bằng file YAML (``configs/model/*.yaml``)
hoặc ``--set khoá=giá_trị`` trên dòng lệnh. Đường dẫn tương đối tính từ thư mục đang đứng (gốc repo).
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

P1_NAME = "P1 chiếu tuyến tính, λ=0.1"  # mô hình cuối của luận văn (tốt nhất CV theo creator)
BASE_NAME = "A concat thô (F6)"  # baseline so sánh


@dataclass
class TrainingConfig:
    # ── Đường dẫn ──
    input_root: str = "data/model/input"  # dữ liệu gốc (Kaggle: /kaggle/input); tìm cache đệ quy trong này
    dataset_dir: str = ""  # thư mục có dataset.csv + label_list.json; "" = tự dò dưới input_root
    audio_dir: str = ""  # audio_index.csv + *.mp3; "" = tự dò
    frames_dir: str = ""  # frames_manifest.csv + {video_id}_{k}.jpg; "" = tự dò
    cache_dirs: list[str] = field(default_factory=lambda: ["data/model/cache"])  # output các lần chạy trước
    work_dir: str = "data/model/runs/latest"  # output lần này; ưu tiên cao nhất khi tìm cache
    copy_cache_to_work: bool = False  # Kaggle: chép cache (npz, transcript, OCR) từ input sang output lần này

    # ── Đặc trưng (mục 2) ──
    asr_model: str = "vinai/PhoWhisper-medium"
    text_model: str = "vinai/phobert-base"
    vision_model: str = "google/siglip2-base-patch16-224"
    tsf_model: str = "facebook/timesformer-base-finetuned-k400"
    n_frames: int = 8
    ocr_frames: list[int] = field(default_factory=lambda: [0, 2, 6])  # thumbnail + frame 25% / 75%
    max_transcript_words: int = 180
    cache_tag: str = "v2a"  # đổi khi sửa bộ lọc text để bỏ cache embedding cũ
    tok_max_len: int = 128  # số token caption giữ cho attention pooling
    compute_features: bool = True  # False: chỉ dùng cache, thiếu thì báo lỗi (không tải model)
    run_asr: bool = True
    run_ocr: bool = True
    run_extra: bool = True  # TimeSformer (ablation nguồn, encoder)

    # ── Giao thức CV (mục 4) ──
    n_folds: int = 5
    schemes: list[str] = field(default_factory=lambda: ["video", "creator"])
    seed: int = 42
    seeds: list[int] = field(default_factory=lambda: [42, 43, 44])
    folds_file: str = "cv_folds_bal.json"
    fold_tries: int = 200
    reuse_ablation: bool = True  # dùng lại ablation_out.pkl tìm thấy nếu cùng fold
    allow_train: bool = True  # False: chỉ dựng bảng từ ablation_out.pkl, cấu hình thiếu thì bỏ qua
    lambdas: list[float] = field(default_factory=lambda: [0.1, 0.3, 1.0])
    tau: float = 0.1
    moddrop_p: float = 0.3
    epochs: int = 60
    patience: int = 8
    batch: int = 64
    threshold_v1: float = 0.4  # ngưỡng early-stop (giao thức v1)
    final: str | None = P1_NAME  # None = chọn theo val macro-F1 CV creator
    base: str = BASE_NAME
    profile_exclude: list[str] = field(default_factory=lambda: ["Others"])

    # ── Bật / tắt từng phần ──
    run_attn_pool: bool = True  # mục 9
    attn_token_report: bool = True  # mục 9b: token caption được chú ý nhiều nhất (tải tokenizer PhoBERT)
    run_zeroshot: bool = True  # mục 15 (cần GPU ~6 GB)
    run_r1: bool = True  # mục 17.1
    run_r2: bool = True  # mục 17.2
    run_r3: bool = True  # mục 17.3
    encoders: list[str] = field(default_factory=lambda: ["clip", "visobert", "me5", "bgem3", "asr_clean"])
    b_boot: int = 2000  # số lần bootstrap theo creator
    dup_th: float = 0.97  # cosine SigLIP2 để coi hai video là gần trùng
    n_resample: int = 200  # RQ5: số lần lấy mẫu k video / creator

    # ── Zero-shot Qwen2.5-VL (mục 15) ──
    zs_model: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    zs_4bit: bool = True
    zs_n_frames: int = 4
    zs_max_pixels: int = 448 * 448
    zs_max_videos: int | None = None

    # ── Model cuối (mục 16) ──
    final_deploy: str | None = None  # None = dùng final
    val_frac: float = 0.1

    # ── Phân tích thêm cho luận văn (không có trong notebook) ──
    annotations_xlsx: str = ""  # Kappa: file gán nhãn hai người, mỗi người 3 cột <tiền tố>_1.._3, cột source
    annotator_prefixes: list[str] = field(default_factory=list)  # tiền tố cột của người 1, người 2
    annotations_source: str = "v3"  # đợt gán dùng làm số chính (giá trị cột source)
    rq6_labels: str = ""  # Đợt B: JSON {video_id: {"user", "human": [...], "sys": [...]}}
    rq6_min_support: int = 5

    # ── Thực thi ──
    device: str = "auto"  # auto | cpu | cuda

    def resolved_device(self) -> str:
        if self.device != "auto":
            return self.device
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    @property
    def final_deploy_name(self) -> str | None:
        return self.final_deploy or self.final

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _coerce(field_type: Any, raw: str) -> Any:
    """Chuyển chuỗi của ``--set`` sang đúng kiểu: số, bool, list (JSON hoặc phân tách bằng dấu phẩy), None."""
    text = str(field_type)
    if raw.lower() in ("none", "null"):
        return None
    if "bool" in text:
        return raw.lower() in ("1", "true", "yes", "on")
    if "list" in text:
        if raw.startswith("["):
            return json.loads(raw)
        items = [x.strip() for x in raw.split(",") if x.strip()]
        if "int" in text:
            return [int(x) for x in items]
        if "float" in text:
            return [float(x) for x in items]
        return items
    if "int" in text and "str" not in text:
        return int(raw)
    if "float" in text:
        return float(raw)
    return raw


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> TrainingConfig:
    """Đọc YAML (nếu có) rồi áp ``overrides`` dạng ``khoá=giá_trị``. Khoá lạ thì báo lỗi."""
    data: dict[str, Any] = {}
    if path:
        import yaml

        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    names = {f.name: f for f in dataclasses.fields(TrainingConfig)}
    unknown = sorted(set(data) - set(names))
    if unknown:
        raise ValueError(f"Khoá cấu hình không tồn tại: {unknown}")
    cfg = TrainingConfig(**data)
    for item in overrides or []:
        key, sep, raw = item.partition("=")
        if not sep or key not in names:
            raise ValueError(f"--set cần dạng khoá=giá_trị với khoá hợp lệ, nhận: {item!r}")
        setattr(cfg, key, _coerce(names[key].type, raw))
    return cfg
