"""Tập đặc trưng của dataset huấn luyện, nạp lười theo tên (thay các biến ``T_*`` / ``V_*`` của notebook).

``Features.get("TXT")`` đọc cache nếu có, không thì tính (cần GPU + tải model) rồi lưu. Spec của các cấu hình chỉ ghi
**tên** đặc trưng, nên dựng bảng từ kết quả đã lưu không phải nạp embedding nào.

| Tên | Notebook | Nội dung | Kích thước |
|---|---|---|---|
| ``T_cap`` | ``T_cap`` | PhoBERT, TB token caption + hashtag | (n, 768) |
| ``T_asr`` | ``T_asr`` | PhoBERT chia đoạn, TB các đoạn transcript thô | (n, 768) |
| ``TXT`` | ``T_capasr`` | ``T_cap ⊕ T_asr`` (text của P1) | (n, 1536) |
| ``T_ocr`` | ``T_ocr`` | PhoBERT, chữ OCR (không có chữ = 0) | (n, 768) |
| ``T_all`` | ``T_all`` | PhoBERT một chuỗi caption </s> OCR </s> ASR | (n, 768) |
| ``T_cap_tok`` | ``T_cap_tok`` | PhoBERT từng token caption (padding = 0) | (n, 128, 768) fp16 |
| ``VIS`` | ``V_frames`` | SigLIP2, TB 8 ảnh (hình của P1) | (n, 768) |
| ``V_frames_seq`` | ``V_frames_seq`` | SigLIP2 từng ảnh (thiếu = 0) | (n, 8, 768) fp16 |
| ``V_thumb`` | ``V_thumb`` | SigLIP2 ảnh bìa | (n, 768) |
| ``V_tsf`` | ``V_tsf`` | TimeSformer K400 frozen, CLS | (n, 768) |
| ``T_caponly`` / ``T_hash`` / ``TXT_NH`` | cell 55 | caption bỏ hashtag / chỉ hashtag / ``T_caponly ⊕ T_asr`` | |
| ``V_clip``, ``T_visobert``, ``T_me5``, ``T_bgem3``, ``T_asrclean`` | cell 64 | encoder thay thế (mục 17.3) | |
"""

from __future__ import annotations

import gc
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
from loguru import logger

from model.features.cache import EmbCache, FeatureUnavailable
from model.features.text import asr_tag, build_text_all, clean_transcript

if TYPE_CHECKING:
    from model.context import Ctx

DESCRIPTIONS = {
    "TXT": "text = PhoBERT(caption+hashtag) ⊕ PhoBERT chunked(ASR)  [1536]",
    "TXT_NH": "text = PhoBERT(caption bỏ #hashtag) ⊕ PhoBERT chunked(ASR)  [1536]",
    "VIS": "vision = SigLIP2 mean 8 ảnh (thumbnail + 7 frame)  [768]",
}


class Features:
    def __init__(self, ctx: Ctx):
        self.ctx = ctx
        cfg = ctx.cfg
        self.cache = EmbCache(ctx.finder, cfg.work_dir, ctx.data.vids, cfg.cache_tag, cfg.compute_features)
        self._mem: dict[str, np.ndarray] = {}
        self._models: dict[str, Any] = {}
        self._makers: dict[str, Callable[[], np.ndarray]] = {
            "T_cap": self._t_cap, "T_asr": self._t_asr, "TXT": self._txt, "T_ocr": self._t_ocr,
            "T_all": self._t_all, "T_cap_tok": self._t_cap_tok, "VIS": self._vis,
            "V_frames_seq": self._v_seq, "V_thumb": self._v_thumb, "V_tsf": self._v_tsf,
            "T_caponly": self._t_caponly, "T_hash": self._t_hash, "TXT_NH": self._txt_nh,
            "V_clip": self._v_clip, "T_visobert": self._t_visobert, "T_me5": self._t_me5,
            "T_bgem3": self._t_bgem3, "T_asrclean": self._t_asrclean,
        }

    # ── API ──
    def get(self, name: str) -> np.ndarray:
        if name not in self._mem:
            if name not in self._makers:
                raise KeyError(f"đặc trưng không có: {name} (có: {sorted(self._makers)})")
            self._mem[name] = self._makers[name]()
        return self._mem[name]

    def has(self, name: str) -> bool:
        try:
            self.get(name)
            return True
        except (FeatureUnavailable, FileNotFoundError, ImportError, OSError) as e:
            logger.info("đặc trưng {} không dùng được: {}", name, e)
            return False

    def describe(self, name: str) -> str:
        return DESCRIPTIONS.get(name, name)

    def release_models(self) -> None:
        self._models.clear()
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    # ── helpers ──
    @property
    def df(self):
        return self.ctx.data.df

    @property
    def device(self) -> str:
        return self.ctx.device

    def _phobert(self):
        if "phobert" not in self._models:
            from vicap.features.text import PhoBert

            self._models["phobert"] = PhoBert(self.ctx.cfg.text_model, self.device)
        return self._models["phobert"]

    def _hf(self, key: str, fp16: bool = False):
        from model.features.encoders_alt import ENC_MODELS, hf_text

        if key not in self._models:
            self._models[key] = hf_text(ENC_MODELS[key], self.device, fp16=fp16)
        return self._models[key]

    def _need_frames(self) -> None:
        if not self.ctx.data.has_frames:
            raise FeatureUnavailable("không có frame (frames_dir) để tính đặc trưng hình")

    # ── text ──
    def _t_cap(self):
        caps = self.df["caption_hashtag"]
        return self.cache.get("text_caphash", lambda: self._phobert().encode_texts(caps.tolist()), content=caps)

    def _t_asr(self):
        tr = self.df["transcript_raw"]
        return self.cache.get(f"text_asr_chunked_{asr_tag(self.ctx.cfg.asr_model)}",
                              lambda: self._phobert().encode_chunked(tr.tolist()), content=tr)

    def _txt(self):
        return np.hstack([self.get("T_cap"), self.get("T_asr")])

    def _t_ocr(self):
        ocr = self.df["ocr_text"]
        has = (ocr.str.strip() != "").values
        return self.cache.get("text_ocr", lambda: self._phobert().encode_texts(ocr.tolist()) * has[:, None],
                              content=ocr)  # video không có chữ -> vector 0

    def _t_all(self):
        if "text_all" not in self.df.columns:
            self.df["text_all"] = self.df.apply(build_text_all, axis=1)
        ta = self.df["text_all"]
        return self.cache.get(f"text_all_{asr_tag(self.ctx.cfg.asr_model)}",
                              lambda: self._phobert().encode_texts(ta.tolist(), presegmented=True), content=ta)

    def _t_cap_tok(self):
        n = self.ctx.cfg.tok_max_len
        caps = self.df["caption_hashtag"]
        X = self.cache.get(f"text_caphash_tok{n}", lambda: self._phobert().encode_tokens(caps.tolist(), n),
                           content=caps, dtype=np.float16)
        # kiểm tra: TB token thật phải trùng T_cap (cùng model, cùng mean pooling), trừ caption bị cắt
        T_cap = self.get("T_cap")
        m = np.abs(X).sum(-1) > 0
        mean = X.astype(np.float32).sum(1) / np.clip(m.sum(1, keepdims=True), 1, None)
        cos = (mean * T_cap).sum(1) / (np.linalg.norm(mean, axis=1) * np.linalg.norm(T_cap, axis=1) + 1e-9)
        ok = (m.sum(1) < n) & (m.sum(1) > 0)
        if ok.any() and cos[ok].min() <= 0.99:
            raise ValueError("cache token lệch T_cap -> kiểm tra encode_tokens / cache cũ")
        return X

    def _t_caponly(self):
        c = self.df["caption_only"]
        return self.cache.get("text_caponly", lambda: self._phobert().encode_texts(c.tolist()), content=c)

    def _t_hash(self):
        h = self.df["hashtag_only"]
        return self.cache.get("text_hashonly", lambda: self._phobert().encode_texts(h.tolist()), content=h)

    def _txt_nh(self):
        return np.hstack([self.get("T_caponly"), self.get("T_asr")])

    # ── hình ──
    def _vis(self):
        from model.features.vision import siglip_mean

        fp = self.ctx.data.frame_paths

        def fn():
            self._need_frames()
            return siglip_mean(fp, self.ctx.cfg.vision_model, self.device)

        return self.cache.get(f"siglip_frames{self.ctx.cfg.n_frames}", fn)

    def _v_seq(self):
        from model.features.vision import siglip_frames

        fp = self.ctx.data.frame_paths

        def fn():
            self._need_frames()
            return siglip_frames(fp, self.ctx.cfg.vision_model, self.device)

        X = self.cache.get(f"siglip_frames{self.ctx.cfg.n_frames}_seq", fn, dtype=np.float16)
        V = self.get("VIS")
        m = np.abs(X).sum(-1) > 0
        mean = X.astype(np.float32).sum(1) / np.clip(m.sum(1, keepdims=True), 1, None)
        has = m.any(1)
        if has.any():
            cos = (mean * V).sum(1)[has] / (np.linalg.norm(mean, axis=1) * np.linalg.norm(V, axis=1) + 1e-9)[has]
            if cos.min() <= 0.99:
                raise ValueError("cache frame lệch VIS -> kiểm tra siglip_frames / cache cũ")
        return X

    def _v_thumb(self):
        from model.features.vision import siglip_mean

        thumbs = [[p] for p in self.df["thumbnail_path"]]
        return self.cache.get("siglip_thumb", lambda: siglip_mean(thumbs, self.ctx.cfg.vision_model, self.device))

    def _v_tsf(self):
        if not self.ctx.cfg.run_extra:
            raise FeatureUnavailable("run_extra=False: bỏ TimeSformer")
        from model.features.vision import timesformer_encode

        fp = self.ctx.data.frame_paths

        def fn():
            self._need_frames()
            return timesformer_encode(fp, self.ctx.cfg.tsf_model, self.device)

        return self.cache.get("timesformer_k400", fn)

    # ── encoder thay thế (mục 17.3) ──
    def _v_clip(self):
        from model.features.encoders_alt import ENC_MODELS
        from model.features.vision import siglip_mean

        fp = self.ctx.data.frame_paths
        content = ["|".join(os.path.basename(p) if p else "" for p in ps) for ps in fp]

        def fn():
            self._need_frames()
            return siglip_mean(fp, ENC_MODELS["clip"], self.device)

        return self.cache.get("img_clip_b16_frames8", fn, content=content)

    def _short_chunked(self, key: str, prefix: str):
        from model.features.encoders_alt import enc_chunked, enc_short

        caps, asrs = self.df["caption_hashtag"].tolist(), self.df["transcript_raw"].tolist()
        Tc = self.cache.get(f"text_{key}_cap", lambda: enc_short(*self._hf(key), caps, self.device, prefix=prefix),
                            content=caps)
        Ta = self.cache.get(f"text_{key}_asr_chunked",
                            lambda: enc_chunked(*self._hf(key), asrs, self.device, prefix=prefix), content=asrs)
        return np.hstack([Tc, Ta])

    def _t_visobert(self):
        return self._short_chunked("visobert", "")

    def _t_me5(self):
        return self._short_chunked("me5", "passage: ")

    def _t_bgem3(self):
        from model.features.encoders_alt import enc_long

        caps, asrs = self.df["caption_hashtag"].tolist(), self.df["transcript_raw"].tolist()
        Tc = self.cache.get("text_bgem3_cap",
                            lambda: enc_long(*self._hf("bgem3", fp16=True), caps, self.device, max_length=512),
                            content=caps)
        Ta = self.cache.get("text_bgem3_asr_full", lambda: enc_long(*self._hf("bgem3", fp16=True), asrs, self.device),
                            content=asrs)
        return np.hstack([Tc, Ta])

    def _t_asrclean(self):
        clean_full = self.df["transcript_raw"].apply(lambda t: clean_transcript(t, max_words=10 ** 9)).tolist()
        Ta = self.cache.get("text_asr_clean_chunked", lambda: self._phobert().encode_chunked(clean_full),
                            content=clean_full)
        return np.hstack([self.get("T_cap"), Ta])
