"""Encoder thay thế cho P1 (cell 64 của notebook, mục 17.3): ViSoBERT, mE5-base, BGE-M3, CLIP-B/16."""

from __future__ import annotations

import numpy as np
from loguru import logger

ENC_MODELS = {"clip": "openai/clip-vit-base-patch16", "visobert": "uitnlp/visobert",
              "me5": "intfloat/multilingual-e5-base", "bgem3": "BAAI/bge-m3"}


def hf_text(name: str, device: str, fp16: bool = False):
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name).to(device).eval()
    if fp16 and device == "cuda":
        model = model.half()
    return tok, model


def _pool(h, mask, pooling: str):
    h = h.float()
    if pooling == "cls":
        return h[:, 0]
    m = mask.unsqueeze(-1).float()
    return (h * m).sum(1) / m.sum(1).clamp(min=1e-9)


def enc_short(tok, model, texts: list[str], device: str, max_length: int = 256, prefix: str = "",
              pooling: str = "mean", batch_size: int = 32) -> np.ndarray:
    """Một vector / văn bản, cắt ở ``max_length`` (caption + hashtag)."""
    import torch
    from tqdm.auto import tqdm

    feats = []
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc="enc"):
            x = tok([prefix + t for t in texts[i:i + batch_size]], padding=True, truncation=True,
                    max_length=max_length, return_tensors="pt").to(device)
            h = model(input_ids=x["input_ids"], attention_mask=x["attention_mask"]).last_hidden_state
            feats.append(_pool(h, x["attention_mask"], pooling).cpu().numpy())
    return np.concatenate(feats).astype(np.float32)


def enc_chunked(tok, model, texts: list[str], device: str, max_length: int = 256, prefix: str = "",
                pooling: str = "mean", batch_size: int = 32) -> np.ndarray:
    """Như ``encode_chunked`` của PhoBERT: chia đoạn, pool từng đoạn rồi TB các đoạn; văn bản rỗng -> vector 0."""
    import torch
    from tqdm.auto import tqdm

    pre = tok(prefix, add_special_tokens=False)["input_ids"] if prefix else []
    room = max_length - 2 - len(pre)
    chunks, owner = [], []
    for i, t in enumerate(texts):
        if not str(t).strip():
            continue
        ids_ = tok(str(t), add_special_tokens=False, truncation=False)["input_ids"]
        for s in range(0, len(ids_), room):
            chunks.append([tok.cls_token_id, *pre, *ids_[s:s + room], tok.sep_token_id])
            owner.append(i)
    res = np.zeros((len(texts), model.config.hidden_size), np.float32)
    cnt = np.zeros(len(texts))
    order = np.argsort([len(c) for c in chunks])  # gom đoạn cùng độ dài cho nhanh
    with torch.no_grad():
        for j in tqdm(range(0, len(order), batch_size), desc="enc chunked"):
            sel = order[j:j + batch_size]
            b = [chunks[k] for k in sel]
            w = max(map(len, b))
            x = torch.full((len(b), w), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(b), w), dtype=torch.long)
            for r, c in enumerate(b):
                x[r, :len(c)], att[r, :len(c)] = torch.tensor(c), 1
            x, att = x.to(device), att.to(device)
            v = _pool(model(input_ids=x, attention_mask=att).last_hidden_state, att, pooling).cpu().numpy()
            for k, vec in zip(sel, v, strict=True):
                res[owner[k]] += vec
                cnt[owner[k]] += 1
    res[cnt > 0] /= cnt[cnt > 0, None]
    return res


def enc_long(tok, model, texts: list[str], device: str, max_length: int = 8192, token_budget: int = 16384,
             normalize: bool = True) -> np.ndarray:
    """BGE-M3 dense: CLS, chuẩn hoá L2, nhận nguyên văn tới ``max_length`` token. Batch theo tổng số token."""
    import torch
    import torch.nn.functional as Fnn
    from tqdm.auto import tqdm

    res = np.zeros((len(texts), model.config.hidden_size), np.float32)
    idx = [i for i, t in enumerate(texts) if str(t).strip()]
    lens = {i: len(tok(str(texts[i]), truncation=True, max_length=max_length)["input_ids"]) for i in idx}
    idx.sort(key=lambda i: lens[i])
    batches, cur = [], []
    for i in idx:
        if cur and lens[i] * (len(cur) + 1) > token_budget:
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    with torch.no_grad():
        for sel in tqdm(batches, desc="enc long"):
            x = tok([str(texts[i]) for i in sel], padding=True, truncation=True, max_length=max_length,
                    return_tensors="pt").to(device)
            v = model(input_ids=x["input_ids"], attention_mask=x["attention_mask"]).last_hidden_state[:, 0].float()
            if normalize:
                v = Fnn.normalize(v, dim=-1)
            res[sel] = v.cpu().numpy()
    logger.info("BGE-M3: văn bản dài nhất {} token (cắt ở {})", max(lens.values(), default=0), max_length)
    return res
