"""Hàm loss (cell 25, 63 của notebook).

``make_crit(spec, Ytr, device)`` theo ``spec["loss"]``:

| Giá trị | Loss |
|---|---|
| ``pw`` (mặc định) | BCE + ``pos_weight = (n − pos) / pos`` từng nhãn (train của fold) |
| ``bce`` | BCE không trọng số |
| ``focal`` | focal nhị phân từng nhãn, ``gamma`` (Lin et al. 2017) |
| ``asl`` | Asymmetric Loss (Ridnik et al. 2021) |
| ``cb`` | BCE trọng số class-balanced (Cui et al. 2019), ``beta`` |
| ``zlpr`` | ZLPR / multilabel softmax (Su et al. 2022) |

InfoNCE (``info_nce``) là thành phần căn chỉnh text–hình của P1, cộng thêm với hệ số λ (``spec["align"]``).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn


def pos_weight_from(Yt):
    pos = Yt.sum(0)
    return torch.tensor((len(Yt) - pos) / np.clip(pos, 1, None), dtype=torch.float32)


def info_nce(zt, zv, tau: float = 0.1, grp=None):
    """Contrastive đối xứng: text và hình của cùng video là cặp dương, các video khác trong batch là âm.
    ``grp`` (id creator): bỏ các cặp âm cùng creator, tránh "âm giả" (cùng kênh thường cùng chủ đề)."""
    zt, zv = Fnn.normalize(zt, dim=1), Fnn.normalize(zv, dim=1)
    s = zt @ zv.t() / tau
    if grp is not None:
        same = (grp[:, None] == grp[None, :]) & ~torch.eye(len(grp), dtype=torch.bool, device=grp.device)
        s = s.masked_fill(same, -1e4)
    tgt = torch.arange(len(zt), device=zt.device)
    return 0.5 * (Fnn.cross_entropy(s, tgt) + Fnn.cross_entropy(s.t(), tgt))


def focal_bce(logits, y, gamma: float = 2.0):
    ce = Fnn.binary_cross_entropy_with_logits(logits, y, reduction="none")
    p = torch.sigmoid(logits)
    pt = p * y + (1 - p) * (1 - y)
    return (ce * (1 - pt) ** gamma).mean()


def asl_loss(z, y, gamma_neg: float = 4.0, gamma_pos: float = 0.0, clip: float = 0.05, eps: float = 1e-8):
    """Giảm trọng số nhãn âm dễ, bỏ nhãn âm có p < clip."""
    p = torch.sigmoid(z)
    pm = (p - clip).clamp(min=0) if clip > 0 else p
    lp = y * torch.log(p.clamp(min=eps)) * (1 - p) ** gamma_pos
    ln = (1 - y) * torch.log((1 - pm).clamp(min=eps)) * pm ** gamma_neg
    return -(lp + ln).mean()


def cb_weights(Ytr, device, beta: float = 0.999):
    """Trọng số theo số mẫu hiệu dụng, chuẩn hoá tổng = số nhãn."""
    n = np.clip(Ytr.sum(0), 1, None)
    w = (1 - beta) / (1 - beta ** n)
    return torch.tensor(w / w.sum() * len(w), dtype=torch.float32, device=device)


def zlpr_loss(z, y):
    """Logit nhãn dương > 0 > logit nhãn âm, không cần ngưỡng riêng."""
    s = (1 - 2 * y) * z
    neg, pos = s - y * 1e12, s - (1 - y) * 1e12
    zero = torch.zeros_like(z[:, :1])
    return (torch.logsumexp(torch.cat([neg, zero], 1), 1) + torch.logsumexp(torch.cat([pos, zero], 1), 1)).mean()


def make_crit(spec: dict, Ytr: np.ndarray, device):
    kind = spec.get("loss", "pw")
    if kind == "pw":
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight_from(Ytr).to(device))
    if kind == "bce":
        return nn.BCEWithLogitsLoss()
    if kind == "focal":
        gamma = spec.get("gamma", 2.0)
        return lambda z, y: focal_bce(z, y, gamma)
    if kind == "asl":
        return asl_loss
    if kind == "cb":
        w = cb_weights(Ytr, device, spec.get("beta", 0.999))
        return lambda z, y: (Fnn.binary_cross_entropy_with_logits(z, y, reduction="none") * w).mean()
    if kind == "zlpr":
        return zlpr_loss
    raise ValueError(kind)
