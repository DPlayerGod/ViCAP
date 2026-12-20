"""Kiến trúc mô hình (cell 22, 25, 41, 55 của notebook).

Giữ nguyên thứ tự tạo lớp như notebook: khởi tạo ngẫu nhiên phụ thuộc thứ tự này, đổi thì kết quả train lại khác.
P1 = ``TwoTower(fuse="concat", proj_layers=1)`` + InfoNCE λ=0,1 (``vicap.model.kltn_model`` nạp lại checkpoint).
"""

from __future__ import annotations

import torch
import torch.nn as nn


def split_out(o):
    """Model trả ``logits`` hoặc ``(logits, extra)`` → luôn ``(logits, extra)``."""
    return o if isinstance(o, tuple) else (o, {})


class MLPHead(nn.Module):
    """concat → 256 → ReLU → Dropout → logits (F6, baseline A)."""

    def __init__(self, dims, n_labels, hidden=256, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(sum(dims), hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, n_labels))

    def forward(self, *xs):
        return self.net(torch.cat(xs, dim=1))


class MLPDepth(nn.Module):
    """concat → n_hidden lớp ẩn → nhãn. ``n_hidden=1, hidden=256`` giống hệt MLPHead (F6)."""

    def __init__(self, dims, n_labels, n_hidden=1, hidden=256, dropout=0.2):
        super().__init__()
        layers, d = [], sum(dims)
        for _ in range(n_hidden):
            layers += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout)]
            d = hidden
        layers += [nn.Linear(d, n_labels)]
        self.net = nn.Sequential(*layers)

    def forward(self, *xs):
        return self.net(torch.cat(xs, dim=1))


class FusionHead(nn.Module):
    """Kiểu MTikGuard (F7): chiếu từng modality → ghép → 2 lớp có LayerNorm → logits."""

    def __init__(self, dims, n_labels, d=256, d2=128, dropout=0.2):
        super().__init__()
        self.proj = nn.ModuleList([nn.Sequential(nn.Linear(k, d), nn.ReLU(), nn.Dropout(dropout)) for k in dims])
        self.fuse = nn.Sequential(nn.Linear(d * len(dims), d), nn.LayerNorm(d), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(d, d2), nn.LayerNorm(d2), nn.ReLU(), nn.Dropout(dropout))
        self.cls = nn.Linear(d2, n_labels)

    def forward(self, *xs):
        return self.cls(self.fuse(torch.cat([f(x) for f, x in zip(self.proj, xs, strict=True)], dim=1)))


class TwoTower(nn.Module):
    """Chiếu text, hình về chung d chiều.

    - ``fuse='concat'``: [zt; zv] → head.
    - ``fuse='gate'``: a = softmax(g([zt; zv])), 1 trọng số / modality / video, h = a_t·zt + a_v·zv.
    - ``fuse='gmu'``: z = σ(W[zt; zv]), cổng theo **từng chiều** (Gated Multimodal Unit, Arevalo et al. 2017).
    - ``aux=True``: thêm head riêng cho text và hình (chống modality bị bỏ đói / gate collapse).

    Trả thêm ``zt``, ``zv`` (alignment loss) và ``gate`` (phân tích).
    """

    def __init__(self, dims, n_labels, d=256, hidden=256, dropout=0.2, fuse="concat", proj_layers=2, aux=False):
        super().__init__()
        if len(dims) != 2:
            raise ValueError("TwoTower nhận đúng 2 modality [text, hình]")

        def mk(k):  # proj_layers=1: chiếu tuyến tính (kiểu CLIP); 2: 1 lớp ẩn; 3: 2 lớp ẩn
            layers = [nn.Linear(k, d)]
            for _ in range(proj_layers - 1):
                layers += [nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d)]
            return nn.Sequential(*layers)

        self.pt, self.pv = mk(dims[0]), mk(dims[1])
        self.nt, self.nv = nn.LayerNorm(d), nn.LayerNorm(d)  # cùng thang trước khi trộn
        self.fuse = fuse
        if fuse == "gate":
            self.gate = nn.Sequential(nn.Linear(2 * d, 64), nn.ReLU(), nn.Linear(64, 2))
        elif fuse == "gmu":
            self.gate = nn.Linear(2 * d, d)
        din = d if fuse in ("gate", "gmu") else 2 * d
        self.head = nn.Sequential(nn.Linear(din, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_labels))
        self.aux = aux
        if aux:  # tạo sau head: không đổi khởi tạo của cấu hình cũ
            self.aux_t, self.aux_v = nn.Linear(d, n_labels), nn.Linear(d, n_labels)

    def forward(self, xt, xv):
        zt, zv = self.pt(xt), self.pv(xv)
        ht, hv = self.nt(zt), self.nv(zv)
        ex = {"zt": zt, "zv": zv}
        if self.fuse == "gate":
            a = torch.softmax(self.gate(torch.cat([ht, hv], 1)), 1)
            h = a[:, :1] * ht + a[:, 1:] * hv
            ex["gate"] = a
        elif self.fuse == "gmu":
            z = torch.sigmoid(self.gate(torch.cat([ht, hv], 1)))
            h = z * torch.tanh(ht) + (1 - z) * torch.tanh(hv)
            zm = z.mean(1, keepdim=True)
            ex["gate"] = torch.cat([zm, 1 - zm], 1)  # TB cổng theo chiều = trọng số text
        else:
            h = torch.cat([ht, hv], 1)
        if self.aux:
            ex["aux_t"], ex["aux_v"] = self.aux_t(ht), self.aux_v(hv)
        return self.head(h), ex


class AttnFusion(nn.Module):
    """Kiểu attention của MTikGuard: mỗi modality thành 1 token (Linear+ReLU+Dropout) + embedding modality,
    Transformer encoder (self-attention giữa các modality), mean-pool → head."""

    def __init__(self, dims, n_labels, d=256, heads=4, layers=1, hidden=256, dropout=0.2):
        super().__init__()
        self.proj = nn.ModuleList([nn.Sequential(nn.Linear(k, d), nn.ReLU(), nn.Dropout(dropout)) for k in dims])
        self.mod_emb = nn.Parameter(torch.randn(len(dims), d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=dropout, batch_first=True,
                                           norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, n_labels))

    def forward(self, *xs):
        tok = torch.stack([p(x) for p, x in zip(self.proj, xs, strict=True)], 1) + self.mod_emb
        return self.head(self.enc(tok).mean(1))


class TokenPool(nn.Module):
    """Gộp (B, T, D) → (B, heads·D). Token / frame padding (vector 0) bị che.

    - ``mode='attn'``: attention cộng kiểu HAN (Yang et al., 2016): u = tanh(W·LN(h) + b), a = softmax(v·u),
      z = Σ a·LN(h).
    - ``mode='mean'``: TB các token thật sau cùng LayerNorm (đối chứng).
    """

    def __init__(self, d, mode="attn", heads=1, d_att=128, dropout=0.1):
        super().__init__()
        self.ln, self.mode = nn.LayerNorm(d), mode
        if mode == "attn":
            self.score = nn.Sequential(nn.Linear(d, d_att), nn.Tanh(), nn.Linear(d_att, heads, bias=False))
            self.drop = nn.Dropout(dropout)
        self.out_dim = d * (heads if mode == "attn" else 1)

    def forward(self, x):
        mask = x.abs().sum(-1) > 0  # (B, T)
        h = self.ln(x)
        if self.mode == "mean":
            a = mask.float() / mask.sum(1, keepdim=True).clamp(min=1)
            return (a.unsqueeze(-1) * h).sum(1), a
        s = self.score(h).masked_fill(~mask.unsqueeze(-1), -1e4)  # (B, T, heads)
        a = torch.softmax(s, 1) * mask.unsqueeze(-1)  # video không có token nào -> 0
        z = torch.einsum("bth,btd->bhd", self.drop(a), h).reshape(len(x), -1)
        return z, a.mean(-1)


class PooledNet(nn.Module):
    """Gộp các modality 3D bằng TokenPool, ghép theo vai (text | hình) rồi đưa vào model 2D (TwoTower, MLPHead…).
    Trả thêm trọng số attention ``ex['attn<k>']`` (k = vị trí modality) để giải thích."""

    def __init__(self, dims, n_labels, roles, is3d, inner, pool="attn", heads=1):
        super().__init__()
        self.roles, self.is3d = roles, is3d
        self.pools = nn.ModuleList([TokenPool(d, pool, heads) if b else nn.Identity()
                                    for d, b in zip(dims, is3d, strict=True)])
        out = [p.out_dim if b else d for p, d, b in zip(self.pools, dims, is3d, strict=True)]
        self.groups = [[k for k, r in enumerate(roles) if r == g] for g in dict.fromkeys(roles)]
        self.inner = inner([sum(out[k] for k in g) for g in self.groups], n_labels)

    def forward(self, *xs):
        zs, ex = [], {}
        for k, (p, x, b) in enumerate(zip(self.pools, xs, self.is3d, strict=True)):
            if b:
                x, ex[f"attn{k}"] = p(x)
            zs.append(x)
        logits, ex_in = split_out(self.inner(*[torch.cat([zs[k] for k in g], 1) for g in self.groups]))
        return logits, {**ex_in, **ex}
