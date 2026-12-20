"""Train một cấu hình trên một fold (cell 25 của notebook).

Spec là ``dict``:

| Khoá | Ý nghĩa |
|---|---|
| ``mods`` | tên đặc trưng (``"TXT"``, ``"VIS"``, … xem ``model.features.build``) hoặc mảng numpy |
| ``roles`` | vai từng modality: ``"t"`` (text) / ``"v"`` (hình), dùng cho modality dropout và thiếu modality |
| ``build`` | ``build(dims, n_labels) -> nn.Module`` |
| ``norm`` | ``none`` / ``scale`` (cùng RMS / chiều) / ``zscore``; thống kê chỉ lấy từ train của fold |
| ``align`` | λ của InfoNCE (cần model trả ``zt``, ``zv``); ``align_mask="creator"`` bỏ cặp âm cùng creator |
| ``moddrop`` | xác suất bỏ 1 modality / mẫu (mỗi bên p/2), thay bằng mean train |
| ``aux`` | β của head đơn modality (``TwoTower(aux=True)``) |
| ``loss`` / ``gamma`` / ``beta`` | xem ``model.losses.make_crit`` |
| ``sampler`` | oversample video có nhãn hiếm: w = max_j (1/freq_j)^0,5 |
| ``late`` | ``(spec_text, spec_hình)``: late fusion, trọng số w tune trên val |

**Không đổi thứ tự các lệnh** trong ``fit_predict`` (seed → model → optimizer → generator → randperm / rand): kết
quả cùng seed, cùng thiết bị lặp lại được và khớp ``ablation_out.pkl`` của notebook.
"""

from __future__ import annotations

import copy
import random
from typing import TYPE_CHECKING

import numpy as np
import torch

from model.losses import info_nce, make_crit
from model.metrics import GRID, decide, logit, macro, sig, tune_global
from model.nets import split_out

if TYPE_CHECKING:
    from model.context import Ctx

ANALYSIS_KEYS = ("Lv", "Lt", "Lt_noT", "Lt_noV")


def set_seed(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def resolve_mods(ctx: Ctx, spec: dict) -> list[np.ndarray]:
    return [ctx.feat.get(m) if isinstance(m, str) else m for m in spec["mods"]]


def prep(ctx: Ctx, spec: dict, tr: np.ndarray) -> list[np.ndarray]:
    """Chuẩn hoá từng modality, thống kê chỉ lấy từ train của fold."""
    out = []
    for X in resolve_mods(ctx, spec):
        if X.ndim == 3:  # token / frame (mục 9): giữ nguyên, LayerNorm trong TokenPool lo thang đo
            out.append(X)
            continue
        X = X.astype(np.float32)
        nm = spec.get("norm", "none")
        if nm == "zscore":
            X = (X - X[tr].mean(0)) / (X[tr].std(0) + 1e-6)
        elif nm == "scale":  # cùng RMS / chiều = 1 cho mọi modality, giữ nguyên hình học (khác z-score)
            X = X / (np.linalg.norm(X[tr], axis=1).mean() / np.sqrt(X.shape[1]))
        out.append(X.astype(np.float32))
    return out


@torch.no_grad()
def infer(model, Xg, fill, roles, rows, drop=None):
    """``drop='text'`` / ``'vision'``: thay modality đó bằng mean train (mô phỏng thiếu modality)."""
    model.eval()
    xs = [X[rows] for X in Xg]
    for k, r in enumerate(roles):
        if (drop == "text" and r == "t") or (drop == "vision" and r == "v"):
            xs[k] = fill[k].expand(len(rows), *fill[k].shape[1:])
    logits, ex = split_out(model(*xs))
    return logits.float().cpu().numpy(), {k: v.float().cpu().numpy() for k, v in ex.items()}


def fit_predict(ctx: Ctx, spec: dict, sp: dict, seed: int, keep_extra: bool = False, return_model: bool = False):
    if "late" in spec:
        return late_fit_predict(ctx, spec, sp, seed)
    cfg, dev, Y, L = ctx.cfg, ctx.device, ctx.data.Y, ctx.data.L
    set_seed(seed)
    tr, va, te = sp["train"], sp["val"], sp["test"]
    Xs = prep(ctx, spec, tr)
    roles = spec["roles"]
    Xg = [torch.tensor(X, device=dev).float() for X in Xs]
    fill = [X[tr].mean(0, keepdim=True) for X in Xg]
    Ytr = torch.tensor(Y[tr], device=dev)
    model = spec["build"]([X.shape[-1] for X in Xs], L).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=spec.get("lr", 1e-3), weight_decay=1e-4)
    crit = make_crit(spec, Y[tr], dev)
    lam, pdrop, beta = spec.get("align", 0.0), spec.get("moddrop", 0.0), spec.get("aux", 0.0)
    g = torch.Generator().manual_seed(seed)
    tr_t = torch.tensor(tr, device=dev)
    w_s = None
    if spec.get("sampler"):
        w_s = torch.tensor((Y[tr] * (1.0 / np.clip(Y[tr].sum(0), 1, None)) ** 0.5).max(1), dtype=torch.double)
    B = cfg.batch

    best, state, bad = -1.0, None, 0
    for _ in range(cfg.epochs):
        model.train()
        perm = (torch.multinomial(w_s, len(tr), replacement=True, generator=g) if w_s is not None
                else torch.randperm(len(tr), generator=g)).to(dev)
        n_b = len(tr) // B if lam > 0 else -(-len(tr) // B)  # alignment: bỏ batch lẻ cuối
        for b in range(n_b):
            bi = perm[b * B:(b + 1) * B]
            rows = tr_t[bi]
            xb = [X[rows] for X in Xg]
            yb = Ytr[bi]
            keep = torch.ones(len(bi), dtype=torch.bool, device=dev)
            if pdrop > 0:
                r = torch.rand(len(bi), generator=g).to(dev)
                dt, dv = r < pdrop / 2, (r >= pdrop / 2) & (r < pdrop)
                for k, role in enumerate(roles):
                    m_ = (dt if role == "t" else dv).view(-1, *[1] * (xb[k].dim() - 1))
                    xb[k] = torch.where(m_, fill[k], xb[k])
                keep = ~(dt | dv)
            logits, ex = split_out(model(*xb))
            loss = crit(logits, yb)
            if lam > 0 and keep.sum() > 1:
                grp = ctx.creator_t[rows][keep] if spec.get("align_mask") == "creator" else None
                loss = loss + lam * info_nce(ex["zt"][keep], ex["zv"][keep], tau=cfg.tau, grp=grp)
            if beta > 0:
                loss = loss + beta * 0.5 * (crit(ex["aux_t"], yb) + crit(ex["aux_v"], yb))
            opt.zero_grad()
            loss.backward()
            opt.step()
        f = macro(Y[va], decide(sig(infer(model, Xg, fill, roles, va)[0]), cfg.threshold_v1))
        if f > best:
            best, state, bad = f, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(state)
    Lt, ex = infer(model, Xg, fill, roles, te)
    out = {"Lv": infer(model, Xg, fill, roles, va)[0], "Lt": Lt,
           "Lt_noT": infer(model, Xg, fill, roles, te, "text")[0],
           "Lt_noV": infer(model, Xg, fill, roles, te, "vision")[0]}
    if keep_extra:
        out["ex_te"] = ex
    if return_model:
        out["model"], out["Xs"] = model, Xs
    return out


def late_fit_predict(ctx: Ctx, spec: dict, sp: dict, seed: int):
    """Late fusion: model text và model hình train riêng, P = w·P_text + (1−w)·P_hình, w tune trên val."""
    a, b = fit_predict(ctx, spec["late"][0], sp, seed), fit_predict(ctx, spec["late"][1], sp, seed)
    Yv = ctx.data.Y[sp["val"]]

    def mix(k, w):
        return w * sig(a[k]) + (1 - w) * sig(b[k])

    w = spec.get("w")
    if w is None:
        grid = np.round(np.arange(0, 1.01, 0.1), 1)
        w = grid[int(np.argmax([macro(Yv, decide(mix("Lv", w_), tune_global(Yv, mix("Lv", w_), GRID), True))
                                for w_ in grid]))]
    out = {k: logit(mix(k, w)) for k in ANALYSIS_KEYS}
    out["ex_te"] = {"w": np.array([w])}
    return out
