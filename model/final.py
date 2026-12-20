"""Model cuối: train trên toàn bộ dữ liệu có nhãn rồi đóng gói ``final_model.pt`` (cell 67 của notebook).

- Val ~``val_frac`` creator (tách theo creator, chia cân bằng như CV) chỉ để dừng sớm.
- Ngưỡng chung chọn trên dự đoán OOF của CV theo creator (mọi video đều do model chưa thấy creator đó dự đoán), không
  chọn trên val nhỏ. Chưa có OOF thì mới chọn trên val.
- Checkpoint cùng định dạng notebook: ``vicap.model.kltn_model.load`` nạp được, phần hệ thống dùng trực tiếp.
- Kiểm tra: xác suất do ``kltn_model`` tính phải khớp xác suất lúc train (sai lệch < 1e-4).
"""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

import numpy as np
from loguru import logger

from model import specs
from model.features.build import DESCRIPTIONS
from model.folds import balanced_creator_folds
from model.metrics import decide, macro, macro_p, sig, tune_global
from model.nets import MLPDepth, MLPHead, TwoTower
from model.store import oof

if TYPE_CHECKING:
    from model.context import Ctx

CKPT = "final_model.pt"


def norm_stats(X: np.ndarray, norm: str, tr: np.ndarray) -> dict:
    X = X.astype(np.float32)
    if norm == "zscore":
        return {"mean": X[tr].mean(0), "std": X[tr].std(0) + 1e-6}
    if norm == "scale":
        return {"div": float(np.linalg.norm(X[tr], axis=1).mean() / np.sqrt(X.shape[1]))}
    return {}


def describe_arch(model, dims: list[int]) -> dict:
    import torch.nn as nn

    if isinstance(model, TwoTower):
        return {"type": "TwoTower", "dims": dims, "d": model.pt[0].out_features, "hidden": model.head[0].out_features,
                "fuse": model.fuse, "proj_layers": (len(model.pt) + 2) // 3, "aux": model.aux}
    if isinstance(model, MLPHead | MLPDepth):
        lins = [m for m in model.net if isinstance(m, nn.Linear)]
        return {"type": "MLP", "dims": dims, "hiddens": [m.out_features for m in lins[:-1]]}
    raise ValueError(f"chưa hỗ trợ đóng gói {type(model).__name__}")


def train_final(ctx: Ctx) -> str:
    import torch

    from model.train import fit_predict
    from vicap.model import kltn_model

    cfg, Y, EL, C, L, labels = ctx.cfg, ctx.data.Y, ctx.data.EL, ctx.data.creator, ctx.data.L, ctx.data.label_list
    name = cfg.final_deploy or specs.resolve_final(ctx)
    reg = specs.registry(ctx)
    if name not in reg:
        raise KeyError(f"không có spec cho {name!r}")
    spec = reg[name]
    if "late" in spec:
        raise ValueError("late fusion chưa hỗ trợ đóng gói")
    if any(m in specs.THREE_D for m in spec["mods"]):
        raise ValueError("chưa hỗ trợ đóng gói cấu hình attention pooling (đầu vào 3D)")

    # val tách theo creator (giống CV theo creator) để dừng sớm phản ánh creator mới
    vi = balanced_creator_folds(Y[EL], C[EL], k=round(1 / cfg.val_frac), n_try=50, seed=cfg.seed)[0]
    i, j = np.where(vi != 0)[0], np.where(vi == 0)[0]
    lost = Y[EL][j].sum(0) / np.maximum(Y[EL].sum(0), 1)
    if (lost > 0.4).any():
        logger.warning("nhãn mất > 40% video sang val: {}",
                       dict(zip(np.array(labels)[lost > 0.4], lost[lost > 0.4].round(2), strict=True)))
    logger.info("Val theo creator: {} video, {} creator (không trùng creator với train)", len(j), len(set(C[EL][j])))
    sp = {"train": EL[i], "val": EL[j], "test": EL[j]}
    o = fit_predict(ctx, spec, sp, cfg.seeds[0], return_model=True)
    model = o["model"].eval()

    if (name, "creator") in ctx.store:
        R, P, _ = oof(ctx, name, "creator")
        th = float(tune_global(Y[R], P)[0])
        logger.info("Ngưỡng chọn trên OOF CV creator: {:.2f} ({} video, {} creator) | macro-F1 OOF tại ngưỡng: {:.3f}",
                    th, len(R), len(set(C[R])), macro(Y[R], decide(P, np.full(L, th), True)))
    else:
        th = float(tune_global(Y[sp["val"]], sig(o["Lv"]))[0])
        logger.warning("Không có OOF CV creator cho {}, ngưỡng chọn trên val: {:.2f}", name, th)

    raw = [ctx.feat.get(m) for m in spec["mods"]]
    norm = spec.get("norm", "none")
    ck = {"name": name, "arch": describe_arch(model, [X.shape[1] for X in raw]),
          "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
          "norm": norm, "stats": [norm_stats(X, norm, sp["train"]) for X in raw], "threshold": th, "labels": labels,
          "inputs": [DESCRIPTIONS.get(m, f"modality {k}") for k, m in enumerate(spec["mods"])],
          "profile_exclude": cfg.profile_exclude, "n_train": len(sp["train"])}
    path = ctx.path(CKPT)
    torch.save(ck, path)
    shutil.copy(kltn_model.__file__, ctx.path("kltn_model.py"))
    ctx.written += [CKPT, "kltn_model.py"]

    m_ = kltn_model.load(path)
    va = sp["val"]
    err = float(np.abs(m_.predict([X[va] for X in raw]) - sig(o["Lv"])).max())
    if err >= 1e-4:
        raise AssertionError(f"kltn_model lệch lúc train: {err:g}")
    logger.info("FINAL_DEPLOY: {} | train {}, val {} | ngưỡng {:.3f} | val macro-F1 {:.3f} | kltn_model khớp ({:.1e})",
                name, len(sp["train"]), len(va), th, macro_p(Y[va], decide(sig(o["Lv"]), np.full(L, th), True)), err)
    return path


def compare_checkpoints(a: str, b: str) -> dict:
    """So hai checkpoint (vd. bản mới với ``models/final_model.pt``): tên, ngưỡng, kiến trúc, độ lệch trọng số."""
    import torch

    A = torch.load(a, map_location="cpu", weights_only=False)
    B = torch.load(b, map_location="cpu", weights_only=False)
    diff = {k: float((A["state_dict"][k].float() - B["state_dict"][k].float()).abs().max())
            for k in A["state_dict"] if k in B["state_dict"] and A["state_dict"][k].shape == B["state_dict"][k].shape}
    return {"name": (A["name"], B["name"]), "threshold": (A["threshold"], B["threshold"]),
            "arch_equal": A["arch"] == B["arch"], "labels_equal": A["labels"] == B["labels"],
            "n_train": (A.get("n_train"), B.get("n_train")), "max_weight_diff": max(diff.values()) if diff else None}


def compare_predictions(ctx: Ctx, a: str, b: str) -> dict:
    """Dự đoán của hai checkpoint (nạp bằng ``kltn_model`` như hệ thống) trên mọi video có nhãn: lệch xác suất và tỉ
    lệ video có cùng tập nhãn (quyết định bằng ``Predictor.decide`` của hệ thống, mỗi checkpoint dùng ngưỡng của nó)."""
    from vicap.model import kltn_model

    spec = specs.registry(ctx)[ctx.cfg.final_deploy or specs.resolve_final(ctx)]
    EL = ctx.data.EL
    X = [ctx.feat.get(m)[EL] for m in spec["mods"]]
    ma, mb = kltn_model.load(a), kltn_model.load(b)
    pa, pb = ma.predict(X), mb.predict(X)
    da, db = [set(x) for x in ma.decide(pa)], [set(x) for x in mb.decide(pb)]
    return {"n_video": len(EL), "prob_max_abs_diff": float(np.abs(pa - pb).max()),
            "prob_mean_abs_diff": float(np.abs(pa - pb).mean()),
            "same_label_set": float(np.mean([x == y for x, y in zip(da, db, strict=True)])),
            "jaccard_mean": float(np.mean([len(x & y) / len(x | y) for x, y in zip(da, db, strict=True)]))}
