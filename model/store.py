"""Kết quả CV của mọi cấu hình (``ablation_out.pkl``, cell 25 và 61 của notebook).

Định dạng giữ nguyên notebook để dùng lại output Kaggle: ``{"folds_hash": str, "out": {(tên, scheme): {"rows",
"folds"}}}``.

- ``rows``: một dòng / (fold, seed): ``macro`` (nhãn có mặt), ``micro``, ``mAP``, ``val_macro``, ``th``,
  ``macro_noT`` / ``macro_noV`` (thiếu text / hình, điền mean train).
- ``folds``: một phần tử / fold, logit đã **trung bình xác suất 3 seed**: ``Lv``, ``Lt``, ``Lt_noT``, ``Lt_noV``;
  ``ex_te`` = zt / zv / gate / attention của seed đầu.

**Đổi định nghĩa một cấu hình thì phải đổi tên nó**, vì tên là khoá cache. File chỉ được dùng lại khi cùng fold.
"""

from __future__ import annotations

import os
import pickle
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from loguru import logger

from model.metrics import decide, decide_mode, logit, macro_p, score, sig, tune_global
from model.train import ANALYSIS_KEYS, fit_predict

if TYPE_CHECKING:
    from model.context import Ctx

ABL_FILE = "ablation_out.pkl"


class MissingResult(KeyError):
    """Cấu hình chưa có trong ablation_out.pkl và allow_train=False."""


class ResultStore:
    def __init__(self, path: str, folds_hash: str):
        self.path, self.folds_hash = path, folds_hash
        self.out: dict[tuple[str, str], dict] = {}

    def load_from(self, paths: list[str]) -> None:
        for p in paths:
            with open(p, "rb") as f:
                z = pickle.load(f)  # file do chính pipeline này / notebook ghi, không nhận file lạ
            if z.get("folds_hash") == self.folds_hash:
                self.out.update(z["out"])
                logger.info("[cache] {} (cấu hình, scheme) <- {}", len(z["out"]), p)
            else:
                logger.warning("[bỏ qua] {}: fold khác (folds_hash {} ≠ {})", p, z.get("folds_hash"), self.folds_hash)

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump({"folds_hash": self.folds_hash, "out": self.out}, f)
        os.replace(tmp, self.path)

    def __contains__(self, key) -> bool:
        return key in self.out

    def __getitem__(self, key):
        if key not in self.out:
            raise MissingResult(f"chưa có kết quả {key} trong {ABL_FILE}")
        return self.out[key]

    def names(self) -> set[str]:
        return {n for n, _ in self.out}

    def all_rows(self) -> pd.DataFrame:
        return pd.DataFrame([x for o in self.out.values() for x in o["rows"]])


def run_cv(ctx: Ctx, name: str, spec: dict, schemes: list[str] | None = None) -> None:
    """Chạy (hoặc dùng lại) CV 5 fold × 3 seed của một cấu hình trên từng scheme."""
    Y, store = ctx.data.Y, ctx.store
    for scheme in schemes or ctx.cfg.schemes:
        if (name, scheme) in store:
            continue
        if not ctx.cfg.allow_train:
            logger.warning("[bỏ qua] {} [{}]: chưa có kết quả và allow_train=False", name, scheme)
            continue
        rows, folds = [], []
        for f, sp in enumerate(ctx.folds[scheme]):
            per = []
            for s in ctx.cfg.seeds:
                o = fit_predict(ctx, spec, sp, s, keep_extra=(s == ctx.cfg.seeds[0]))
                Yv, Yt = Y[sp["val"]], Y[sp["test"]]
                th, m = score(Yv, sig(o["Lv"]), Yt, sig(o["Lt"]))
                for k in ("noT", "noV"):
                    m["macro_" + k] = macro_p(Yt, decide(sig(o["Lt_" + k]), th, True))
                rows.append({"exp": name, "scheme": scheme, "fold": f, "seed": s, **m})
                per.append(o)
            agg = {k: logit(np.mean([sig(p[k]) for p in per], 0)) for k in ANALYSIS_KEYS}
            agg["ex_te"] = per[0].get("ex_te", {})  # zt / zv / gate của seed đầu (không trung bình không gian)
            folds.append(agg)
        store.out[(name, scheme)] = {"rows": rows, "folds": folds}
        store.save()
        r = pd.DataFrame(rows)
        logger.info("{:<34} [{:<7}] macro {:.3f}±{:.3f} | mAP {:.3f} | val {:.3f}", name, scheme, r["macro"].mean(),
                    r["macro"].std(), r["mAP"].mean(), r["val_macro"].mean())


def oof(ctx: Ctx, name: str, scheme: str, key: str = "Lt"):
    """Ghép dự đoán test 5 fold (xác suất TB 3 seed) → rows, P (n×L), D (quyết định, ngưỡng val từng fold)."""
    Y = ctx.data.Y
    R, P, D = [], [], []
    for sp, fo in zip(ctx.folds[scheme], ctx.store[(name, scheme)]["folds"], strict=True):
        th = tune_global(Y[sp["val"]], sig(fo["Lv"]))
        R.append(sp["test"])
        P.append(sig(fo[key]))
        D.append(decide(sig(fo[key]), th, True))
    return np.concatenate(R), np.concatenate(P), np.concatenate(D)


def oof_dec(ctx: Ctx, name: str, mode: str = "global", scheme: str = "creator"):
    """Quyết định OOF theo thứ tự ghép fold test; ngưỡng tune trên val từng fold (như bảng chính)."""
    Y, oj = ctx.data.Y, ctx.data.others_j
    D = []
    for sp, fo in zip(ctx.folds[scheme], ctx.store[(name, scheme)]["folds"], strict=True):
        th = tune_global(Y[sp["val"]], sig(fo["Lv"]), mode=mode, others_j=oj)
        D.append(decide_mode(sig(fo["Lt"]), th, mode, oj))
    return np.concatenate(D).astype(int)
