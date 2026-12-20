"""Lộ trình B: train lại vài cấu hình từ đặc trưng rồi so với kết quả đã lưu trong ``ablation_out.pkl``.

Kết quả train lại ghi vào ``ablation_retrain.pkl`` (file riêng), không đè lên kết quả đã lưu. So từng dòng
(scheme, fold, seed) theo ``macro``, ``micro``, ``mAP``, ``val_macro``. Notebook coi là tái lập được khi lệch
< 0,005 mỗi lần chạy (cell 55, ``repro_check``). Khác thiết bị (CPU / GPU) hoặc khác phiên bản torch thì số có
thể lệch nhẹ, nên tiêu chí tính trên từng dòng, không đòi khớp tuyệt đối.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pandas as pd
from loguru import logger

from model.specs import REPRO_NAME, registry, resolve_final
from model.store import ResultStore, run_cv

if TYPE_CHECKING:
    from model.context import Ctx

RETRAIN_FILE = "ablation_retrain.pkl"
METRICS = ["macro", "micro", "mAP", "val_macro"]
KEY = ["scheme", "fold", "seed"]


def specs_for(ctx: Ctx, names: list[str]) -> dict[str, dict]:
    reg = registry(ctx)
    reg.setdefault(REPRO_NAME, reg[ctx.cfg.base])
    final = resolve_final(ctx)
    out = {}
    for n in names:
        n = final if n == "FINAL" else n
        if n not in reg:
            raise KeyError(f"không có cấu hình {n!r} trong registry")
        out[n] = reg[n]
    return out


def retrain(ctx: Ctx, names: list[str], tol: float = 0.005) -> pd.DataFrame:
    ref = ctx.store
    specs = specs_for(ctx, names)  # đọc λ từ store cũ trước khi đổi store
    new = ResultStore(os.path.join(ctx.cfg.work_dir, RETRAIN_FILE), ref.folds_hash)
    allow = ctx.cfg.allow_train
    ctx.store, ctx.cfg.allow_train = new, True
    rows = []
    try:
        for name, spec in specs.items():
            run_cv(ctx, name, spec)
            for scheme in ctx.cfg.schemes:
                if (name, scheme) not in ref:
                    logger.warning("{} [{}]: không có kết quả đã lưu để so", name, scheme)
                    continue
                a = pd.DataFrame(ref[(name, scheme)]["rows"]).set_index(KEY)[METRICS]
                b = pd.DataFrame(new[(name, scheme)]["rows"]).set_index(KEY)[METRICS]
                d = (b - a.loc[b.index]).abs()
                r = {"exp": name, "scheme": scheme, "n_runs": len(b)}
                for m in METRICS:
                    r[f"{m}_cũ"], r[f"{m}_mới"] = round(a[m].mean(), 4), round(b[m].mean(), 4)
                    r[f"{m}_lệch_max"] = float(d[m].max())
                r["đạt"] = bool((d.max().max()) < tol)
                rows.append(r)
    finally:
        ctx.store, ctx.cfg.allow_train = ref, allow
    t = pd.DataFrame(rows)
    ctx.show(t, "retrain_compare.csv")
    return t
