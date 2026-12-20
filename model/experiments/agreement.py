"""Độ đồng thuận giữa hai người gán nhãn (mục độ tin cậy của nhãn, chương 3). Không có trong notebook.

Đầu vào: ``annotations_xlsx`` (file gán nhãn, private), mỗi người 3 cột ``<tiền tố>_1``, ``_2``, ``_3`` (tiền tố trong
``annotator_prefixes``) và cột ``source`` (đợt thu thập). Chỉ xét video cả hai người đều có nhãn.

- Kappa TB theo nhãn: mỗi nhãn là một bài toán có / không, rồi lấy trung bình.
- Kappa của nhãn đầu tiên như bài toán nhiều lớp.
- Tỉ lệ video hai người cho đúng cùng một tập nhãn.

Số chính lấy trên đợt ``annotations_source`` (đợt hai người cùng gán toàn bộ).
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

if TYPE_CHECKING:
    from model.context import Ctx


def label_sets(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    return df.apply(lambda r: frozenset(str(r[c]).strip() for c in cols if pd.notna(r[c]) and str(r[c]).strip()),
                    axis=1)


def summarize(d: pd.DataFrame, first_a: str, first_b: str) -> tuple[dict, dict]:
    labs = sorted(set().union(*d["a"], *d["b"]))
    ks = {lab: cohen_kappa_score([lab in s for s in d["a"]], [lab in s for s in d["b"]]) for lab in labs}
    k1 = cohen_kappa_score(d[first_a].astype(str).str.strip(), d[first_b].astype(str).str.strip())
    row = {"n video": len(d), "số nhãn": len(labs), "Kappa TB theo nhãn": round(float(np.mean(list(ks.values()))), 4),
           "Kappa nhãn đầu": round(float(k1), 4), "đúng cùng tập nhãn": round(float((d["a"] == d["b"]).mean()), 4),
           "số video trùng tập": int((d["a"] == d["b"]).sum())}
    return row, ks


def run(ctx: Ctx):
    cfg = ctx.cfg
    if not cfg.annotations_xlsx or len(cfg.annotator_prefixes) != 2:
        return "bỏ qua: cần annotations_xlsx và annotator_prefixes (2 tiền tố cột)"
    if not os.path.exists(cfg.annotations_xlsx):
        return f"bỏ qua: không thấy {cfg.annotations_xlsx}"
    df = pd.read_excel(cfg.annotations_xlsx)
    pa, pb = cfg.annotator_prefixes
    ca, cb = [f"{pa}_{i}" for i in (1, 2, 3)], [f"{pb}_{i}" for i in (1, 2, 3)]
    df["a"], df["b"] = label_sets(df, ca), label_sets(df, cb)
    both = df[(df["a"].str.len() > 0) & (df["b"].str.len() > 0)]

    rows, per = [], {}
    row, ks = summarize(both, ca[0], cb[0])
    rows.append({"tập": "tất cả", **row})
    per["tất cả"] = ks
    if "source" in both:
        for s, g in both.groupby("source"):
            row, ks = summarize(g, ca[0], cb[0])
            rows.append({"tập": f"source={s}", **row})
            per[f"source={s}"] = ks
    ctx.show(pd.DataFrame(rows).set_index("tập"), "agreement_kappa.csv")

    key = f"source={cfg.annotations_source}" if f"source={cfg.annotations_source}" in per else "tất cả"
    n_pos = {lab: (sum(lab in s for s in both["a"]), sum(lab in s for s in both["b"])) for lab in per["tất cả"]}
    t = pd.DataFrame({"Kappa " + key: pd.Series(per[key]), "Kappa tất cả": pd.Series(per["tất cả"]),
                      "dương người 1": {k: v[0] for k, v in n_pos.items()},
                      "dương người 2": {k: v[1] for k, v in n_pos.items()}})
    ctx.show(t.sort_values("Kappa " + key).round(3), "agreement_kappa_per_label.csv")
