"""Thống kê so sánh cấu hình (cell 25, 61 của notebook).

- ``table``: mean ± std qua 15 cặp (fold, seed); Δ so với base, số lần thắng, Wilcoxon signed-rank + Holm.
- ``boot``: bootstrap **theo creator** (lấy mẫu lại creator có hoàn lại) trên dự đoán OOF của CV theo creator,
  ngưỡng tune trên val từng fold như bảng chính. Cho CI95 của macro-F1 hoặc của Δ = A − B (cặp, cùng mẫu).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from model.metrics import fast_macro
from model.store import oof_dec

if TYPE_CHECKING:
    from model.context import Ctx


def holm(p):
    p = np.asarray(p, float)
    ok = ~np.isnan(p)
    q = np.full_like(p, np.nan)
    o = np.argsort(p[ok])
    adj = np.minimum(1, np.maximum.accumulate((ok.sum() - np.arange(ok.sum())) * p[ok][o]))
    q[np.where(ok)[0][o]] = adj
    return q


def table(ctx: Ctx, scheme: str, names: list[str], base: str | None = None, metric: str = "macro") -> pd.DataFrame:
    from scipy.stats import wilcoxon

    base = ctx.cfg.base if base is None else base
    r = ctx.store.all_rows()
    r = r[(r["scheme"] == scheme) & r["exp"].isin(names)]
    piv = r.pivot_table(index=["fold", "seed"], columns="exp", values=metric)
    out = []
    for e in [n for n in names if n in set(r["exp"])]:
        g = r[r["exp"] == e]
        row: dict = {"exp": e}
        for c in ("macro", "micro", "mAP", "val_macro"):
            row[c] = "%.3f ± %.3f" % (g[c].mean(), g[c].std())  # noqa: UP031 — giữ đúng định dạng CSV cũ
        if e != base and base in piv:
            d = (piv[e] - piv[base]).dropna()
            dfold = d.groupby(level=0).mean()
            row.update({"Δ vs base": round(d.mean(), 4), "thắng (fold,seed)": f"{(d > 0).sum()}/{len(d)}",
                        "thắng (fold)": f"{(dfold > 0).sum()}/{len(dfold)}",
                        "p Wilcoxon": wilcoxon(d).pvalue if (d != 0).any() else 1.0})
        out.append(row)
    t = pd.DataFrame(out).set_index("exp")
    if "p Wilcoxon" in t:
        t["p Holm"] = holm(t["p Wilcoxon"].values)
        t[["p Wilcoxon", "p Holm"]] = t[["p Wilcoxon", "p Holm"]].round(4)
    return t


class Bootstrap:
    """Bootstrap theo creator trên OOF của CV theo creator (thứ tự dòng = ghép fold test)."""

    def __init__(self, ctx: Ctx):
        self.ctx = ctx
        folds = ctx.folds["creator"]
        self.R_ALL = np.concatenate([sp["test"] for sp in folds])
        self.CRE_R = ctx.data.creator[self.R_ALL]
        self.FOLD_R = np.concatenate([np.full(len(sp["test"]), f) for f, sp in enumerate(folds)])
        self.Y_R = ctx.data.Y[self.R_ALL].astype(int)

    def dec(self, name: str, mode: str = "global"):
        return oof_dec(self.ctx, name, mode)

    def boot(self, DA, DB=None, pos=None, B: int | None = None, seed: int | None = None) -> dict:
        """``DB=None``: CI95 macro-F1 của DA; có DB: CI95 của Δ = A − B (cặp, cùng mẫu)."""
        B = self.ctx.cfg.b_boot if B is None else B
        seed = self.ctx.cfg.seed if seed is None else seed
        pos = np.arange(len(self.R_ALL)) if pos is None else np.asarray(pos)
        cs, inv = np.unique(self.CRE_R[pos], return_inverse=True)
        members = [pos[inv == k] for k in range(len(cs))]
        rng = np.random.default_rng(seed)
        Y_R = self.Y_R
        a0 = fast_macro(Y_R[pos], DA[pos])
        b0 = None if DB is None else fast_macro(Y_R[pos], DB[pos])
        vals = np.empty(B)
        for b in range(B):
            pick = np.concatenate([members[k] for k in rng.integers(len(cs), size=len(cs))])
            a = fast_macro(Y_R[pick], DA[pick])
            vals[b] = a if DB is None else a - fast_macro(Y_R[pick], DB[pick])
        lo, hi = np.percentile(vals, [2.5, 97.5])
        out: dict = {"n video": len(pos), "n creator": len(cs), "macro A": round(a0, 4)}
        if DB is None:
            out["CI95"] = f"[{lo:.3f}, {hi:.3f}]"
        else:
            out.update({"macro B": round(b0, 4), "Δ = A − B": round(a0 - b0, 4), "CI95 Δ": f"[{lo:.3f}, {hi:.3f}]",
                        "P(Δ ≤ 0)": round(float((vals <= 0).mean()), 4)})
        return out

    def table(self, pairs: list[tuple[str, str]], fname: str) -> pd.DataFrame:
        """``pairs``: (tên A, tên B) đều đã có trong store → bảng bootstrap Δ = A − B."""
        rows = []
        for a, b in pairs:
            if (a, "creator") in self.ctx.store and (b, "creator") in self.ctx.store:
                rows.append({"A": a, "B": b, **self.boot(self.dec(a), self.dec(b))})
        t = pd.DataFrame(rows).set_index(["A", "B"]) if rows else pd.DataFrame()
        if len(t):
            self.ctx.show(t, fname)
        return t
