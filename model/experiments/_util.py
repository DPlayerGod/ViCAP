"""Hàm dùng chung cho các mục thực nghiệm."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from model.stats import table
from model.store import run_cv

if TYPE_CHECKING:
    from model.context import Ctx


def plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def run_specs(ctx: Ctx, specs: dict[str, dict], schemes: list[str] | None = None) -> None:
    for n, s in specs.items():
        run_cv(ctx, n, s, schemes)


def tables(ctx: Ctx, names: list[str], fmt: str, base: str | None = None) -> None:
    """Một bảng / scheme, tên file ``fmt % scheme``."""
    for scheme in ctx.cfg.schemes:
        t = table(ctx, scheme, names, base)
        if len(t):
            ctx.show(t, fmt % scheme)


def has(ctx: Ctx, name: str, schemes: list[str] | tuple[str, ...] = ("creator",)) -> bool:
    return all((name, s) in ctx.store for s in schemes)


def need(ctx: Ctx, *names: str, schemes: tuple[str, ...] = ("creator",)) -> None:
    miss = [(n, s) for n in names for s in schemes if (n, s) not in ctx.store]
    if miss:
        raise RuntimeError(f"chưa có kết quả {miss}: chạy mục tạo ra chúng trước (hoặc allow_train=True)")


def fold_of(ctx: Ctx, scheme: str = "creator") -> np.ndarray:
    f_of = np.full(len(ctx.data.df), -1)
    for f, sp in enumerate(ctx.folds[scheme]):
        f_of[sp["test"]] = f
    return f_of


def feature_ok(ctx: Ctx, name: str) -> bool:
    """Đặc trưng dùng được (cache có sẵn hoặc được phép tính)."""
    return ctx.feat.has(name)
