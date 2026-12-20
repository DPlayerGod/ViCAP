"""So các bảng CSV của một lần chạy với output tham chiếu (vd. output Kaggle đã dùng cho luận văn).

Mỗi ô được so như sau: hai ô đều là số thì lệch tuyệt đối phải ≤ ``tol``; ô chữ có số (``0.772 ± 0.012``,
``[0.719, 0.793]``) thì phần chữ phải trùng và từng số lệch ≤ ``tol``; ô chữ khác thì phải trùng hẳn. Báo từng file:
khớp / lệch (số ô lệch, lệch lớn nhất, vài ví dụ) / chỉ có ở một bên.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field

import pandas as pd

NUM = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
SKIP = {"ablation_raw.csv"}  # dữ liệu thô, đã nằm trong ablation_out.pkl


@dataclass
class FileReport:
    file: str
    status: str
    n_cells: int = 0
    n_diff: int = 0
    max_abs: float = 0.0
    examples: list[str] = field(default_factory=list)


def _cell_diff(a, b) -> float | None:
    """None = khớp; số = lệch số lớn nhất; inf = khác chữ."""
    if pd.isna(a) and pd.isna(b):
        return None
    sa, sb = str(a).strip(), str(b).strip()
    if sa == sb:
        return None
    na, nb = NUM.findall(sa), NUM.findall(sb)
    if NUM.sub("#", sa) != NUM.sub("#", sb) or len(na) != len(nb):
        return math.inf
    d = max((abs(float(x) - float(y)) for x, y in zip(na, nb, strict=True)), default=0.0)
    return d


def compare_csv(run_path: str, ref_path: str, tol: float) -> FileReport:
    name = os.path.basename(ref_path)
    a = pd.read_csv(run_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    b = pd.read_csv(ref_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    if list(a.columns) != list(b.columns):
        return FileReport(name, "lệch cột", examples=[f"run: {list(a.columns)[:8]}", f"ref: {list(b.columns)[:8]}"])
    if a.shape != b.shape:
        return FileReport(name, "lệch số dòng", examples=[f"run {a.shape} vs ref {b.shape}"])
    rep = FileReport(name, "khớp", n_cells=a.size)
    for c in a.columns:
        for i, (x, y) in enumerate(zip(a[c], b[c], strict=True)):
            d = _cell_diff(x, y)
            if d is None or d <= tol:
                continue
            rep.n_diff += 1
            rep.max_abs = max(rep.max_abs, d)
            if len(rep.examples) < 5:
                rep.examples.append(f"dòng {i}, cột {c!r}: run={x!r} ref={y!r}")
    if rep.n_diff:
        rep.status = "lệch"
    return rep


def verify(run_dir: str, ref_dir: str, tol: float = 1e-6) -> pd.DataFrame:
    run = {f for f in os.listdir(run_dir) if f.endswith(".csv")} - SKIP
    ref = {f for f in os.listdir(ref_dir) if f.endswith(".csv")} - SKIP
    reps = [compare_csv(os.path.join(run_dir, f), os.path.join(ref_dir, f), tol) for f in sorted(run & ref)]
    reps += [FileReport(f, "chỉ có ở tham chiếu") for f in sorted(ref - run)]
    reps += [FileReport(f, "chỉ có ở lần chạy") for f in sorted(run - ref)]
    t = pd.DataFrame([r.__dict__ for r in reps])
    t["examples"] = t["examples"].apply(lambda x: " | ".join(x))
    return t.set_index("file")
