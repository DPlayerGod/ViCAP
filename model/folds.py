"""Fold cố định cho CV (cell 24, 26 của notebook).

- ``video``: MultilabelStratifiedKFold 5 fold; mỗi fold tách 15% train làm val (MultilabelStratifiedShuffleSplit).
- ``creator``: chia **cân bằng theo creator** (creator ở test không có ở train / val). Chọn phương án tốt nhất trong
  ``fold_tries`` seed StratifiedGroupKFold và ``fold_tries`` lần gán tham lam, theo ``fold_score``; val = 1/7 creator
  của phần train, chia cùng cách.

Fold lưu ở ``cv_folds_bal.json`` (video_id, không phải chỉ số dòng). File không phủ hết video có nhãn của dataset hiện
tại thì bị bỏ và fold được tạo lại. ``folds_hash`` là khoá để dùng lại ``ablation_out.pkl``.
"""

from __future__ import annotations

import hashlib
import json
import os
import warnings

import numpy as np
import pandas as pd
from loguru import logger

Folds = dict[str, list[dict[str, np.ndarray]]]


def fold_score(Yr, groups, fold_of, k):
    """Điểm càng thấp càng cân bằng: độ lệch tỉ lệ từng nhãn giữa các fold
    + phạt fold vượt tỉ lệ kênh lớn nhất của nhãn + phạt (nhãn, fold) có <= 4 video."""
    Yr = np.asarray(Yr).astype(int)
    tot = np.maximum(Yr.sum(0), 1)
    cnt = np.stack([Yr[fold_of == f].sum(0) for f in range(k)])
    sh = cnt / tot
    lb = np.maximum(pd.DataFrame(Yr).groupby(np.asarray(groups)).sum().max(axis=0).values / tot, 1.0 / k)
    return sh.std(0).mean() + 0.5 * (sh.max(0) - lb).max() + 0.02 * (cnt <= 4).sum(), cnt, sh


def greedy_folds(Yr, groups, k, rng):
    """Gán từng creator (kênh nhiều video của nhãn hiếm trước) vào fold đang thiếu các nhãn của nó nhất."""
    cre, inv = np.unique(groups, return_inverse=True)
    Cm = np.zeros((len(cre), Yr.shape[1]))
    np.add.at(Cm, inv, Yr)
    size = np.bincount(inv).astype(float)
    tot = np.maximum(Cm.sum(0), 1)
    N = size.sum()
    order = np.argsort(-(Cm / tot).max(1) * rng.uniform(0.7, 1.3, len(cre)))
    Fc = np.zeros((k, Yr.shape[1]))
    S = np.zeros(k)
    a = np.zeros(len(cre), int)
    for c in order:
        cost = (((Fc + Cm[c]) / tot) ** 2).sum(1) + Yr.shape[1] * ((S + size[c]) / N) ** 2
        f = int(np.argmin(cost))
        a[c] = f
        Fc[f] += Cm[c]
        S[f] += size[c]
    return a[inv]


def balanced_creator_folds(Yr, groups, k: int = 5, n_try: int = 200, seed: int = 42):
    """Thử ``n_try`` seed StratifiedGroupKFold + ``n_try`` lần gán tham lam; trả (fold từng dòng, phương án, điểm)."""
    from sklearn.model_selection import StratifiedGroupKFold

    Yr = np.asarray(Yr).astype(int)
    groups = np.asarray(groups)
    freq = Yr.sum(0)
    key = np.array([int(np.argmin(np.where(y > 0, freq, np.inf))) for y in Yr])  # nhãn hiếm nhất của video
    best = (np.inf, None, None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # cảnh báo lớp ít mẫu hơn n_splits
        for s in range(n_try):
            fo = np.zeros(len(Yr), int)
            for f, (_, te) in enumerate(StratifiedGroupKFold(k, shuffle=True, random_state=s).split(Yr, key, groups)):
                fo[te] = f
            sc = fold_score(Yr, groups, fo, k)[0]
            if sc < best[0]:
                best = (sc, fo, f"SGKF seed {s}")
    rng = np.random.default_rng(seed)
    for t in range(n_try):
        fo = greedy_folds(Yr, groups, k, rng)
        sc = fold_score(Yr, groups, fo, k)[0]
        if sc < best[0]:
            best = (sc, fo, f"tham lam #{t}")
    return best[1], best[2], best[0]


def make_folds(Y, creator, EL, n_folds: int = 5, seed: int = 42, fold_tries: int = 200) -> Folds:
    from iterstrat.ml_stratifiers import MultilabelStratifiedKFold, MultilabelStratifiedShuffleSplit

    F: Folds = {"video": [], "creator": []}
    mskf = MultilabelStratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for f, (a, b) in enumerate(mskf.split(np.zeros((len(EL), 1)), Y[EL])):
        tr_all, te = EL[a], EL[b]
        i, j = next(MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed + f)
                    .split(np.zeros((len(tr_all), 1)), Y[tr_all]))
        F["video"].append({"train": tr_all[i], "val": tr_all[j], "test": te})
    fo, how, sc = balanced_creator_folds(Y[EL], creator[EL], k=n_folds, n_try=fold_tries, seed=seed)
    logger.info("Fold creator: chọn {} (điểm {:.3f})", how, sc)
    for f in range(n_folds):
        tr_all, te = EL[fo != f], EL[fo == f]
        vi = balanced_creator_folds(Y[tr_all], creator[tr_all], k=7, n_try=min(50, fold_tries), seed=seed + f)[0]
        F["creator"].append({"train": tr_all[vi != 0], "val": tr_all[vi == 0], "test": te})
    return F


def load_folds(paths: list[str], pos_of: dict[str, int], has_label: np.ndarray) -> Folds | None:
    """Fold từ file (ưu tiên file cuối danh sách); bỏ file không phủ hết video có nhãn."""
    n_el = int(has_label.sum())
    for p in reversed(paths):
        with open(p, encoding="utf-8") as fh:
            raw = json.load(fh)
        F = {k: [{s: np.array([pos_of[v] for v in fo[s] if v in pos_of and has_label[pos_of[v]]], dtype=int)
                  for s in ("train", "val", "test")} for fo in folds] for k, folds in raw.items()}
        n_in = {k: len(set(np.concatenate([fo["test"] for fo in folds]))) for k, folds in F.items()}
        if set(F) != {"video", "creator"} or min(n_in.values()) < n_el:
            logger.warning("[bỏ qua] {}: chỉ phủ {}/{} video có nhãn (dataset đã đổi) -> tạo fold mới", p, n_in, n_el)
            continue
        logger.info("[cache] fold <- {} | phủ đủ {} video có nhãn", p, n_el)
        return F
    return None


def save_folds(F: Folds, ids: np.ndarray, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as fh:
        json.dump({k: [{s: ids[v].tolist() for s, v in fo.items()} for fo in folds] for k, folds in F.items()}, fh)


def folds_hash(F: Folds, ids: np.ndarray) -> str:
    return hashlib.md5(json.dumps({k: [{s: sorted(ids[v].tolist()) for s, v in fo.items()} for fo in fs]
                                   for k, fs in F.items()}, sort_keys=True).encode()).hexdigest()[:10]


def check_folds(F: Folds, creator: np.ndarray, Y: np.ndarray, label_list: list[str]) -> None:
    for k, folds in F.items():
        for f, sp in enumerate(folds):
            if k == "creator":
                c_tr, c_va, c_te = (set(creator[sp[s]]) for s in ("train", "val", "test"))
                if (c_te & (c_tr | c_va)) or (c_va & c_tr):
                    raise AssertionError("rò creator giữa train/val/test")
            miss = [label_list[j] for j in np.where(Y[sp["test"]].sum(0) == 0)[0]]
            logger.info("{:<7} fold {}: train/val/test = {}/{}/{}{}", k, f, len(sp["train"]), len(sp["val"]),
                        len(sp["test"]), f"  | test thiếu nhãn: {miss}" if miss else "")
