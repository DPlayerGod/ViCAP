"""RQ6: dữ liệu thực tế chưa chọn lọc (Đợt B, chương 5). Không có trong notebook.

Đầu vào ``rq6_labels`` (JSON, private): ``{video_id: {"user": creator, "human": [nhãn người gán],
"sys": [nhãn hệ thống]}}``, dựng từ file gán nhãn Đợt B và ``per_video.csv`` của benchmark hệ thống.

- macro-F1 trên mọi nhãn có trong nhãn người gán và trên các nhãn có ≥ ``rq6_min_support`` video;
- micro-F1; nhãn đầu của người gán nằm trong tập của hệ thống; trùng hoàn toàn tập nhãn;
- CI95 bootstrap theo creator: ``random.Random(0)``, ``b_boot`` lần, mỗi lần lấy lại số creator có hoàn lại (đúng
  cách đã tính số trong luận văn); nhãn vắng trong một mẫu bootstrap thì bỏ khỏi trung bình của mẫu đó;
- F1 theo nhãn.
"""

from __future__ import annotations

import json
import os
import random
from collections import Counter, defaultdict
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from model.context import Ctx


def counts(D: dict, ids: list[str]):
    tp, fp, fn = Counter(), Counter(), Counter()
    for v in ids:
        h, s = set(D[v]["human"]), set(D[v]["sys"])
        for lab in h & s:
            tp[lab] += 1
        for lab in s - h:
            fp[lab] += 1
        for lab in h - s:
            fn[lab] += 1
    return tp, fp, fn


def macro(tp, fp, fn, labset=None) -> float:
    labs = labset if labset is not None else (set(tp) | set(fn))
    f = []
    for lab in labs:
        p = tp[lab] / (tp[lab] + fp[lab]) if tp[lab] + fp[lab] else 0
        if not tp[lab] + fn[lab]:
            continue  # nhãn vắng trong mẫu
        r = tp[lab] / (tp[lab] + fn[lab])
        f.append(2 * p * r / (p + r) if p + r else 0)
    return sum(f) / len(f)


def micro(tp, fp, fn) -> float:
    T, P, N = sum(tp.values()), sum(fp.values()), sum(fn.values())
    return 2 * T / (2 * T + P + N)


def run(ctx: Ctx):
    cfg = ctx.cfg
    if not cfg.rq6_labels or not os.path.exists(cfg.rq6_labels):
        return "bỏ qua: cần rq6_labels (JSON nhãn người gán + nhãn hệ thống của Đợt B)"
    with open(cfg.rq6_labels, encoding="utf-8") as f:
        D = json.load(f)
    by = defaultdict(list)
    for v, d in D.items():
        by[d["user"]].append(v)
    users = sorted(by)
    sup = Counter(lab for d in D.values() for lab in set(d["human"]))
    L5 = sorted(lab for lab, c in sup.items() if c >= cfg.rq6_min_support)

    tp, fp, fn = counts(D, list(D))
    B = cfg.b_boot
    rng = random.Random(0)
    M_all, M5, MI = [], [], []
    for _ in range(B):
        ids = [v for u in (rng.choice(users) for _ in users) for v in by[u]]
        c = counts(D, ids)
        M_all.append(macro(*c))
        M5.append(macro(*c, labset=L5))
        MI.append(micro(*c))

    def ci(x):
        x = sorted(x)
        return "[%.3f, %.3f]" % (x[int(0.025 * B)], x[int(0.975 * B) - 1])  # noqa: UP031

    n = len(D)
    first_in = sum(D[v]["human"][0] in D[v]["sys"] for v in D)
    exact = sum(set(D[v]["human"]) == set(D[v]["sys"]) for v in D)
    rows = [
        {"chỉ số": "micro-F1", "giá trị": round(micro(tp, fp, fn), 4), "CI95": ci(MI)},
        {"chỉ số": "macro-F1 (nhãn có trong nhãn người gán)", "giá trị": round(macro(tp, fp, fn), 4),
         "CI95": ci(M_all)},
        {"chỉ số": f"macro-F1 ({len(L5)} nhãn ≥ {cfg.rq6_min_support} video)",
         "giá trị": round(macro(tp, fp, fn, L5), 4), "CI95": ci(M5)},
        {"chỉ số": "nhãn đầu của người nằm trong tập hệ thống", "giá trị": round(first_in / n, 4),
         "CI95": f"{first_in}/{n}"},
        {"chỉ số": "trùng hoàn toàn tập nhãn", "giá trị": round(exact / n, 4), "CI95": f"{exact}/{n}"},
        {"chỉ số": "số creator", "giá trị": len(users), "CI95": ""},
    ]
    ctx.show(pd.DataFrame(rows).set_index("chỉ số"), "rq6_summary.csv")

    per = []
    for lab in sorted(set(tp) | set(fp) | set(fn)):
        s = tp[lab] + fn[lab]
        p = tp[lab] / (tp[lab] + fp[lab]) if tp[lab] + fp[lab] else 0
        r = tp[lab] / s if s else 0
        per.append({"nhãn": lab, "video (người)": s, "hệ thống đoán": tp[lab] + fp[lab], "P": p, "R": r,
                    "F1": 2 * p * r / (p + r) if p + r else 0})
    ctx.show(pd.DataFrame(per).set_index("nhãn").sort_values("F1").round(3), "rq6_per_label.csv")
