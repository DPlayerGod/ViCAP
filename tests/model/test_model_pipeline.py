"""Fold, store, train, bootstrap, model cuối trên dataset giả."""

from __future__ import annotations

import json

import numpy as np
import pytest

from model import specs
from model.folds import folds_hash, load_folds
from model.store import ResultStore, run_cv


def test_creator_folds_do_not_leak(toy_ctx):
    C = toy_ctx.data.creator
    for sp in toy_ctx.folds["creator"]:
        tr, va, te = (set(C[sp[s]]) for s in ("train", "val", "test"))
        assert not (te & (tr | va)) and not (va & tr)
    covered = np.concatenate([sp["test"] for sp in toy_ctx.folds["creator"]])
    assert sorted(covered) == sorted(toy_ctx.data.EL)


def test_folds_roundtrip_and_hash(toy_ctx):
    path = toy_ctx.path(toy_ctx.cfg.folds_file)
    F = load_folds([path], toy_ctx.data.pos_of, toy_ctx.data.has_label)
    assert F is not None
    assert folds_hash(F, toy_ctx.data.ids) == toy_ctx.store.folds_hash
    with open(path) as f:
        raw = json.load(f)
    assert isinstance(raw["creator"][0]["test"][0], str)  # lưu video_id, không lưu chỉ số dòng


def test_fit_predict_reproducible_on_cpu(toy_ctx):
    from model.train import fit_predict

    spec = specs.p1_spec(0.1)
    sp = toy_ctx.folds["video"][0]
    a = fit_predict(toy_ctx, spec, sp, 42)
    b = fit_predict(toy_ctx, spec, sp, 42)
    for k in ("Lv", "Lt", "Lt_noT", "Lt_noV"):
        np.testing.assert_array_equal(a[k], b[k])


def test_store_roundtrip_and_wrong_folds(toy_ctx, toy_root):
    name = "A concat thô (F6)"
    run_cv(toy_ctx, name, specs.rq1(toy_ctx.cfg.base, [])[name], schemes=["video"])
    st = ResultStore(str(toy_root / "copy.pkl"), toy_ctx.store.folds_hash)
    st.load_from([toy_ctx.store.path])
    assert (name, "video") in st and len(st[(name, "video")]["rows"]) == 5 * len(toy_ctx.cfg.seeds)
    other = ResultStore(str(toy_root / "x.pkl"), "khác")
    other.load_from([toy_ctx.store.path])
    assert not other.out  # khác fold thì không dùng lại


def test_bootstrap_is_seeded(toy_ctx):
    from model.stats import Bootstrap
    from model.store import oof_dec

    name = "A concat thô (F6)"
    run_cv(toy_ctx, name, specs.rq1(toy_ctx.cfg.base, [])[name], schemes=["creator"])
    bs = Bootstrap(toy_ctx)
    D = oof_dec(toy_ctx, name)
    assert bs.boot(D, B=30) == bs.boot(D, B=30)


def test_final_checkpoint_loads_with_kltn_model(toy_ctx):
    pytest.importorskip("transformers")
    from model.final import train_final
    from vicap.model import kltn_model

    toy_ctx.shared["best_lambda"] = 0.1
    path = train_final(toy_ctx)  # tự kiểm sai lệch < 1e-4 giữa kltn_model và lúc train
    m = kltn_model.load(path)
    P = m.predict([toy_ctx.feat.get("TXT")[:3], toy_ctx.feat.get("VIS")[:3]])
    assert P.shape == (3, toy_ctx.data.L)
    assert all(len(x) >= 1 for x in m.decide(P))

    from model.final import compare_checkpoints, compare_predictions

    c = compare_checkpoints(path, path) | compare_predictions(toy_ctx, path, path)
    assert c["max_weight_diff"] == 0 and c["prob_max_abs_diff"] == 0
    assert c["same_label_set"] == 1 and c["jaccard_mean"] == 1


def test_retrain_matches_store_on_same_device(toy_ctx):
    """Lộ trình B trên cùng thiết bị: train lại cấu hình đã có trong store phải ra đúng từng lần chạy."""
    from model.retrain import retrain
    from model.specs import registry
    from model.store import run_cv

    base = toy_ctx.cfg.base
    run_cv(toy_ctx, base, registry(toy_ctx)[base])
    t = retrain(toy_ctx, [base])
    assert len(t) == len(toy_ctx.cfg.schemes)
    assert t["đạt"].all()
    assert (t.filter(like="lệch_max") == 0).all().all()
