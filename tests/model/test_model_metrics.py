from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import f1_score, hamming_loss

from model.metrics import decide, decide_rule, exact_match, fast_macro, hamming, macro_p, tune_global
from model.stats import holm


@pytest.fixture
def yd():
    rng = np.random.default_rng(0)
    Y = (rng.random((200, 6)) < 0.25).astype(int)
    Y[:, 5] = 0  # một nhãn vắng hẳn
    D = (rng.random((200, 6)) < 0.3).astype(int)
    return Y, D


def test_macro_p_only_present_labels(yd):
    Y, D = yd
    present = np.where(Y.sum(0) > 0)[0]
    assert macro_p(Y, D) == pytest.approx(f1_score(Y, D, labels=present, average="macro", zero_division=0))
    assert fast_macro(Y, D) == pytest.approx(macro_p(Y, D), abs=1e-12)


def test_hamming_and_exact_match(yd):
    Y, D = yd
    assert hamming(Y, D) == pytest.approx(hamming_loss(Y, D))
    assert exact_match(Y, Y) == 1.0


def test_decide_at_least_one_label():
    P = np.array([[0.1, 0.2, 0.05], [0.9, 0.1, 0.8]])
    D = decide(P, np.full(3, 0.5), at_least_one=True)
    assert D.tolist() == [[0, 1, 0], [1, 0, 1]]


def test_decide_rule_others_only_when_no_content_label():
    P = np.array([[0.1, 0.2, 0.9], [0.9, 0.1, 0.9]])
    D = decide_rule(P, np.full(3, 0.5), others_j=2)
    assert D.tolist() == [[0, 0, 1], [1, 0, 0]]


def test_tune_global_picks_grid_value(yd):
    Y, _ = yd
    P = np.clip(Y * 0.7 + 0.1, 0, 1)
    th = tune_global(Y, P)
    assert th.shape == (Y.shape[1],) and len(set(th)) == 1 and 0.05 <= th[0] <= 0.95


def test_holm_monotone_and_nan():
    q = holm([0.01, np.nan, 0.04, 0.03])
    assert np.isnan(q[1])
    assert q[0] == pytest.approx(0.03) and q[3] == pytest.approx(0.06) and q[2] == pytest.approx(0.06)
