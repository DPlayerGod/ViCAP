from __future__ import annotations

import pandas as pd

from model.verify import _cell_diff, verify


def test_cell_diff_numbers_in_text():
    assert _cell_diff("0.772 ± 0.012", "0.772 ± 0.012") is None
    assert _cell_diff("0.772 ± 0.012", "0.773 ± 0.012") == pytest_approx(0.001)
    assert _cell_diff("[0.719, 0.793]", "(0.719, 0.793)") == float("inf")


def pytest_approx(x):
    import pytest

    return pytest.approx(x, abs=1e-9)


def test_verify_reports_match_and_diff(tmp_path):
    run, ref = tmp_path / "run", tmp_path / "ref"
    run.mkdir()
    ref.mkdir()
    t = pd.DataFrame({"exp": ["A", "B"], "macro": ["0.700 ± 0.010", "0.650 ± 0.020"], "p": [0.01, 0.2]})
    t.to_csv(ref / "a.csv", index=False, encoding="utf-8-sig")
    t.to_csv(run / "a.csv", index=False, encoding="utf-8-sig")
    t2 = t.copy()
    t2.loc[1, "p"] = 0.25
    t.to_csv(ref / "b.csv", index=False, encoding="utf-8-sig")
    t2.to_csv(run / "b.csv", index=False, encoding="utf-8-sig")
    t.to_csv(ref / "only_ref.csv", index=False)
    r = verify(str(run), str(ref))
    assert r.loc["a.csv", "status"] == "khớp"
    assert r.loc["b.csv", "status"] == "lệch" and r.loc["b.csv", "n_diff"] == 1
    assert r.loc["only_ref.csv", "status"] == "chỉ có ở tham chiếu"
