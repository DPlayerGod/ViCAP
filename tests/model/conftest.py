"""Fixture cho test của ``model/``: dataset giả nhỏ + đặc trưng giả, không cần dữ liệu thật hay GPU."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from uuid import uuid4

import pytest

if importlib.util.find_spec("torch") is None:  # extra `model` chưa cài thì bỏ cả thư mục
    collect_ignore_glob = ["test_*.py"]


@pytest.fixture(scope="session")
def toy_root() -> Path:
    root = Path("data/test_outputs/model_toy") / uuid4().hex[:8]
    root.mkdir(parents=True)
    return root


@pytest.fixture(scope="session")
def toy_ctx(toy_root: Path):
    from model.config import load_config
    from model.context import build_ctx
    from model.toy import fake_features, make_toy_input

    make_toy_input(str(toy_root / "input"), n_creators=16, per_creator=6)
    cfg = load_config("configs/model/toy.yaml", [
        f"input_root={toy_root / 'input'}", f"work_dir={toy_root / 'run'}", "cache_dirs=[]",
        "epochs=2", "fold_tries=2", "b_boot=20", "seeds=42,43"])
    ctx = build_ctx(cfg)
    fake_features(ctx)
    return ctx
