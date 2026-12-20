"""Sinh kernel Kaggle (không gọi Kaggle) và đóng gói code gửi lên phiên SSH."""

from __future__ import annotations

import io
import json
import tarfile

import pytest

from model import kaggle


@pytest.fixture
def state(tmp_path, monkeypatch):
    monkeypatch.setattr(kaggle, "STATE", tmp_path)
    monkeypatch.setattr(kaggle, "KEY", tmp_path / "no_key")
    return tmp_path


def test_ssh_kernel_metadata_and_config(state):
    folder = kaggle.ssh_kernel(gpu=True, hours=1.5, own="someone", dry_run=True)
    meta = json.loads((folder / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "someone/vicap-ssh" and meta["is_private"] and meta["enable_internet"] and meta["enable_gpu"]
    assert meta["dataset_sources"] == [f"someone/{d}" for d in kaggle.DATASETS]
    code = (folder / meta["code_file"]).read_text(encoding="utf-8")
    line = next(x for x in code.splitlines() if x.startswith("CONFIG = "))
    cfg = json.loads(line.removeprefix("CONFIG = "))
    assert cfg["hours"] == 1.5 and cfg["cloudflared_sha256"] == kaggle.CLOUDFLARED["linux-amd64"][1]
    compile(code, "vicap_ssh.py", "exec")


def test_validate_rejects_public_kernel(state):
    meta = kaggle.metadata("vicap-ssh", "x.py", False, "someone")
    (state / "x.py").write_text("print(1)")
    meta["is_private"] = False
    with pytest.raises(ValueError):
        kaggle.validate_metadata(meta, state)


def test_tar_excludes_secrets_and_data():
    names = tarfile.open(fileobj=io.BytesIO(kaggle.tar_worktree()), mode="r:gz").getnames()
    assert "model/__main__.py" in names
    assert not [n for n in names if n == ".env" or n.startswith(("data/", "models/")) or n.endswith(".pt")]


@pytest.mark.parametrize("path,excluded", [(".env", True), ("apps/.env", True), (".env.example", False),
                                           ("data/x.csv", True), ("model/a.py", False), ("x/y.npz", True)])
def test_sync_exclude_pattern(path, excluded):
    assert bool(kaggle.SYNC_EXCLUDE.search(path)) == excluded
