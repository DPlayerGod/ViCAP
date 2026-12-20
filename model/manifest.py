"""Ghi lại một lần chạy (``run_manifest.json``) và kiểm dữ liệu đầu vào theo ``configs/model/data_manifest.json``.

``run_manifest.json``: git sha (kèm cờ có thay đổi chưa commit), lệnh, config đầy đủ, phiên bản thư viện, thiết bị,
thời gian, trạng thái từng mục và các file đã ghi. Không ghi biến môi trường hay token.

``data_manifest.json``: danh sách file dữ liệu (đường dẫn tương đối trong dataset Kaggle) kèm sha256 và kích thước.
Chỉ chứa tên file và mã băm, không chứa dữ liệu.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from importlib import metadata
from typing import Any

from loguru import logger

PACKAGES = ["torch", "transformers", "numpy", "pandas", "scikit-learn", "scipy", "iterative-stratification", "pyvi"]


def git_info(cwd: str = ".") -> dict[str, Any]:
    def git(*args):
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=10).stdout.strip()

    try:
        return {"sha": git("rev-parse", "HEAD") or None, "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.SubprocessError):
        return {"sha": None, "dirty": None}


def versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {"python": platform.python_version()}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def device_info(device: str) -> dict[str, Any]:
    info: dict[str, Any] = {"device": device, "platform": platform.platform()}
    if device == "cuda":
        import torch

        info["gpu"] = torch.cuda.get_device_name(0)
    return info


class RunManifest:
    def __init__(self, work_dir: str, command: list[str], config: dict, device: str):
        self.path = os.path.join(work_dir, "run_manifest.json")
        self.t0 = time.time()
        self.data: dict[str, Any] = {
            "command": command, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git": git_info(),
            "versions": versions(), "env": device_info(device), "config": config,
        }

    def finish(self, status: dict[str, str], written: list[str]) -> None:
        self.data.update({"finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                          "seconds": round(time.time() - self.t0, 1), "status": status,
                          "files": sorted(set(written))})
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2, default=str)
        logger.info("đã ghi {}", self.path)


def sha256(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def check_data(manifest_path: str, root: str) -> list[dict]:
    """So file trong ``root`` với manifest. Trả danh sách lệch (thiếu / sai sha256); rỗng = khớp."""
    with open(manifest_path, encoding="utf-8") as f:
        man = json.load(f)
    bad = []
    for ds in man.get("datasets", []):
        for item in ds.get("files", []):
            hits = [os.path.join(dp, item["name"]) for dp, _, fns in os.walk(root) if item["name"] in fns]
            if not hits:
                bad.append({"dataset": ds["slug"], "file": item["name"], "lỗi": "thiếu"})
            elif item.get("sha256") and sha256(hits[0]) != item["sha256"]:
                bad.append({"dataset": ds["slug"], "file": item["name"], "lỗi": "sha256 khác"})
    return bad


def build_data_manifest(root: str, datasets: dict[str, list[str]]) -> dict:
    """Dựng manifest từ file đang có (chạy một lần bởi người có quyền dữ liệu). ``datasets``: slug -> tên file."""
    out = {"note": "Chỉ có tên file + sha256; dữ liệu nằm trong dataset Kaggle private.", "datasets": []}
    for slug, names in datasets.items():
        files = []
        for n in names:
            hits = [os.path.join(dp, n) for dp, _, fns in os.walk(root) if n in fns]
            if hits:
                files.append({"name": n, "sha256": sha256(hits[0]), "bytes": os.path.getsize(hits[0])})
        out["datasets"].append({"slug": slug, "files": files})
    return out


def main_command() -> list[str]:
    return [os.path.basename(sys.executable), "-m", "model", *sys.argv[1:]]
