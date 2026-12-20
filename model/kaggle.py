"""Chạy phần huấn luyện trên Kaggle, điều khiển hoàn toàn từ dòng lệnh (``python -m model kaggle <lệnh>``).

Kaggle không có SSH chính thức. ``ssh-up`` push một kernel chạy ``kaggle_session.py`` (sshd + cloudflared quick
tunnel), theo dõi log tới khi kernel in hostname, rồi ghi ``data/model/kaggle/ssh_config``. Sau đó:

    ssh -F data/model/kaggle/ssh_config vicap-kaggle            # vào phiên (GPU, /kaggle/input có sẵn dataset)
    python -m model kaggle sync                                  # gửi code đang có trên máy (kể cả chưa commit)
    python -m model kaggle ssh-down                              # tắt phiên, output thành version của kernel
    python -m model kaggle pull                                  # tải output về data/model/runs/kaggle-<thời điểm>

``push --stage …`` chạy batch (không SSH): kernel clone repo đúng commit đã push lên GitHub rồi gọi CLI.
``--dry-run``: chỉ sinh thư mục kernel + ``kernel-metadata.json`` và kiểm hợp lệ, không gọi Kaggle (dùng trong CI).

Cần: Kaggle CLI ≥ 2 đã đăng nhập (``~/.kaggle``), tài khoản đã xác minh số điện thoại (kernel cần Internet).
``cloudflared`` tự tải đúng phiên bản ghim (kiểm sha256) vào ``data/model/kaggle/bin`` nếu chưa có trên PATH.
Biến môi trường: ``KAGGLE_CLI`` (đường dẫn lệnh kaggle), ``KAGGLE_OWNER`` (mặc định: user đang đăng nhập).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

from loguru import logger

ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / "data" / "model" / "kaggle"
SSH_CONFIG = STATE / "ssh_config"
HOST_ALIAS = "vicap-kaggle"
KEY = Path.home() / ".ssh" / "vicap_kaggle_ed25519"
REMOTE_DIR = "/root/ViCAP"

# Dataset private của luận văn (tên trong tài khoản KAGGLE_OWNER) + output notebook cũ (cache npz, ablation_out.pkl)
DATASETS = ["tiktok-multilabel-content", "tiktok-audio-v1", "tiktok-frames-v1"]
KERNEL_SOURCES = ["mainnotebook"]
SSH_KERNEL, BATCH_KERNEL = "vicap-ssh", "vicap-batch"
GPU_ACCELERATOR = "NvidiaTeslaT4"

# cloudflared ghim phiên bản; sha256 lấy từ trường digest của GitHub release
CLOUDFLARED_VERSION = "2026.12.2"
CLOUDFLARED = {
    "linux-amd64": ("cloudflared-linux-amd64", "758796d8fdea3c095a6899865e50a7a80b99d12d63a6e0e881ac14dcb1da51c2"),
    "windows-amd64": ("cloudflared-windows-amd64.exe",
                      "6957105acaf646bd45a85f651057bde93738a7124dc41d6324f8abfe530a7264"),
}
REMOTE_DEPS = ["loguru", "pyvi", "iterative-stratification", "pyyaml"]  # Kaggle đã có torch, transformers, sklearn…
SYNC_EXCLUDE = re.compile(r"(^|/)\.env($|\.(?!example))|^data/|^models/|\.pt$|\.npz$|\.pkl$|node_modules/")


# ── tiện ích ──
def kaggle_cmd() -> list[str]:
    exe = os.environ.get("KAGGLE_CLI") or shutil.which("kaggle")
    return [exe] if exe else [sys.executable, "-m", "kaggle.cli"]


def kaggle(*args: str, check: bool = True, capture: bool = True) -> str:
    env = dict(os.environ, PYTHONIOENCODING="utf-8")  # Windows: log tiếng Việt làm CLI lỗi cp1252
    r = subprocess.run([*kaggle_cmd(), *args], capture_output=capture, text=True, encoding="utf-8",
                       errors="replace", env=env)
    if check and r.returncode != 0:
        raise RuntimeError(f"kaggle {' '.join(args)} lỗi ({r.returncode}): {(r.stderr or r.stdout or '')[-800:]}")
    return r.stdout or ""


def owner(dry_run: bool = False) -> str:
    if os.environ.get("KAGGLE_OWNER"):
        return os.environ["KAGGLE_OWNER"]
    if dry_run:
        return "dry-run-owner"
    m = re.search(r"username:\s*(\S+)", kaggle("config", "view"))
    if not m or m.group(1) == "None":
        raise RuntimeError("không biết tài khoản Kaggle: đặt KAGGLE_OWNER hoặc đăng nhập Kaggle CLI")
    return m.group(1)


def ensure_key() -> Path:
    if not KEY.exists():
        KEY.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        subprocess.run(["ssh-keygen", "-t", "ed25519", "-N", "", "-C", "vicap-kaggle", "-f", str(KEY)], check=True)
        logger.info("đã tạo khoá {}", KEY)
    return KEY


def _platform_key() -> str:
    arch = {"amd64": "amd64", "x86_64": "amd64"}.get(platform.machine().lower(), platform.machine().lower())
    return f"{'windows' if os.name == 'nt' else platform.system().lower()}-{arch}"


def ensure_cloudflared() -> str:
    found = shutil.which("cloudflared")
    if found:
        return found
    key = _platform_key()
    if key not in CLOUDFLARED:
        raise RuntimeError(f"chưa ghim cloudflared cho {key}: tự cài (https://github.com/cloudflare/cloudflared)")
    name, sha = CLOUDFLARED[key]
    path = STATE / "bin" / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://github.com/cloudflare/cloudflared/releases/download/{CLOUDFLARED_VERSION}/{name}"
        logger.info("tải {}", url)
        urllib.request.urlretrieve(url, path)
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if got != sha:
            path.unlink()
            raise RuntimeError(f"sha256 cloudflared không khớp ({got})")
        path.chmod(0o755)
    return str(path)


# ── sinh kernel ──
def metadata(slug: str, code_file: str, gpu: bool, own: str) -> dict:
    return {
        "id": f"{own}/{slug}", "title": slug, "code_file": code_file, "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": gpu, "enable_tpu": False, "enable_internet": True,
        "dataset_sources": [f"{own}/{d}" for d in DATASETS],
        "kernel_sources": [f"{own}/{k}" for k in KERNEL_SOURCES], "competition_sources": [], "model_sources": [],
    }


def validate_metadata(meta: dict, folder: Path) -> None:
    need = {"id", "title", "code_file", "language", "kernel_type", "is_private", "enable_gpu", "enable_internet",
            "dataset_sources", "kernel_sources"}
    miss = need - set(meta)
    if miss:
        raise ValueError(f"kernel-metadata.json thiếu {sorted(miss)}")
    if not re.fullmatch(r"[\w-]+/[a-z0-9-]+", meta["id"]):
        raise ValueError(f"id không hợp lệ: {meta['id']}")
    if meta["kernel_type"] not in ("script", "notebook") or meta["language"] != "python":
        raise ValueError("kernel_type / language không hợp lệ")
    if not (folder / meta["code_file"]).exists():
        raise ValueError(f"không có {meta['code_file']}")
    if not meta["is_private"]:
        raise ValueError("kernel phải private (dữ liệu private)")


def write_kernel(folder: Path, code_name: str, code: str, meta: dict) -> Path:
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    (folder / code_name).write_text(code, encoding="utf-8")
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    validate_metadata(meta, folder)
    return folder


def ssh_kernel(gpu: bool, hours: float, own: str, dry_run: bool = False) -> Path:
    pub_path = Path(f"{KEY}.pub")
    if dry_run and not pub_path.exists():
        pub = "ssh-ed25519 AAAA-dry-run-placeholder vicap-kaggle"
    else:
        ensure_key()
        pub = pub_path.read_text().strip()
    cfg = {"pubkey": pub, "hours": hours, "port": 2222, "cloudflared_version": CLOUDFLARED_VERSION,
           "cloudflared_sha256": CLOUDFLARED["linux-amd64"][1]}
    src = (Path(__file__).parent / "kaggle_session.py").read_text(encoding="utf-8")
    code = src.replace("CONFIG = {}  # thay khi sinh kernel", f"CONFIG = {json.dumps(cfg)}", 1)
    if code == src:
        raise RuntimeError("không thấy dòng CONFIG trong kaggle_session.py")
    return write_kernel(STATE / "kernel-ssh", "vicap_ssh.py", code, metadata(SSH_KERNEL, "vicap_ssh.py", gpu, own))


BATCH_TEMPLATE = '''"""Job batch của ViCAP trên Kaggle: clone repo đúng commit rồi chạy CLI ``python -m model``."""
import os, shlex, subprocess, sys
REPO, SHA, STAGE = {repo!r}, {sha!r}, {stage!r}
def sh(c):
    print("$", c, flush=True)
    subprocess.run(c, shell=True, check=True)
sh(f"git clone -q {{REPO}} /root/ViCAP && cd /root/ViCAP && git checkout -q {{SHA}}")
sh("pip install -q " + " ".join({deps!r}))
os.chdir("/root/ViCAP")
env = dict(os.environ, PYTHONPATH="/root/ViCAP/src")
for part in STAGE.split(";"):
    cmd = [sys.executable, "-m", "model", *shlex.split(part), "-c", "configs/model/kaggle.yaml"]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)
'''


def git_out(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def batch_kernel(stage: str, gpu: bool, own: str, allow_dirty: bool = False) -> Path:
    sha = git_out("rev-parse", "HEAD")
    repo = git_out("remote", "get-url", "origin")
    if git_out("status", "--porcelain") and not allow_dirty:
        logger.warning("có thay đổi chưa commit: kernel batch chỉ thấy commit {} trên GitHub", sha[:8])
    if not repo.startswith("https://"):
        raise RuntimeError(f"remote origin phải là URL https công khai, nhận {repo}")
    code = BATCH_TEMPLATE.format(repo=repo, sha=sha, stage=stage, deps=REMOTE_DEPS)
    return write_kernel(STATE / "kernel-batch", "vicap_batch.py", code,
                        metadata(BATCH_KERNEL, "vicap_batch.py", gpu, own))


# ── phiên SSH ──
def write_ssh_config(host: str) -> Path:
    cf = ensure_cloudflared().replace("\\", "/")
    key = str(KEY).replace("\\", "/")
    known = str(STATE / "known_hosts").replace("\\", "/")
    stamp = time.strftime("%Y-%m-%d %H:%M")
    SSH_CONFIG.write_text(f"""# Sinh bởi `python -m model kaggle ssh-up` lúc {stamp}; hostname đổi mỗi phiên.
Host {HOST_ALIAS}
  HostName {host}
  User root
  IdentityFile "{key}"
  IdentitiesOnly yes
  StrictHostKeyChecking accept-new
  UserKnownHostsFile "{known}"
  ProxyCommand "{cf}" access ssh --hostname %h
  ServerAliveInterval 30
  ServerAliveCountMax 6
""", encoding="utf-8")
    return SSH_CONFIG


def ssh_base() -> list[str]:
    if not SSH_CONFIG.exists():
        raise RuntimeError("chưa có phiên: chạy `python -m model kaggle ssh-up` trước")
    return ["ssh", "-F", str(SSH_CONFIG), HOST_ALIAS]


def ssh_run(cmd: str, stdin: bytes | None = None, check: bool = True) -> int:
    r = subprocess.run([*ssh_base(), cmd], input=stdin, check=False)
    if check and r.returncode != 0:
        raise RuntimeError(f"ssh `{cmd}` lỗi ({r.returncode})")
    return r.returncode


def wait_host(slug: str, timeout: float) -> str:
    """Chờ kernel chạy rồi đọc log trực tiếp (``kernels logs -f``; log thường chỉ có khi kernel xong) tới khi có
    ``VICAP_SSH_HOST=…``. Kernel lỗi / xong sớm thì báo lỗi."""
    import threading

    rx = re.compile(r"VICAP_SSH_HOST=([a-z0-9-]+\.trycloudflare\.com)")
    t0, last = time.time(), ""
    while time.time() - t0 < timeout:
        status = kaggle("kernels", "status", slug, check=False)
        m = re.search(r'status "?(?:KernelWorkerStatus\.)?(\w+)', status)
        st = m.group(1).lower() if m else status.strip()[-60:]
        if st != last:
            logger.info("kernel {}: {}", slug, st)
            last = st
        if any(s in st for s in ("error", "cancel", "complete")):
            raise RuntimeError(f"kernel dừng ({st}) trước khi có hostname; xem `kaggle kernels logs {slug}`")
        if "running" in st:
            break
        time.sleep(10)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    proc = subprocess.Popen([*kaggle_cmd(), "kernels", "logs", "-f", slug], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", env=env)
    found: list[str] = []

    def reader():
        for line in proc.stdout:
            hit = rx.search(line)
            if hit:
                found.append(hit.group(1))
                return

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    th.join(max(30.0, timeout - (time.time() - t0)))
    proc.kill()
    if found:
        return found[0]
    raise TimeoutError(f"quá {timeout:.0f} s chưa thấy hostname; xem `kaggle kernels logs -f {slug}`")


def cmd_ssh_up(a) -> int:
    own = owner(a.dry_run)
    folder = ssh_kernel(a.gpu, a.hours, own, a.dry_run)
    if a.dry_run:
        print(f"[dry-run] kernel sinh ở {folder}")
        return 0
    ensure_cloudflared()
    slug = f"{own}/{SSH_KERNEL}"
    args = ["kernels", "push", "-p", str(folder), "-t", str(int(a.hours * 3600 + 900))]
    if a.gpu:
        args += ["--accelerator", GPU_ACCELERATOR]
    logger.info("push {} ({}, tối đa {:g} giờ)", slug, "GPU T4" if a.gpu else "CPU", a.hours)
    logger.info(kaggle(*args).strip())
    host = wait_host(slug, a.wait)
    cfg = write_ssh_config(host)
    (STATE / "session.json").write_text(json.dumps({"kernel": slug, "host": host, "gpu": a.gpu,
                                                    "started": time.strftime("%Y-%m-%dT%H:%M:%S")}),
                                        encoding="utf-8")
    print(f"\nPhiên sẵn sàng: ssh -F {cfg.relative_to(ROOT).as_posix()} {HOST_ALIAS}")
    print(f"VS Code Remote-SSH: thêm dòng `Include {cfg.as_posix()}` vào ~/.ssh/config rồi chọn host {HOST_ALIAS}")
    return 0


def tar_worktree() -> bytes:
    files = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=ROOT, capture_output=True,
                           check=True).stdout.decode().split("\0")
    buf = io.BytesIO()
    n = 0
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for f in files:
            p = ROOT / f
            if not f or SYNC_EXCLUDE.search(f) or not p.is_file() or p.stat().st_size > 20 * 2**20:
                continue
            tar.add(p, arcname=f)
            n += 1
    logger.info("đóng gói {} file ({:.1f} MB)", n, buf.tell() / 2**20)
    return buf.getvalue()


def cmd_sync(a) -> int:
    data = tar_worktree()
    ssh_run(f"rm -rf {REMOTE_DIR} && mkdir -p {REMOTE_DIR} && tar -xzf - -C {REMOTE_DIR}", stdin=data)
    if not a.no_deps:
        ssh_run(f"pip install -q {' '.join(REMOTE_DEPS)} 2>&1 | tail -3")
    ssh_run(f"grep -q 'PYTHONPATH={REMOTE_DIR}/src' ~/.bashrc || "
            f"sed -i '1i export PYTHONPATH={REMOTE_DIR}/src; cd {REMOTE_DIR} 2>/dev/null' ~/.bashrc")
    print(f"Đã gửi code vào {REMOTE_DIR}. Vào phiên: ssh -F {SSH_CONFIG.relative_to(ROOT).as_posix()} {HOST_ALIAS}")
    print("Ví dụ: cd /root/ViCAP && PYTHONPATH=src python -m model run rq1 -c configs/model/kaggle.yaml")
    return 0


def cmd_exec(a) -> int:
    return ssh_run(" ".join(a.command), check=False)


def cmd_ssh_down(a) -> int:
    ssh_run("touch /kaggle/working/STOP", check=False)
    sess = json.loads((STATE / "session.json").read_text(encoding="utf-8")) if (STATE / "session.json").exists() else {}
    slug = sess.get("kernel") or f"{owner()}/{SSH_KERNEL}"
    t0 = time.time()
    while time.time() - t0 < a.wait:
        st = kaggle("kernels", "status", slug, check=False)
        if "running" not in st.lower() and "queued" not in st.lower():
            logger.info(st.strip())
            break
        time.sleep(15)
    else:
        logger.warning("kernel chưa dừng sau {:.0f} s", a.wait)
    SSH_CONFIG.unlink(missing_ok=True)
    return 0


def cmd_status(a) -> int:
    own = owner()
    for k in (SSH_KERNEL, BATCH_KERNEL):
        print(kaggle("kernels", "status", f"{own}/{k}", check=False).strip())
    return 0


def cmd_pull(a) -> int:
    slug = a.kernel or f"{owner()}/{SSH_KERNEL}"
    out = Path(a.out) if a.out else ROOT / "data" / "model" / "runs" / f"kaggle-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    logger.info(kaggle("kernels", "output", slug, "-p", str(out)).strip()[-500:])
    print(f"output -> {out}")
    return 0


# file nhỏ đủ cho lộ trình A (dựng bảng từ kết quả đã lưu) trên máy local; --full: tải cả dataset
SMALL_FILES = {"tiktok-multilabel-content": ["dataset.csv", "label_list.json"],
               "tiktok-frames-v1": ["video_frames/frames_manifest.csv"], "tiktok-audio-v1": ["audio_index.csv"]}


def cmd_fetch_data(a) -> int:
    """Tải dữ liệu private về ``data/model/input`` (cần được chủ dataset cấp quyền) và output notebook cũ (cache npz,
    transcript, OCR, ``ablation_out.pkl``, ``cv_folds_bal.json``) về ``data/model/cache``."""
    own = owner()
    inp = ROOT / "data" / "model" / "input"
    for ds, files in SMALL_FILES.items():
        dest = inp / ds
        dest.mkdir(parents=True, exist_ok=True)
        if a.full:
            logger.info(kaggle("datasets", "download", f"{own}/{ds}", "-p", str(dest), "--unzip").strip()[-300:])
            continue
        for f in files:
            out = kaggle("datasets", "download", f"{own}/{ds}", "-f", f, "-p", str(dest), check=False)
            logger.info("{}/{}: {}", ds, f, out.strip()[-120:])
            z = dest / f"{Path(f).name}.zip"
            if z.exists():
                shutil.unpack_archive(z, dest)
                z.unlink()
    if not a.no_cache:
        cache = ROOT / "data" / "model" / "cache"
        cache.mkdir(parents=True, exist_ok=True)
        for k in KERNEL_SOURCES:
            logger.info(kaggle("kernels", "output", f"{own}/{k}", "-p", str(cache)).strip()[-300:])
    print(f"dữ liệu -> {inp}" + ("" if a.no_cache else f" | cache -> {ROOT / 'data' / 'model' / 'cache'}"))
    return 0


def cmd_push(a) -> int:
    own = owner(a.dry_run)
    folder = batch_kernel(a.stage, a.gpu, own, allow_dirty=a.dry_run)
    if a.dry_run:
        print(f"[dry-run] kernel sinh ở {folder}")
        return 0
    args = ["kernels", "push", "-p", str(folder)]
    if a.gpu:
        args += ["--accelerator", GPU_ACCELERATOR]
    logger.info(kaggle(*args).strip())
    print(f"theo dõi: kaggle kernels logs -f {own}/{BATCH_KERNEL}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m model kaggle", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ssh-up", help="mở phiên SSH trên Kaggle")
    p.add_argument("--gpu", action="store_true", help="GPU T4 (tốn quota GPU)")
    p.add_argument("--hours", type=float, default=2.0, help="tự tắt sau số giờ này")
    p.add_argument("--wait", type=float, default=1800,
                   help="số giây chờ kernel in hostname (GPU có thể phải xếp hàng QUEUED vài phút)")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_ssh_up)
    p = sub.add_parser("sync", help="gửi code đang có trên máy lên phiên")
    p.add_argument("--no-deps", action="store_true")
    p.set_defaults(fn=cmd_sync)
    p = sub.add_parser("exec", help="chạy một lệnh trong phiên")
    p.add_argument("command", nargs=argparse.REMAINDER)
    p.set_defaults(fn=cmd_exec)
    p = sub.add_parser("ssh-down", help="tắt phiên (output thành version của kernel)")
    p.add_argument("--wait", type=float, default=600)
    p.set_defaults(fn=cmd_ssh_down)
    p = sub.add_parser("status", help="trạng thái kernel")
    p.set_defaults(fn=cmd_status)
    p = sub.add_parser("pull", help="tải output kernel")
    p.add_argument("--kernel", help="owner/slug (mặc định: kernel SSH)")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_pull)
    p = sub.add_parser("fetch-data", help="tải dữ liệu private + output notebook cũ về máy")
    p.add_argument("--full", action="store_true", help="tải toàn bộ dataset (frames, audio: vài GB)")
    p.add_argument("--no-cache", action="store_true", help="không tải output notebook cũ")
    p.set_defaults(fn=cmd_fetch_data)
    p = sub.add_parser("push", help="chạy batch không SSH")
    p.add_argument("--stage", default="run all", help='lệnh CLI, nhiều lệnh cách nhau bằng ";", vd. "run all; final"')
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_push)
    a = ap.parse_args(argv)
    return int(a.fn(a) or 0)
