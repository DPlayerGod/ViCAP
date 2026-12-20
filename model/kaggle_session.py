"""Script chạy BÊN TRONG kernel Kaggle để mở một phiên SSH (``python -m model kaggle ssh-up`` sinh và push nó).

Chỉ dùng thư viện chuẩn: kernel chưa có code của repo. ``model/kaggle.py`` chép file này thành ``vicap_ssh.py`` và thay
dòng ``CONFIG = {}`` bằng cấu hình thật (public key, số giờ, phiên bản cloudflared).

1. Cài ``openssh-server``; sshd chỉ nghe ở 127.0.0.1, chỉ nhận khoá (không mật khẩu), root đăng nhập bằng khoá.
   ``authorized_keys`` = public key nhúng lúc push (public key không phải bí mật; khoá riêng chỉ nằm trên máy bạn).
2. Ghi biến môi trường của kernel (PATH, CUDA, …; bỏ biến có TOKEN / SECRET / KEY) cho phiên SSH, để ``python`` và
   GPU trong SSH giống hệt notebook.
3. Tải ``cloudflared`` đúng phiên bản ghim, kiểm sha256, mở quick tunnel ``ssh://localhost:<port>`` (không cần tài
   khoản Cloudflare) rồi in ``VICAP_SSH_HOST=<tên>.trycloudflare.com`` ra log.
4. Chờ tới khi có file ``/kaggle/working/STOP`` hoặc hết ``hours`` giờ, rồi tắt tunnel + sshd. Output trong
   ``/kaggle/working`` được Kaggle lưu thành version của kernel.
"""

import hashlib
import json
import os
import re
import subprocess
import time
import urllib.request

CONFIG = {}  # thay khi sinh kernel

WORK = "/kaggle/working"
STOP = os.path.join(WORK, "STOP")
LOG = "/tmp/cloudflared.log"
SSHD_CONF = "/etc/ssh/vicap_sshd_config"
ENV_SKIP = re.compile(r"TOKEN|SECRET|KEY|PASSWORD|CREDENTIAL", re.I)


def say(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def sh(cmd):
    say("$ " + cmd)
    subprocess.run(cmd, shell=True, check=True)


def setup_sshd(pubkey, port):
    sh("apt-get update -qq >/dev/null && "
       "DEBIAN_FRONTEND=noninteractive apt-get install -y -qq openssh-server >/dev/null")
    os.makedirs("/root/.ssh", mode=0o700, exist_ok=True)
    with open("/root/.ssh/authorized_keys", "w") as f:
        f.write(pubkey.strip() + "\n")
    os.chmod("/root/.ssh/authorized_keys", 0o600)
    # môi trường của kernel cho phiên SSH (sshd đọc ~/.ssh/environment khi PermitUserEnvironment yes)
    with open("/root/.ssh/environment", "w") as f:
        for k, v in sorted(os.environ.items()):
            if not ENV_SKIP.search(k) and "\n" not in v:
                f.write(f"{k}={v}\n")
    os.makedirs("/run/sshd", exist_ok=True)
    with open(SSHD_CONF, "w") as f:
        f.write(f"""Port {port}
ListenAddress 127.0.0.1
PermitRootLogin prohibit-password
PubkeyAuthentication yes
PasswordAuthentication no
KbdInteractiveAuthentication no
AuthorizedKeysFile .ssh/authorized_keys
PermitUserEnvironment yes
AllowTcpForwarding yes
X11Forwarding no
PrintMotd no
ClientAliveInterval 30
Subsystem sftp /usr/lib/openssh/sftp-server
""")
    sh("ssh-keygen -A >/dev/null")
    sh(f"/usr/sbin/sshd -t -f {SSHD_CONF}")
    sh(f"/usr/sbin/sshd -f {SSHD_CONF}")


def get_cloudflared(version, sha256):
    url = f"https://github.com/cloudflare/cloudflared/releases/download/{version}/cloudflared-linux-amd64"
    path = "/usr/local/bin/cloudflared"
    say(f"tải cloudflared {version}")
    urllib.request.urlretrieve(url, path)
    with open(path, "rb") as f:
        got = hashlib.sha256(f.read()).hexdigest()
    if got != sha256:
        raise SystemExit(f"sha256 cloudflared không khớp: {got} != {sha256}")
    os.chmod(path, 0o755)
    return path


def start_tunnel(binary, port, timeout=180):
    log = open(LOG, "w")
    proc = subprocess.Popen([binary, "tunnel", "--no-autoupdate", "--url", f"ssh://localhost:{port}"],
                            stdout=log, stderr=subprocess.STDOUT)
    rx = re.compile(r"https://([a-z0-9-]+\.trycloudflare\.com)")
    t0 = time.time()
    while time.time() - t0 < timeout:
        time.sleep(2)
        if proc.poll() is not None:
            break
        m = rx.search(open(LOG).read())
        if m:
            return proc, m.group(1)
    print(open(LOG).read()[-3000:], flush=True)
    raise SystemExit("cloudflared không trả hostname (Internet của kernel đã bật chưa?)")


def gpu_info():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        return out or "không có"
    except (OSError, subprocess.SubprocessError):
        return "không có"


def main():
    cfg = CONFIG
    port = int(cfg.get("port", 2222))
    hours = float(cfg.get("hours", 2))
    say(f"GPU: {gpu_info()} | dataset: {sorted(os.listdir('/kaggle/input')) if os.path.isdir('/kaggle/input') else []}")
    setup_sshd(cfg["pubkey"], port)
    binary = get_cloudflared(cfg["cloudflared_version"], cfg["cloudflared_sha256"])
    proc, host = start_tunnel(binary, port)
    say(f"VICAP_SSH_HOST={host}")
    say(f"phiên mở tối đa {hours:g} giờ; dừng sớm: touch {STOP} (make kaggle-ssh-down)")
    deadline = time.time() + hours * 3600
    last = 0.0
    while time.time() < deadline and not os.path.exists(STOP):
        if proc.poll() is not None:  # tunnel rớt: mở lại, in hostname mới
            proc, host = start_tunnel(binary, port)
            say(f"VICAP_SSH_HOST={host}")
        if time.time() - last > 600:
            say(f"còn {(deadline - time.time()) / 60:.0f} phút")
            last = time.time()
        time.sleep(10)
    say("dừng phiên: " + ("có STOP" if os.path.exists(STOP) else "hết giờ"))
    proc.terminate()
    subprocess.run("pkill -f vicap_sshd_config", shell=True)
    if os.path.exists(STOP):
        os.remove(STOP)
    with open(os.path.join(WORK, "vicap_ssh_session.json"), "w") as f:
        json.dump({"host": host, "ended": time.strftime("%Y-%m-%dT%H:%M:%S")}, f)
    say("VICAP_SSH_DONE")


if __name__ == "__main__":
    main()
