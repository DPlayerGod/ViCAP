# Chạy trên Kaggle (lộ trình C)

Kaggle cho GPU T4 miễn phí theo quota tuần, và dataset private của luận văn đã nằm trên Kaggle. Có ba cách chạy,
cùng gọi một CLI `python -m model` với `configs/model/kaggle.yaml`:

| Cách | Khi nào | Code chạy là |
|---|---|---|
| **Phiên SSH** (`make kaggle-ssh-up`) | Phát triển, thử nghiệm, chạy từng mục; dùng được VS Code Remote-SSH | code đang có trên máy (kể cả chưa commit), gửi bằng `make kaggle-sync` |
| **Job batch** (`make kaggle-push`) | Chạy dài, không cần ngồi theo dõi | commit đã push lên GitHub |
| **Web Kaggle** ([notebooks/kaggle_runner.ipynb](../notebooks/kaggle_runner.ipynb)) | Muốn bấm tay trên giao diện | nhánh / commit ghi trong notebook |

## Chuẩn bị (một lần)

1. Tài khoản Kaggle **đã xác minh số điện thoại** (kernel cần bật Internet để cài gói và mở tunnel).
2. Kaggle CLI ≥ 2 và token: `uv sync --extra model-extra` (hoặc `pip install kaggle`), tạo token ở
   *Kaggle → Settings → API*, đặt vào `~/.kaggle/`. Lệnh `kaggle` không có trên PATH thì đặt biến `KAGGLE_CLI`
   trỏ tới nó.
3. Được chủ dữ liệu cấp quyền 3 dataset private (`tiktok-multilabel-content`, `tiktok-audio-v1`,
   `tiktok-frames-v1`) và notebook `mainnotebook` (output cũ: cache embedding, `ablation_out.pkl`). Dataset nằm ở
   tài khoản khác thì đặt `KAGGLE_OWNER=<chủ dataset>`.
4. `ssh` (OpenSSH, Windows 10+ có sẵn). Khoá `~/.ssh/vicap_kaggle_ed25519` được tạo ở lần `ssh-up` đầu;
   `cloudflared` tự tải đúng phiên bản ghim (kiểm sha256) vào `data/model/kaggle/bin/`.

## Phiên SSH

```bash
make kaggle-ssh-up                 # CPU, tự tắt sau HOURS=2 giờ; GPU: make kaggle-ssh-up GPU=1
make kaggle-sync                   # gửi code lên /root/ViCAP + cài gói còn thiếu
ssh -F data/model/kaggle/ssh_config vicap-kaggle
#   (trong phiên) python -m model run rq1 -c configs/model/kaggle.yaml
make kaggle-exec CMD="nvidia-smi"  # hoặc chạy một lệnh từ máy
make kaggle-ssh-down               # tắt phiên; /kaggle/working thành output version của kernel
make kaggle-pull                   # tải output về data/model/runs/kaggle-<thời điểm>
```

```mermaid
sequenceDiagram
  participant L as Máy local
  participant K as Kaggle API
  participant N as Kernel vicap-ssh
  participant C as Cloudflare
  L->>K: kernels push (script + public key, Internet bật)
  K->>N: chạy kaggle_session.py
  N->>N: cài sshd (chỉ nghe 127.0.0.1, chỉ nhận khoá)
  N->>C: cloudflared tunnel --url ssh://localhost:2222
  C-->>N: hostname *.trycloudflare.com
  N-->>L: in VICAP_SSH_HOST=… ra log (đọc bằng kernels logs -f)
  L->>L: ghi data/model/kaggle/ssh_config
  L->>C: ssh (ProxyCommand cloudflared access ssh)
  C->>N: sshd
  L->>N: ssh-down: touch STOP
  N->>N: tắt sshd + tunnel, ghi vicap_ssh_session.json, kết thúc
```

**Cách hoạt động** ([model/kaggle.py](../model/kaggle.py), [model/kaggle_session.py](../model/kaggle_session.py)):

- Kaggle không có SSH chính thức. `ssh-up` push một kernel script; script cài `openssh-server`, cấu hình chỉ nghe
  `127.0.0.1:2222`, tắt đăng nhập bằng mật khẩu, chỉ nhận public key được nhúng lúc push (private key không rời máy
  bạn). Sau đó script mở Cloudflare quick tunnel (không cần tài khoản Cloudflare) và in hostname ra log.
- `ssh-up` đọc log trực tiếp bằng `kaggle kernels logs -f` (log thường chỉ có khi kernel đã xong) tới khi thấy
  hostname, rồi ghi `data/model/kaggle/ssh_config`. Hostname đổi mỗi phiên, file được ghi lại mỗi lần.
- Kernel tự dừng khi có file `/kaggle/working/STOP` (do `ssh-down` tạo) hoặc hết `HOURS`, để không đốt quota.
- `sync` gửi `git ls-files` (tracked + untracked, theo `.gitignore`) qua `tar | ssh`, loại thêm `.env`, `data/`,
  `models/`, `*.pt`, `*.npz`, `*.pkl`.

**VS Code Remote-SSH**: thêm vào đầu `~/.ssh/config` dòng `Include <đường dẫn tuyệt đối tới repo>/data/model/kaggle/ssh_config`,
rồi chọn host `vicap-kaggle`.

## Job batch

```bash
git push                                         # kernel clone repo theo commit hiện tại trên GitHub
make kaggle-push STAGE="run all; final; export" GPU=1
make kaggle-status
make kaggle-pull                                 # sau khi kernel xong (mặc định kéo kernel SSH: dùng --kernel)
python -m model kaggle push --dry-run            # chỉ sinh thư mục kernel + kiểm kernel-metadata.json
```

`STAGE` là các lệnh CLI cách nhau bằng `;`. Có thay đổi chưa commit thì lệnh cảnh báo, vì kernel chỉ thấy commit
đã push.

## Cache giữa các lần chạy

- Kernel nhận output của `mainnotebook` làm input (`kernel_sources`), nên cache embedding `.npz`, transcript, OCR,
  `ablation_out.pkl` và `cv_folds_bal.json` được dùng lại, không phải tính lại.
- `copy_cache_to_work: true` (trong `kaggle.yaml`) chép cache sang `/kaggle/working`, để output version mới mang
  theo đủ cache cho lần sau.
- `ablation_out.pkl` chỉ được dùng khi `folds_hash` khớp (cùng fold), nên không lẫn kết quả của fold khác.

## Đã kiểm tra (12/2026)

Phiên CPU, chạy thật từ máy Windows:

| Bước | Kết quả |
|---|---|
| `ssh-up` | Kernel in hostname khoảng 15 giây sau khi chạy (chưa tính thời gian xếp hàng) |
| `ssh … vicap-kaggle` | Vào được bằng root: Python 3.13, 4 CPU, 31 GB RAM, thấy đủ 3 dataset ở `/kaggle/input` |
| `sync` | Gửi code (khoảng 9 MB), không gửi `.env`, `data/` |
| Trên phiên | `python -m model toy` qua; `run rq1` không train trên dữ liệu thật: `folds_hash = affff8f4fe`, nạp 155 kết quả đã lưu, 11/11 CSV khớp output notebook |
| `ssh-down` | Kernel sang COMPLETE sau khoảng 1 phút; `pull` tải được output |

Chưa kiểm: VS Code Remote-SSH qua `Include`.

## Lưu ý

- Kernel GPU có thể phải **xếp hàng lâu**: lần thử phiên GPU 15 phút đã nằm ở trạng thái QUEUED hơn 30 phút. Dùng
  `--wait` (giây) của `ssh-up` để chờ lâu hơn, và `make kaggle-status` để xem.
- Tunnel mất khi kernel dừng. Một số tool cộng đồng cảnh báo Kaggle có thể hạn chế tunnel ra ngoài; tự kiểm điều
  khoản hiện hành của Kaggle trước khi dùng, và không để phiên mở khi không dùng.
- Kernel để private. Output (`/kaggle/working`) có thể chứa dữ liệu private: không chia sẻ kernel công khai.
