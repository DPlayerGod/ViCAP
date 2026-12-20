# model/: huấn luyện và thực nghiệm

Tách từ notebook Kaggle của khoá luận ([notebooks/archive/](../notebooks/archive/)). Tạo ra mọi bảng số, hình và
mô hình cuối P1. Cùng một CLI chạy trên máy local, job batch Kaggle và phiên SSH; chỉ config khác nhau.

```bash
uv sync --extra model
python -m model --help
python -m model run all -c configs/model/local.yaml --set allow_train=false
```

| Lệnh | Làm gì |
|---|---|
| `features`, `folds` | trích / nạp đặc trưng (cache `.npz`), tạo / nạp fold CV |
| `run <mục …> \| all` | chạy mục thực nghiệm theo thứ tự notebook |
| `final`, `export` | mô hình cuối `final_model.pt`, dự đoán OOF `video_predictions.csv` |
| `retrain`, `verify`, `check-data` | kiểm tái lập, so output, kiểm sha256 dữ liệu |
| `toy` | toàn bộ pipeline trên dữ liệu giả |
| `kaggle <lệnh>` | chạy trên Kaggle ([docs/kaggle.md](../docs/kaggle.md)) |

Code chính: `train.py` (`fit_predict`), `nets.py`, `losses.py`, `metrics.py`, `stats.py`, `specs.py` (mọi cấu hình),
`experiments/` (mỗi mục notebook một file). Bảng cell notebook ↔ module: [notebooks/README.md](../notebooks/README.md).

Lưu ý:
- Tên cấu hình là khoá của `ablation_out.pkl`: đổi định nghĩa thì phải đổi tên.
- Kết quả cũ chỉ được dùng lại khi `folds_hash` khớp.
- Thêm thực nghiệm: tạo `experiments/<tên>.py` có `run(ctx)`, thêm vào `ORDER` trong `experiments/__init__.py`,
  kiểm bằng `python -m model toy <tên>`.
