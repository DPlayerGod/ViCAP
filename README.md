# ViCAP

ViCAP phân loại nội dung video TikTok tiếng Việt theo 20 nhãn (đa nhãn) rồi dựng hồ sơ nội dung cho từng creator.
Repo gồm hai phần, dùng chung một bộ code trích đặc trưng:

- **Huấn luyện và thực nghiệm** ([model/](model/)): tách từ notebook Kaggle của khoá luận. Từ dữ liệu đã gán nhãn
  tạo ra mọi bảng số, hình và mô hình cuối P1.
- **Hệ thống xử lý theo lô** ([src/vicap/](src/vicap/), [dags/](dags/), [infra/](infra/), [apps/](apps/)): mỗi ngày
  thu thập video mới, chạy P1, cập nhật hồ sơ creator và đưa lên web.

![Kiến trúc hệ thống ViCAP](docs/images/vicap_arch.png)

Luồng dữ liệu: crawler (yt-dlp) → Kafka → Bronze (Iceberg) → Silver (Spark) → trích đặc trưng trên GPU (PhoWhisper,
PhoBERT, SigLIP2) → P1 → Gold (hồ sơ creator) → ClickHouse → web app. Airflow điều phối theo lô hằng ngày; MinIO lưu
file, MLflow quản lý phiên bản mô hình. Chi tiết: [docs/architecture.md](docs/architecture.md).

## Mô hình P1 và kết quả

P1 chiếu embedding text (PhoBERT trên caption, hashtag và lời nói) và embedding hình (SigLIP2 trên 8 khung hình) về
cùng không gian bằng một lớp tuyến tính, căn hai không gian bằng InfoNCE (λ = 0,1), rồi phân loại đa nhãn.

![Kiến trúc mô hình P1](docs/images/p1_arch.png)

Dữ liệu: 2.107 video có nhãn của 168 creator, 20 nhãn. Đánh giá bằng CV 5 fold theo creator (creator ở tập test
không xuất hiện khi train), mỗi fold 3 seed. Nguồn: `overall_metrics.csv` (`python -m model run overall`).

| Mô hình | macro-F1 [CI95] | micro-F1 [CI95] | Hamming loss |
|---|---|---|---|
| P1: chiếu tuyến tính + InfoNCE, λ = 0,1 (mô hình cuối) | 0,7716 [0,719; 0,793] | 0,7691 [0,726; 0,810] | 0,0249 |
| A: ghép thô (baseline) | 0,7722 [0,724; 0,793] | 0,7676 [0,723; 0,810] | 0,0243 |

Hai dòng trên tính trên dự đoán OOF gộp của cả 2.107 video. Kết quả chính của luận văn là trung bình ± độ lệch chuẩn
của 15 lần chạy: P1 đạt macro-F1 **0,756 ± 0,034**, A đạt 0,760 ± 0,033 (`rq1_creator.csv`, `rq2_creator.csv`). Hai
mô hình ngang nhau về macro-F1. P1 được chọn vì xác suất tốt hơn trên CV theo creator: Brier 0,0169 so với 0,0194,
NLL 0,0656 so với 0,0722, mAP 0,834 so với 0,801 (`rq4_calibration.csv`, bảng `tab:c5-calib`).

Bảng / hình nào của luận văn ra từ file và lệnh nào: [docs/results-map.md](docs/results-map.md).

## Tái lập

Dữ liệu (video, caption, nhãn) là **private**: nằm trong 3 dataset Kaggle riêng, cần được chủ dataset cấp quyền
([docs/data.md](docs/data.md)). Không có dữ liệu vẫn chạy được lộ trình 0.

| Lộ trình | Làm gì | Cần | Thời gian đo được |
|---|---|---|---|
| **0. Dữ liệu giả** | Chạy toàn bộ pipeline trên dữ liệu sinh ngẫu nhiên, kiểm code chạy được | CPU | 4 phút 23 giây (CPU local) |
| **A. Tái tạo bảng** | Dựng lại mọi CSV / hình từ kết quả CV đã lưu (`ablation_out.pkl`), không train | quyền dữ liệu, CPU | 4 phút 24 giây (CPU local) |
| **B. Train lại** | Train lại cấu hình từ embedding đã cache rồi so với kết quả đã lưu | quyền dữ liệu, nên có GPU | [docs/reproduce.md](docs/reproduce.md) |
| **C. Trên Kaggle** | Chạy toàn bộ (kể cả trích đặc trưng) trên GPU Kaggle, bằng job batch hoặc phiên SSH | tài khoản Kaggle | [docs/kaggle.md](docs/kaggle.md) |
| **D. Hệ thống** | Dựng toàn bộ hạ tầng bằng Docker, chạy DAG hằng ngày | Docker, GPU NVIDIA | [docs/operations.md](docs/operations.md) |

Đã kiểm: lộ trình A cho 69/69 file CSV khớp từng ô với output của notebook; `fit_predict` của `model/` cho logit
trùng tuyệt đối với code notebook trên cùng CPU (60/60 lần train). Chi tiết và phần chưa kiểm:
[docs/reproduce.md](docs/reproduce.md).

```bash
uv sync --extra model --extra dev          # Python ≥ 3.11, uv: https://docs.astral.sh/uv/
make train-toy                             # lộ trình 0

# lộ trình A (cần quyền dữ liệu; Kaggle CLI + token ở ~/.kaggle)
make train-data                            # tải file nhỏ + output notebook (cache, ablation_out.pkl)
make train-check-data                      # so sha256 với configs/model/data_manifest.json
make train-run SET="allow_train=false"     # mọi mục thực nghiệm, không train
make train-verify                          # so từng ô CSV với output notebook
```

## Cấu trúc repo

```
model/        huấn luyện + thực nghiệm (python -m model)
src/vicap/    package của hệ thống: crawl, Bronze/Silver/Gold, đặc trưng, P1, API
dags/         DAG Airflow (daily_pipeline, infra_smoke)
infra/        Dockerfile + cấu hình từng dịch vụ
apps/         web app: backend FastAPI + frontend React
configs/      danh sách creator, config huấn luyện
notebooks/    notebook gốc (đã xoá output) + notebook chạy trên Kaggle
scripts/      render sơ đồ, script gốc dựng dataset (đối chiếu)
tests/        pytest: unit, integration, spark, model
docs/         tài liệu + sơ đồ (mục lục: docs/README.md)
```

Mỗi thư mục có README ngắn. `model/` (code huấn luyện) khác `models/` (checkpoint như `final_model.pt`, không đưa
lên git).

## Phát triển

```bash
uv sync --extra dev --extra api --extra media --extra model
make lint                                  # ruff
make test                                  # pytest, bỏ test cần dịch vụ docker
make ci-local                              # lint, test, pipeline dữ liệu giả, Kaggle dry-run: chạy trước khi push
uvx pre-commit install                     # ruff, nbstripout, gitleaks… trước mỗi commit
```

CI hiện chạy trên máy (`make ci-local` + pre-commit); workflow GitHub Actions có sẵn trong `.github/workflows/`
nhưng đang tắt. Chi tiết và gợi ý CD: [docs/ci-cd.md](docs/ci-cd.md).

Repo public nhưng dữ liệu private: không commit dữ liệu, `.env`, notebook còn output hay ảnh chụp có creator thật.
