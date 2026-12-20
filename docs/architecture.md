# Kiến trúc

## Hệ thống

![Kiến trúc hệ thống ViCAP](images/vicap_arch.png)

Bốn khối, chạy theo lô mỗi ngày dưới sự điều phối của Airflow (DAG `daily_pipeline`):

1. **Thu thập**: crawler yt-dlp lấy video mới của các creator trong `configs/creators.txt`, đẩy file lên MinIO
   (`raw/`) và message lên Kafka.
2. **Xử lý và lưu trữ**: data lake Iceberg trên MinIO theo ba tầng. Bronze giữ bản thô; Silver làm sạch, khử trùng,
   tách 8 ảnh + audio, chép lời (PhoWhisper); Gold giữ embedding PhoBERT + SigLIP2. Mỗi bước kiểm chất lượng; dòng
   lỗi vào `ops.quarantine` thay vì làm hỏng cả lô.
3. **Suy luận**: P1 (lấy từ MLflow, alias `@champion`) cho xác suất 20 nhãn mỗi video; Spark tổng hợp thành hồ sơ
   creator và lịch sử hồ sơ.
4. **Khai thác**: ClickHouse nạp các bảng Gold; web app (FastAPI + React) đọc ClickHouse.

Chi tiết lệnh và luồng bảng: [operations.md](operations.md).

## Mô hình P1

![Kiến trúc mô hình P1](images/p1_arch.png)

- **Encoder cố định** (không train, tính một lần rồi cache `.npz`):
  - text: PhoBERT trung bình token của caption + hashtag (768) ghép PhoBERT của transcript PhoWhisper theo đoạn
    (768), thành `x_t` 1536 chiều;
  - hình: SigLIP2 trung bình 8 ảnh (ảnh bìa + 7 frame), `x_v` 768 chiều.
- **Phần train** (P1 = TwoTower `concat`, `proj_layers=1`):
  - mỗi nhánh z-score rồi Linear xuống 256, LayerNorm;
  - ghép `[z_t; z_v]` 512 chiều → MLP 256 (ReLU, dropout 0,2) → 20 logit;
  - loss: BCE có `pos_weight` + 0,1 × InfoNCE (τ = 0,1) giữa hai nhánh đã chuẩn hoá L2.
- **Quyết định**: nhãn `j` được gán khi `p_j ≥ θ` (θ tune trên tập val), luôn có ít nhất 1 nhãn.

Code: [model/nets.py](../model/nets.py) (`TwoTower`), [model/losses.py](../model/losses.py) (`info_nce`),
[model/metrics.py](../model/metrics.py) (`tune_global`, `decide`). Bản đóng gói để serve:
[src/vicap/model/kltn_model.py](../src/vicap/model/kltn_model.py).

## Huấn luyện ↔ hệ thống: dùng chung đặc trưng

```mermaid
flowchart TB
  subgraph shared["src/vicap/features (dùng chung)"]
    ASR["asr: PhoWhisper"]
    TXT["text: PhoBert, word_segment"]
    IMG["image: SigLip"]
  end
  subgraph train["model/ (huấn luyện)"]
    F["features/*"] --> CV["train + store (CV)"] --> EXP["experiments/*"]
    CV --> FIN["final.py → final_model.pt"]
  end
  subgraph serve["hệ thống"]
    EMB["pipelines.embed"] --> PRED["pipelines.predict"]
  end
  F --> ASR & TXT & IMG
  EMB --> ASR & TXT & IMG
  FIN -->|"kltn_model.load (kiểm sai lệch < 1e-4)"| KM["src/vicap/model/kltn_model.py"]
  KM --> PRED
```

`final.py` sau khi train nạp lại checkpoint bằng chính `vicap.model.kltn_model` mà hệ thống dùng, và dừng nếu xác
suất lệch với lúc train từ 1e-4 trở lên.

## Bên trong `model/`

```mermaid
flowchart LR
  CFG["config + paths"] --> CTX["context.build_ctx → Ctx"]
  DATA["data"] --> CTX
  FEAT["features/"] --> CTX
  FOLDS["folds"] --> CTX
  STORE["store (ablation_out.pkl)"] --> CTX
  CTX --> EXP["experiments/* run(ctx)"]
  SPECS["specs (tên + spec cấu hình)"] --> EXP
  TRAIN["train.fit_predict"] --> STORE
  NETS["nets, losses"] --> TRAIN
  STATS["stats (Wilcoxon + Holm, bootstrap)"] --> EXP
  EXP --> OUT["CSV / PNG trong work_dir"]
```

- `Ctx` thay cho biến toàn cục của notebook: config, dữ liệu, đặc trưng, fold, kết quả CV và thư mục output.
- `store.run_cv` chỉ train cấu hình chưa có trong `ablation_out.pkl`; tên cấu hình là khoá, nên đổi định nghĩa
  cấu hình thì phải đổi tên.
- Mỗi lần chạy ghi `run_manifest.json`: lệnh, git sha, phiên bản thư viện, thiết bị, config và trạng thái từng mục.

Chi tiết từng file: [model/README.md](../model/README.md).
