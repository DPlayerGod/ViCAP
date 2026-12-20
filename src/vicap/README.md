# src/vicap/: package của hệ thống

Mỗi task của DAG Airflow gọi một hàm trong `vicap.pipelines`. `model/` dùng lại `vicap.features` và
`vicap.model.kltn_model`.

| Package | Nội dung |
|---|---|
| `pipelines/` | điểm vào từng bước: crawl, bronze, silver, media, asr, embed, predict, profile, load_clickhouse, quality_check |
| `ingestion/`, `bronze/`, `silver/`, `gold/` | crawler yt-dlp → Kafka → Bronze → Silver → hồ sơ creator |
| `features/`, `model/` | đặc trưng (PhoWhisper, PhoBERT, SigLIP2) và mô hình P1, dùng chung với huấn luyện |
| `iceberg/`, `storage/`, `clickhouse/`, `spark/` | truy cập lakehouse, MinIO, ClickHouse, Spark |
| `quality/` | kiểm chất lượng dữ liệu, cách ly dòng lỗi |
| `api/` | FastAPI cho web app |
| `config.py`, `tools/`, `utils/` | cấu hình từ `.env`, công cụ vận hành, tiện ích |

Cách chạy: [docs/operations.md](../../docs/operations.md).
