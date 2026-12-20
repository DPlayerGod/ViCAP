# dags/: DAG Airflow

Mỗi task chỉ gọi một hàm trong `vicap.pipelines`; logic nằm ở [src/vicap/](../src/vicap/).

- [daily_pipeline.py](daily_pipeline.py): chạy `@daily`, crawl → bronze → silver_clean → media → asr → embed →
  predict → profile → load_clickhouse → quality_check. Các bước GPU chạy trong image gpu-worker.
- [infra_smoke.py](infra_smoke.py): chạy tay để kiểm hạ tầng.

Chạy: `make up-daily` rồi `make dag-trigger` (hoặc UI http://localhost:8080). Chi tiết:
[docs/operations.md](../docs/operations.md).
