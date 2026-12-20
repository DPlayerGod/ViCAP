# infra/: Dockerfile và cấu hình dịch vụ

Dùng bởi [docker-compose.yml](../docker-compose.yml). Mỗi thư mục con là một dịch vụ: `airflow/`, `gpu_worker/`,
`mlflow/`, `postgres/`, `minio/`, `kafka/`, `clickhouse/`. Lý do ghim phiên bản được ghi trong từng Dockerfile.

Mật khẩu lấy từ `.env` (mẫu: [.env.example](../.env.example)); thiếu biến thì compose báo lỗi.

Dựng và chạy: [docs/operations.md](../docs/operations.md).
