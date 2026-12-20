# tests/

| Nhóm | Cần gì | Chạy |
|---|---|---|
| Unit | không cần dịch vụ | `make test` |
| `integration` | dịch vụ docker-compose | `make test-integration` |
| `spark` | container Airflow | `make test-spark` |
| `model/` | extra `model` (torch), dữ liệu giả | `uv run pytest tests/model` |

CI chạy unit và `model/` trên mỗi PR.
