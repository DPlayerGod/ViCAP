# Vận hành hệ thống (lộ trình D)

Chạy hạ tầng và pipeline hằng ngày trên máy có Docker. Kiến trúc: [architecture.md](architecture.md).

## Cài đặt

```bash
uv sync --extra dev --extra crawler   # thêm --extra spark / gpu khi cần ([airflow] chỉ cài trong image)
cp .env.example .env                    # điền mọi ô trống (mật khẩu chỉ chữ + số); không commit .env
```

Cần Docker Desktop. Trên Windows:

- Cấp 8 GB RAM cho WSL và cho WSL trả RAM thừa về Windows: thêm vào mục `[wsl2]` của `%UserProfile%\.wslconfig` hai
  dòng `memory=8GB`, `autoMemoryReclaim=gradual` (mục `[experimental]` trên bản WSL cũ), rồi `wsl --shutdown`. Bật
  theo từng bước (`make up-spark`, `make up-gpu`, …) thì 8 GB là đủ.
- WSL `networkingMode=mirrored`: `localhost` vẫn ra `::1` trước, mà cổng Docker chỉ mở trên `127.0.0.1` nên kết
  nối tới `::1` treo tới hết timeout (PyArrow S3 và kafka-python lỗi luôn, client khác chậm ~3 s). Vì vậy `.env` /
  `config.py` dùng `127.0.0.1` cho mọi dịch vụ gọi từ host, Kafka quảng bá `127.0.0.1:29092`; trình duyệt vẫn mở
  `localhost:…` bình thường.
- Chưa có `make`: `winget install ezwinports.make` (hoặc chạy lệnh `docker compose` tương ứng trong Makefile).

## Chạy hạ tầng

```bash
make build                              # image airflow, gpu-worker, mlflow, backend, frontend
make up PROFILE="core stream"           # MinIO, Iceberg REST, ClickHouse, Postgres, Kafka
make up PROFILE="core stream pipeline ml"
make up-all                             # cả web app
make ps                                 # trạng thái; make stats để xem RAM
```

| Dịch vụ | Địa chỉ |
|---|---|
| Airflow | http://localhost:8080 (`AIRFLOW_ADMIN_USERNAME` / `AIRFLOW_ADMIN_PASSWORD`) |
| MinIO console | http://localhost:9001 (user root trong `.env`) |
| Iceberg REST | http://localhost:8181 |
| ClickHouse | http://localhost:8123, native 9002 |
| Kafka | 127.0.0.1:29092 |
| MLflow | http://localhost:5000 |

Bật theo bước pipeline để tiết kiệm RAM (dừng các dịch vụ bước đó không cần):

| Lệnh | Giữ chạy (ngoài Postgres, MinIO, Iceberg REST, Airflow) | RAM đo được |
|---|---|---|
| `make up-crawl` | Kafka | |
| `make up-spark` | (Spark chạy trong `airflow-scheduler`) | ~1,4 GB nghỉ, ~2,5 GB lúc Spark chạy |
| `make up-gpu` | `docker-proxy`, MLflow (+ container gpu-worker ~3 GB khi chạy) | |
| `make up-daily` | mọi dịch vụ trừ web app | |
| `make up-app` | ClickHouse, backend, frontend | |

Kiểm tra: trigger DAG `infra_smoke` (Spark `MERGE INTO` trên Iceberg, PyIceberg + MinIO, GPU) và
`make test-integration`.

## Luồng dữ liệu

```mermaid
flowchart LR
  TT[TikTok] -->|yt-dlp| CR[crawl]
  CR -->|mp4, info.json| RAW[(MinIO raw/)]
  CR -->|message| K[[Kafka tiktok.videos]]
  K --> BR[(bronze.videos_raw)]
  BR -->|Spark| SV[(silver.videos)]
  SV --> ME[(silver.media<br/>8 ảnh + mp3)]
  ME -->|PhoWhisper| TR[(silver.transcripts)]
  TR -->|PhoBERT + SigLIP2| GF[(gold.features)]
  GF -->|P1 từ MLflow| GP[(gold.video_predictions)]
  GP -->|Spark| PR[(gold.creator_profiles)]
  GP --> CH[(ClickHouse)]
  PR --> CH
  CH --> WEB[web app]
  BR -. lỗi .-> Q[(ops.quarantine)]
  SV -. lỗi .-> Q
```

## Crawl

Điền username vào `configs/creators.txt` (mỗi dòng một creator), bật Kafka (`make up-crawl`), rồi:

```bash
make crawl                              # n=10 bài gần nhất mỗi creator trong configs/creators.txt
make crawl CREATORS=user_a,user_b N=2   # creator chỉ định
uv run python -m vicap.pipelines.crawl --help
```

Mỗi bài: file lên `raw/videos/{video_id}/` (`video.mp4` hoặc `img_NNN.*`, `cover.*`, `info.json`) bằng user MinIO
`vicap-crawler`, rồi một message vào topic `tiktok.videos`. Bài lỗi sau 3 lần thử vẫn có message `status="error"`.
TikTok chặn thì thêm `--cookies-from-browser firefox`.

## Bronze

```bash
make bronze      # tiktok.videos → bronze.videos_raw (cần make up PROFILE="core stream")
```

Đọc message mới từ offset đã commit của group `bronze-writer` tới cuối topic, đọc `info.json` từ `raw/`, khử trùng
theo `(batch_id, video_id)`, ghi đè `bronze.videos_raw` theo `batch_id`, rồi mới commit offset. Chạy lại không sinh
dòng trùng. Message hỏng, `info.json` không đọc được (stage `bronze_videos`) và bài crawl lỗi (stage `crawl`) vào
`ops.quarantine`.

**Iceberg REST báo lỗi 500 sau khi khởi động lại Docker / `wsl --shutdown`** (`UncheckedSQLException: Failed to
execute query`): Docker bật lại `iceberg-rest` trước Postgres, catalog giữ kết nối JDBC hỏng. Chạy
`docker compose restart iceberg-rest`.

## Silver

```bash
make up-spark    # chỉ giữ lõi + Airflow (Spark chạy trong airflow-scheduler, driver 1 GB)
make silver      # bronze.videos_raw → silver.videos; make silver BATCH=20261125-143314 để chỉ xử lý một lô
```

Spark giữ bản crawl mới nhất mỗi `video_id`, dựng `caption` / `hashtags` đúng như dataset v5 (`vicap.silver.text`,
đã so 186 video Giai đoạn 0), kiểm định `silver_videos_suite` rồi `MERGE INTO silver.videos`. Video đã có chỉ được
cập nhật khi bản mới crawl sau, nên chạy lại / chạy lô cũ không đè. Dòng lỗi vào `ops.quarantine` (stage
`silver_videos`).

## Media, ASR, embedding, dự đoán, hồ sơ

```bash
make media       # silver.videos → 8 ảnh + mp3 ở lakehouse/derived/ + silver.media (máy host, uv sync --extra media)
make up-gpu      # giữ lõi + Airflow + docker-proxy + MLflow, tắt phần còn lại
make asr         # PhoWhisper trong gpu-worker → silver.transcripts (lần đầu tải model ~3 GB)
make embed       # PhoBERT + SigLIP2 trong gpu-worker → gold.features
make register    # một lần: models/final_model.pt → MLflow kltn-p1, alias @champion
make predict     # models:/kltn-p1@champion → gold.video_predictions
make profile     # gold.video_predictions → gold.creator_profiles + creator_profile_history (Spark)
make load-clickhouse  # 3 bảng gold → ClickHouse vicap.* (tăng dần); FULL=1 để nạp lại toàn bộ
make purge CREATORS="a b" YES=1  # xoá hẳn creator khỏi Iceberg, ClickHouse, MinIO (bỏ YES để xem trước)
```

`models/final_model.pt` lấy từ `python -m model final` (xem [reproduce.md](reproduce.md)) hoặc output notebook.

Cắt ảnh / tách audio là port nguyên script dựng dataset lúc train (`scripts/reference/`); ASR, PhoBERT, SigLIP2
dùng chung code với `model/` (`vicap.features.*`), nên đặc trưng lúc serve giống lúc train.

## DAG `daily_pipeline`

Lịch `@daily`, tạo ra ở trạng thái paused. Task GPU chạy bằng `DockerOperator` trong image gpu-worker.

```mermaid
flowchart LR
  b[batch_id] --> c[crawl] --> br[bronze] --> s[silver_clean] --> m[media] --> a[asr] --> e[embed]
  e --> p[predict] --> pr[profile] --> ch[load_clickhouse] --> q[quality_check]
```

```bash
make up-daily    # mọi dịch vụ trừ web app
docker compose exec airflow-scheduler airflow dags test daily_pipeline -c '{"creators": "<username>", "n": 3}'
make dag-trigger # hoặc unpause / trigger từ UI localhost:8080
make e2e         # kiểm tra độ bền: chạy lại cùng lô không trùng, 1 video hỏng bị cách ly (vicap.tools.e2e)
```

## Web app

Frontend (`apps/frontend/`) + API `vicap.api.app` đọc ClickHouse. Cách chạy, API và cấu trúc:
[apps/README.md](../apps/README.md).

```bash
make up-app   # frontend http://localhost:3000, API http://localhost:8000/docs
```

## Test

```bash
uv run pytest -m "not integration"      # hoặc: make test
uv run ruff check src tests dags model  # hoặc: make lint
```

Test `integration` cần dịch vụ docker-compose (`make up PROFILE=core`); dịch vụ chưa chạy thì test tự bỏ qua. Test
`spark` (cần Java + jar Iceberg) chạy trong container Airflow: `make test-spark`. Chi tiết: [tests/README.md](../tests/README.md).
