# Web app

Ứng dụng tra cứu hồ sơ creator: tìm creator, xem hồ sơ đa nhãn, video đã phân loại, tổng quan theo domain.
Khối "Khai thác" trong [kiến trúc hệ thống](../docs/architecture.md); quay lại [README gốc](../README.md).

- `frontend/`: React 18 + TypeScript + Vite + Tailwind. Gốc là repo `ct-platform` của Bùi Ngọc Thiên Thanh, chép từ commit `e68ea5d` mà không kèm lịch sử, dataset và ảnh.
- `backend/`: chỉ có Dockerfile. Code API nằm ở [`src/vicap/api/app.py`](../src/vicap/api/app.py) để dùng chung package `vicap` và test cùng `tests/`.

## Luồng dữ liệu

```
crawl ─► raw/videos/{id}/cover.*         ─┐
      └► raw/creators/{username}/avatar.* ─┤ (MinIO, bucket raw)
bronze ─► silver.videos, silver.creators  │
predict / profile ─► gold.*               │
load-clickhouse ─► ClickHouse vicap.*     │
                        │                 │
              FastAPI (vicap.api.app) ◄───┘
                        │
              nginx / Vite ─► trình duyệt
```

| Bảng ClickHouse | Nguồn | Dùng cho |
|---|---|---|
| `video_predictions` | `gold.video_predictions` | nhãn + xác suất từng video |
| `creator_profiles` | `gold.creator_profiles` | hồ sơ nhãn do pipeline tính (19 nhãn, bỏ Others) |
| `video_meta` | `silver.videos` | caption, ngày đăng, lượt xem / thích / bình luận / chia sẻ / lưu, key ảnh bìa |
| `creator_meta` | `silver.creators` | nickname, bio, verified, follower, following, tổng tim, tổng video |

Web chỉ hiện video đã có dự đoán. Video mới crawl phải qua đủ media → asr → embed → predict → profile → load-clickhouse.

## Chạy bằng Docker

```bash
make clickhouse-schema   # một lần nếu volume ClickHouse tạo trước khi có video_meta / creator_meta
make load-clickhouse     # Iceberg → ClickHouse (cần airflow-scheduler)
make up-app              # core + ClickHouse + backend + frontend
```

- Frontend: http://localhost:3000. nginx phục vụ `dist/` và chuyển `/api` tới `backend:8000`.
- API: http://localhost:8000/docs.
- Sửa code thì build lại image: `docker compose --profile "*" up -d --build backend frontend`.

## Chạy khi dev

```powershell
# Terminal 1, ở gốc repo (cần ClickHouse + MinIO đang chạy)
uv sync --extra dev --extra api
uv run uvicorn vicap.api.app:app --port 8000 --reload

# Terminal 2
cd apps/frontend
npm ci
npm run dev        # http://localhost:5173, /api được proxy tới localhost:8000 (vite.config.ts)
```

`VITE_API_URL` để trống thì FE gọi `/api` cùng origin. Client trên host dùng `127.0.0.1` cho ClickHouse / MinIO (xem README gốc, mục WSL `mirrored`).

## API

| Endpoint | Trả về |
|---|---|
| `GET /api/creators` | mọi creator có dự đoán |
| `GET /api/creators/{username}` | một creator; bỏ `@`, không phân biệt hoa thường; 404 nếu chưa có dự đoán |
| `GET /api/creators/{username}/history` | ảnh chụp hồ sơ nhãn theo ngày, cũ → mới; 404 nếu chưa có |
| `GET /api/compare?u=a&u=b[&u=c]` | so 2–3 creator; 422 nếu ít hơn 2 / nhiều hơn 3 / trùng, 404 kèm tên creator không có |
| `GET /api/thumbnails/{video_id}` | ảnh bìa từ bucket `raw` (cache 1 ngày) |
| `GET /api/avatars/{username}` | avatar crawler đã lưu; 404 thì FE hiện 2 chữ đầu username |
| `GET /api/health` | `{"status": "ok"}` |

Một creator gồm:

- `nickname`, `bio`, `followers`, `avatar`, `stats` (`following`, `hearts`, `videos`, `verified`, `crawledAt`): hồ sơ TikTok ở lần crawl mới nhất.
- `engagement`: trên các video đã crawl có lượt xem, gồm `avgViews`, `avgLikes`, `avgComments`, `rate` = Σ(thích + bình luận + chia sẻ + lưu) / Σ xem.
- `profile`: hồ sơ nhãn của pipeline (`labelRatios`, `mainLabel`, `confidence`, `nVideos`).
- `videos[]`: `id`, `title`, `thumbnail`, `publishedAt`, `likes`, `comments`, `shares`, `saves`, `views`, `url`, `predictions[{label, confidence}]`.

`/history` trả `labels` (19 nhãn, bỏ Others) và `snapshots[]`: `date`, `nVideos`, `labelRatios`, `mainLabel`, `confidence`, `similarityToPrevious` = cosine giữa `label_ratios` của ảnh chụp này và ảnh chụp liền trước (lần đầu `null`). Cosine thấp là dấu hiệu creator đổi hướng nội dung.

`/compare` trả `labels`, `creators[]` theo đúng thứ tự truyền vào (như một creator nhưng không có `videos`, thay bằng `nAnalysed` = số video đã phân tích) và `similarity`: ma trận cosine giữa các hồ sơ nhãn (`null` nếu creator chưa có hồ sơ pipeline).

Số liệu thiếu trả `null` (FE hiện `—`), không giả lập thành 0. ClickHouse hoặc MinIO lỗi thì trả 503.

## Frontend

| Đường dẫn | Nội dung |
|---|---|
| `src/pages/` | `LandingPage`, `DomainOverviewPage` (lọc theo domain / nhãn con, bảng xếp hạng), `CreatorProfilePage` |
| `src/components/` | `Avatar`, `VideoThumbnail`, `VideoPreview` (nhúng TikTok khi rê chuột), `StackedBar`, `DriftChart`… |
| `src/data/taxonomy.ts` | 11 domain của Thanh và 20 nhãn (tên VI / EN, màu) |
| `src/data/CreatorData.tsx` | tải `/api/creators` một lần, chia cho các trang |
| `src/lib/analytics.ts` | hồ sơ FE tự tính: chế độ "Theo thời gian" trọng số `exp(-ngày / 90)`, "Trung bình đều" trọng số 1; có tính Others |

Domain có nhiều nhãn hiện dạng danh sách chọn (cả domain hoặc một nhãn con); domain một nhãn là nút bấm.

## Kiểm tra

```bash
uv run pytest tests/test_api.py     # API với ClickHouse / S3 giả
cd apps/frontend && npm run build   # tsc + vite → dist/
```

## Còn thiếu

- API lọc creator theo nhãn (`/api/creators?label=&min_videos=`).
- FE: màn So sánh creator (gọi `/api/compare`), biểu đồ diễn biến hồ sơ từ `/history` (Content Drift đang tự tính từ ngày đăng video).
- Ảnh nền landing `coastal-landscape.svg` (repo gốc cũng không có).
