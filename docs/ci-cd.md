# CI và gợi ý CD

## Trạng thái

GitHub Actions đang **tắt** trên repo (tài khoản không chạy được runner), Dependabot cũng đã bỏ. Kiểm tra chạy
trên máy:

```bash
uvx pre-commit install   # mỗi commit: ruff, nbstripout, gitleaks, file lớn, khoá bí mật
make ci-local            # trước khi push: lint, test, pipeline dữ liệu giả, Kaggle dry-run
cd apps/frontend && npm ci && npm run build   # khi sửa frontend
```

Workflow bên dưới vẫn giữ trong `.github/workflows/`, bật lại Actions (Settings → Actions → General) là chạy. Chúng
chưa từng chạy được trên GitHub: mới qua `actionlint` và thử bước compose trên máy.

## Workflow có sẵn

```mermaid
flowchart LR
  PR[push / PR] --> L[lint: ruff]
  PR --> T[test: pytest unit]
  PR --> M[model: pytest tests/model + toy + Kaggle dry-run]
  PR --> F[frontend: npm build]
  PR --> C[compose: config + build backend, frontend]
  PR --> S[secrets: gitleaks]
  PR -. đổi infra/, src/, lock .-> D[docker-images: airflow, mlflow]
```

| Workflow / job | Kiểm gì | Không kiểm (lý do) |
|---|---|---|
| `ci.yml` / `lint` | `ruff check src tests dags model` | |
| `ci.yml` / `test` | pytest trừ `integration`, `spark` | test cần MinIO, Kafka, ClickHouse (chạy `make test-integration` trên máy có Docker); test Spark (`make test-spark`) |
| `ci.yml` / `model` | `tests/model` (metric so với sklearn, fold không rò creator, store, tái lập trên CPU, checkpoint nạp được bằng `kltn_model`, kernel Kaggle), cả pipeline trên dữ liệu giả, sinh kernel Kaggle | dữ liệu thật (private), GPU |
| `ci.yml` / `frontend` | `npm ci && npm run build` (có `tsc --noEmit`) | |
| `ci.yml` / `compose` | `docker compose config` với bí mật giả; build image backend, frontend | chạy container |
| `ci.yml` / `secrets` | gitleaks trên toàn lịch sử git | |
| `docker-images.yml` | build image airflow, mlflow khi `infra/`, `src/`, lock đổi; gpu-worker chỉ khi bấm tay (image CUDA lớn) | push image |

Job `model` cài torch bản CPU cùng phiên bản trong `uv.lock`, các gói khác theo lock, để không tải thư viện CUDA.
Kết quả chạy dữ liệu giả được lưu làm artifact `toy-run` 7 ngày.


Cấu hình nên bật trên GitHub (Settings): branch protection cho `main`, bắt buộc qua các job `lint`, `test`,
`model`, `frontend`, `compose`, `secrets`; bật secret scanning.

## Gợi ý CD (chưa làm)

Theo thứ tự nên làm:

1. **Image lên GHCR khi gắn tag.** Thêm job vào `docker-images.yml`: `on: push: tags: ['v*']`, đăng nhập
   `ghcr.io` bằng `GITHUB_TOKEN` (`permissions: packages: write`), `push: true`, tag theo phiên bản + sha. Máy chạy
   hệ thống chỉ cần `docker compose pull` thay cho `make build`.
2. **Cổng thăng hạng mô hình.** Khi có mô hình ứng viên (cấu hình mới hoặc dữ liệu mới), chạy CV theo creator và so
   với P1 đang dùng bằng chính tiêu chí của luận văn (`r4_decision`): thắng ở ít nhất 4/5 fold, macro-F1 tăng ít
   nhất 0,01 và CI95 bootstrap theo creator của chênh lệch không chứa 0. Qua cổng thì `python -m model final`,
   `make register`, rồi chuyển alias MLflow `@champion` sang phiên bản mới; không qua thì giữ nguyên. `predict` luôn
   đọc `models:/kltn-p1@champion`, nên đổi mô hình không cần sửa code.
3. **Train trên Kaggle từ GitHub Actions.** Workflow `workflow_dispatch` với input `stage`, dùng secret
   `KAGGLE_API_TOKEN` (hoặc `KAGGLE_USERNAME` + `KAGGLE_KEY`) và gọi `python -m model kaggle push --stage …`; job
   sau chờ kernel xong (`kaggle status`), `kaggle pull`, rồi `python -m model verify` và đăng kết quả lên summary
   của workflow. Không cần máy GPU riêng.
4. **E2E hằng đêm trên self-hosted runner.** Máy có Docker + GPU chạy `make up-daily && make e2e` theo `schedule`;
   runner GitHub không có GPU và không đủ RAM cho cả hạ tầng.
5. **Phiên bản dữ liệu.** Mỗi lần dataset đổi, chủ dữ liệu chạy `python -m model check-data --build` và commit
   `configs/model/data_manifest.json`; `run_manifest.json` của mỗi lần train ghi git sha, nên biết được kết quả nào
   ứng với dữ liệu nào.

## Rủi ro riêng tư khi repo public

- `configs/creators.txt`, `phase0/` (đã xoá ở bản hiện tại, còn trong lịch sử git), biến `E2E_CONF` trong `Makefile`, `tests/test_paths.py` và
  `tests/test_silver_text.py` đang có username / URL TikTok thật. Nên thay bằng username giả / file mẫu
  (`creators.example.txt`) và đưa bản thật vào `.gitignore`, hoặc xin phép trước khi công khai.
- Lịch sử git vẫn giữ nội dung đã xoá: xoá khỏi bản hiện tại chưa đủ, cần `git filter-repo` nếu từng commit dữ
  liệu thật.
- Output Kaggle (`/kaggle/working`) có dữ liệu private: kernel để private, không chia sẻ công khai.
