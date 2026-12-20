# Tái lập kết quả

Bốn lộ trình, từ nhẹ tới nặng. Lộ trình 0 không cần dữ liệu; A, B, C cần quyền dữ liệu ([data.md](data.md)).
Thời gian ghi ở đây là thời gian đo thật trên máy đã chạy, không phải ước lượng.

## Cài đặt

```bash
git clone https://github.com/DPlayerGod/ViCAP.git && cd ViCAP
uv sync --extra model --extra dev          # Python ≥ 3.11; thêm --extra model-extra cho OCR, Qwen, Kaggle CLI
```

Máy chỉ có CPU vẫn chạy được lộ trình 0 và A. `uv sync` cài torch theo nền tảng; muốn bản CUDA thì cài torch theo
hướng dẫn của PyTorch trước.

Mọi lệnh là `python -m model <lệnh> -c <config> [--set khoá=giá_trị …]`. Config: `configs/model/local.yaml` (máy
local), `kaggle.yaml` (trong Kaggle), `toy.yaml` (dữ liệu giả). Tất cả khoá và giá trị mặc định ở
[model/config.py](../model/config.py).

## Lộ trình 0: dữ liệu giả

```bash
make train-toy        # = python -m model toy -c configs/model/toy.yaml
```

Sinh dataset giả (cùng định dạng, embedding sinh bằng hash, có tín hiệu nhãn và tín hiệu creator) vào
`data/model/toy/`, rồi chạy mọi mục thực nghiệm, `final` và `export`. Đo được: 4 phút 23 giây trên CPU local. Số ra
không mang ý nghĩa thực nghiệm; lộ trình này chỉ kiểm code chạy hết. CI chạy lệnh này trên mỗi PR.

## Lộ trình A: tái tạo bảng từ kết quả đã lưu

Kết quả CV của 78 cấu hình (155 cặp cấu hình × cách chia, mỗi cặp 15 lần chạy) đã lưu trong `ablation_out.pkl` của
notebook.
Lộ trình A dùng lại file này và cache embedding, không train, nên chạy được trên CPU.

```bash
make train-data                                     # file nhỏ của 3 dataset + output notebook → data/model/cache
make train-check-data                               # sha256 khớp configs/model/data_manifest.json
make train-run SET="allow_train=false"              # mọi mục, không train (compute_features=false sẵn trong local.yaml)
make train-verify RUN=data/model/runs/latest REF=data/model/cache
```

Đã chạy (12/2026, CPU local, 4 phút 24 giây): `folds_hash = affff8f4fe` (cùng fold với notebook), nạp 155 kết quả
(cấu hình, cách chia). `verify` với output notebook:

| | Số file |
|---|---|
| Khớp từng ô (sai số 1e-6) | 69 |
| Lệch | 0 |
| Chỉ có ở output notebook | 7 |
| Chỉ có ở lần chạy mới | 2 (`overall_metrics.csv`, `confusion_creator_P1.csv`: mục mới, notebook không có) |

7 file chỉ có ở notebook, và lý do:

| File | Lý do | Cách có |
|---|---|---|
| `text_inputs_v2.csv`, `ocr_v2.csv` | ghi lúc trích đặc trưng, lộ trình A không trích | `python -m model features` |
| `video_predictions.csv` | ghi bởi lệnh riêng | `python -m model export` |
| `zeroshot_qwen.csv` | dự đoán Qwen, cần GPU | `--set run_zeroshot=true` trên GPU |
| `rq1_scale_contribution.csv` | cần train thêm | bỏ `allow_train=false` |
| `attn_tokens_by_label.csv` | cần tải tokenizer `vinai/phobert-base`; trên máy đã chạy, Hugging Face từ chối (báo "gated repo"), còn trên Kaggle tải được | kiểm đăng nhập Hugging Face (`HF_TOKEN`) trên máy, hoặc chạy trên Kaggle |
| `r3_encoder_dims.csv` | cần cache CLIP B/16 của 2.107 video, không có trong output đã tải | `--set compute_features=true` (GPU) |

Một chi tiết đã sửa trong lúc đối chiếu: pandas 3 xếp các giá trị bằng nhau của `value_counts` khác pandas 2 (bản
trên Kaggle), làm cột "kênh nhiều nhất" của `hard_labels_summary.csv` đổi thứ tự khi hai kênh cùng số video.
`model/experiments/errors.py` sắp theo cách của pandas 2 để ra đúng bảng cũ.

## Lộ trình B: train lại

```bash
make train-retrain NAMES='"A concat thô (F6)" FINAL'
```

`retrain` train lại các cấu hình đã nêu (CV 5 fold × 3 seed × 2 cách chia) vào file riêng
`ablation_retrain.pkl`, rồi so từng lần chạy (cách chia, fold, seed) với kết quả đã lưu, ghi
`retrain_compare.csv`. Notebook coi là tái lập được khi lệch macro-F1 dưới 0,005 ở mọi lần chạy.

Đã chạy trên **CPU local** (4 phút 6 giây cho 2 cấu hình):

| Cấu hình | Cách chia | macro-F1 đã lưu | macro-F1 train lại | Lệch lớn nhất một lần chạy |
|---|---|---|---|---|
| A concat thô (F6) | video | 0,8865 | 0,8892 | 0,0129 |
| A concat thô (F6) | creator | 0,7600 | 0,7548 | 0,0388 |
| P1 chiếu tuyến tính, λ=0.1 | video | 0,8811 | 0,8822 | 0,0129 |
| P1 chiếu tuyến tính, λ=0.1 | creator | 0,7562 | 0,7526 | 0,0732 |

(macro-F1 là trung bình 15 lần chạy.) Trung bình lệch tối đa 0,0052, nhưng từng lần chạy lệch vượt 0,005, nên
**trên CPU không đạt tiêu chí từng lần chạy**. Kết quả đã lưu được train trên GPU T4 của Kaggle; ở đó, train lại A
bằng code notebook cho lệch 0 ở cả 15 lần chạy (`A concat thô (F6) [kiểm tra tái lập]` trong `ablation_out.pkl`).
Phép tính số thực của CPU và GPU khác nhau, nên các lần chạy tách nhau dần qua các epoch và dừng sớm ở epoch khác.

Để chắc độ lệch trên không do port sai, đã so trực tiếp `fit_predict` gốc (code cell 22 và 25 của notebook, nạp
nguyên văn) với `model.train.fit_predict` trên cùng CPU, cùng đặc trưng, fold `affff8f4fe` và seed. Phép so phủ A và
P1 λ=0,1, cả hai cách chia, 5 fold × 3 seed (60 lần train): logit `Lv`, `Lt`, `Lt_noT`, `Lt_noV` lệch tuyệt đối
lớn nhất **0** ở cả 60 lần. Vậy code train port tương đương notebook; muốn ra đúng số đã lưu thì train trên GPU
(lộ trình C). Chưa chạy lại lộ trình B trên GPU để xác nhận khớp `ablation_out.pkl` ở từng lần chạy.

## Lộ trình C: toàn bộ trên Kaggle

Trích đặc trưng (PhoWhisper, EasyOCR, PhoBERT, SigLIP2, TimeSformer), train mọi cấu hình, model cuối:

```bash
make kaggle-push STAGE="run all; final; export" GPU=1
```

hoặc vào phiên SSH để chạy từng bước. Chi tiết: [kaggle.md](kaggle.md).

## Model cuối

```bash
python -m model final -c configs/model/local.yaml   # → <work_dir>/final_model.pt + kltn_model.py
python -m model export -c configs/model/local.yaml  # → video_predictions.csv
```

`final` train P1 trên toàn bộ video có nhãn, đóng gói đúng định dạng mà hệ thống đọc, nạp lại bằng
`vicap.model.kltn_model` và dừng nếu xác suất lệch với lúc train từ 1e-4 trở lên. Có `--compare <checkpoint>` (mặc
định `models/final_model.pt`) để so với checkpoint đang dùng. Dùng cho hệ thống: chép vào `models/final_model.pt`
rồi `make register` ([operations.md](operations.md)).

## Khi có lỗi

| Hiện tượng | Cách xử lý |
|---|---|
| `[bỏ qua] … chưa có kết quả và allow_train=False` | đúng ý ở lộ trình A; bỏ `allow_train=false` nếu muốn train phần thiếu |
| `[bỏ qua] ablation_out.pkl: fold khác` | `cv_folds_bal.json` không khớp; dùng file fold đi kèm output notebook |
| thiếu cache `*.npz` và `compute_features=False` | tải output notebook (`make train-data`) hoặc bật `compute_features` trên GPU |
| `You are trying to access a gated repo` | Hugging Face từ chối tải model: kiểm `HF_TOKEN` / `huggingface-cli login`, hoặc chạy trên Kaggle |
| chữ tiếng Việt lỗi trên console Windows | CLI đã tự đổi stdout sang UTF-8; công cụ khác thì đặt `PYTHONIOENCODING=utf-8` |

Mỗi lần chạy có `run_manifest.json` (lệnh, git sha, phiên bản thư viện, thiết bị, config, trạng thái từng mục) và
`run.log` trong `work_dir`, gửi kèm khi báo lỗi.
