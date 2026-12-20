# Dữ liệu

## Quyền truy cập

Dữ liệu của luận văn (video, ảnh, caption, username, nhãn) thu từ TikTok, có thông tin của creator thật, nên
**không công khai**. Dữ liệu nằm trong 3 dataset Kaggle private và output của notebook `mainnotebook`:

| Dataset Kaggle | Nội dung | File nhỏ được `make train-data` tải |
|---|---|---|
| `tiktok-multilabel-content` | `dataset.csv` (nhãn), `label_list.json`, ảnh bìa | `dataset.csv`, `label_list.json` |
| `tiktok-frames-v1` | 8 frame mỗi video (`video_frames/`) | `video_frames/frames_manifest.csv` |
| `tiktok-audio-v1` | audio mp3 | `audio_index.csv` |
| notebook `mainnotebook` (output) | cache embedding `.npz`, transcript, OCR, `ablation_out.pkl`, `cv_folds_bal.json` | tải vào `data/model/cache` |

Xin quyền: liên hệ chủ repo, nêu mục đích sử dụng; được thêm làm collaborator của các dataset trên Kaggle thì chạy
được lộ trình A, B, C. `make train-data FULL=1` tải cả frame và audio (vài GB, chỉ cần khi tính lại đặc trưng trên
máy).

Sau khi tải, `make train-check-data` so tên file và sha256 với [configs/model/data_manifest.json](../configs/model/data_manifest.json)
(manifest chỉ có tên file, sha256, kích thước; không chứa dữ liệu). Chủ dữ liệu cập nhật manifest khi dataset đổi:
`python -m model check-data --build`.

Không có quyền: `make train-toy` chạy toàn bộ pipeline trên dữ liệu giả cùng định dạng ([model/toy.py](../model/toy.py)).

## Định dạng (hợp đồng dữ liệu)

Muốn chạy `model/` trên dữ liệu của bạn thì chuẩn bị đúng các file dưới đây.

**`dataset.csv`**, mỗi dòng một video:

| Cột | Kiểu | Ý nghĩa |
|---|---|---|
| `video_id` | chuỗi, không trùng | id video |
| `username` | chuỗi | creator; dùng để chia fold theo creator |
| `caption` | chuỗi | caption (không gồm hashtag) |
| `hashtag` | chuỗi, ngăn bằng `;` | hashtag |
| `thumbnail_path` | chuỗi | đường dẫn ảnh bìa; chỉ tên file được dùng, ảnh tìm trong thư mục dataset |
| `label__<nhãn>` | 0 / 1 | một cột cho mỗi nhãn trong `label_list.json` |
| `labels`, `review_status` | chuỗi | thông tin thêm, không dùng khi train |

Dữ liệu luận văn: 2.107 video, 168 creator.

**`label_list.json`**: danh sách tên nhãn theo thứ tự cột. Luận văn dùng 20 nhãn: `Beauty_Review`,
`Beauty_Tutorial`, `Commerce`, `Entertainment_Comedy`, `Entertainment_Dance`, `Entertainment_Game`,
`Entertainment_Sing`, `Fashion_Lookbook`, `Fashion_Review`, `Fitness_Wellness`, `Fitness_Workout`, `Food_Cooking`,
`Food_Review`, `Knowledge_General`, `Knowledge_Study`, `Lifestyle_Travel`, `Lifestyle_Vlog`, `Others`, `Sports`,
`Tech`.

**Frame**: thư mục chứa ảnh, tên theo `{video_id}_{k}.jpg` hoặc `{video_id}/frame_{k}.jpg` (k tăng dần). Nhiều hơn
hoặc ít hơn 8 ảnh thì lấy mẫu đều 8 ảnh.
`frames_manifest.csv`: `video_id`, `media_type` (`video` / `slideshow`), `n_source`, `thumb_source`, `status`,
`error`.

**Audio**: `audio_index.csv` gồm `video_id`, `audio_filename` (`{video_id}.mp3`), `duration_seconds`.

Đường dẫn từng thư mục tự dò theo file đặc trưng (`label_list.json`, `audio_index.csv`, `frames_manifest.csv`) dưới
`input_root`, hoặc đặt thẳng `dataset_dir`, `audio_dir`, `frames_dir` trong config.

## Không đưa lên git

`data/`, `models/`, `.env`, notebook còn output, ảnh chụp màn hình có creator thật. `pre-commit` chặn notebook còn
output (`nbstripout`), file lớn và khoá bí mật.

Một số chỗ trong repo hiện có username / URL thật, nên rà lại trước khi để repo public:
`configs/creators.txt`, `phase0/` (input Giai đoạn 0; đã xoá ở bản hiện tại nhưng còn trong lịch sử git), biến `E2E_CONF` trong `Makefile`,
`tests/test_paths.py` và `tests/test_silver_text.py`.
