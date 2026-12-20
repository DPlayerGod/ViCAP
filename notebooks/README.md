# notebooks/

- [kaggle_runner.ipynb](kaggle_runner.ipynb): chạy tay trên web Kaggle; chỉ clone repo rồi gọi `python -m model`.
- [archive/mainnotebook_v4.ipynb](archive/mainnotebook_v4.ipynb): notebook gốc 82 cell của luận văn, đã xoá output.
  Chỉ để đối chiếu; sửa logic thì sửa trong [model/](../model/).

## Notebook gốc ↔ module

| Mục notebook | Cell | Module | Lệnh |
|---|---|---|---|
| 0. Cài đặt và cấu hình | 1–4 | [config.py](../model/config.py), [paths.py](../model/paths.py), `configs/model/*.yaml` | |
| 1. Dữ liệu | 5–6 | [data.py](../model/data.py) | |
| 2.1 ASR | 9–11 | [features/asr.py](../model/features/asr.py) (dùng `vicap.features.asr`) | `features` |
| 2.2 OCR | 12–14 | [features/ocr.py](../model/features/ocr.py) | `features` |
| 2.3 Text + PhoBERT | 15–17 | [features/text.py](../model/features/text.py) (dùng `vicap.features.text.PhoBert`) | `features` |
| 2.4 SigLIP2 + TimeSformer | 18–20 | [features/vision.py](../model/features/vision.py) (dùng `vicap.features.image.SigLip`) | `features` |
| 3. Thư viện train và đánh giá | 21–22 | [nets.py](../model/nets.py), [metrics.py](../model/metrics.py) | |
| 4. Giao thức ablation | 23–26 | [folds.py](../model/folds.py), [losses.py](../model/losses.py), [train.py](../model/train.py), [store.py](../model/store.py), [stats.py](../model/stats.py) | `folds`, `run folds_check` |
| 5. RQ1 | 27–32 | [experiments/rq1.py](../model/experiments/rq1.py) | `run rq1` |
| 6. RQ2 | 33–35 | [experiments/rq2.py](../model/experiments/rq2.py) | `run rq2` |
| 7. RQ3 | 36–37 | [experiments/rq3.py](../model/experiments/rq3.py) | `run rq3` |
| 8. Nguồn modality, mất cân bằng | 38–39 | [experiments/sources_imbalance.py](../model/experiments/sources_imbalance.py) | `run sources_imbalance` |
| 9. Attention pooling | 40–42 | [experiments/attention_pooling.py](../model/experiments/attention_pooling.py) | `run attention_pooling` |
| 10. Bảng tổng hợp, chọn FINAL | 43–44 | [experiments/summary.py](../model/experiments/summary.py) | `run summary` |
| 11. Phân tích lỗi | 45–48 | [experiments/errors.py](../model/experiments/errors.py) | `run errors` |
| 12. RQ4 Calibration | 49–50 | [experiments/rq4_calibration.py](../model/experiments/rq4_calibration.py) | `run rq4_calibration` |
| 13. RQ5 Hồ sơ creator | 51–53 | [experiments/rq5_profile.py](../model/experiments/rq5_profile.py) | `run rq5_profile` |
| 14. Đợt 2 | 54–55 | [experiments/round2.py](../model/experiments/round2.py) | `run round2` |
| 15. Zero-shot Qwen2.5-VL | 56–59 | [experiments/zeroshot.py](../model/experiments/zeroshot.py) | `run zeroshot` |
| 17.1–17.4 Đợt bổ sung cuối | 60–65 | [r1_validity.py](../model/experiments/r1_validity.py), [r2_loss.py](../model/experiments/r2_loss.py), [r3_encoder.py](../model/experiments/r3_encoder.py), [r4_decision.py](../model/experiments/r4_decision.py) | `run r1_validity` … |
| 16. Model cuối | 66–67 | [final.py](../model/final.py) | `final` |
| OUTPUT: `video_predictions.csv` | 81 | [export.py](../model/export.py) | `export` |

Thêm ngoài notebook: `overall` (macro/micro-F1, Hamming, CI95), `agreement` (Kappa), `rq6_new_creators`. Không port
Phụ lục A (cell 68–78) và cell 80.
