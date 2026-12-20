# Bảng / hình luận văn ↔ file ↔ lệnh

Mọi file nằm trong `work_dir` của lần chạy (mặc định `data/model/runs/latest`). Lệnh viết gọn: `run rq1` nghĩa là
`python -m model run rq1 -c <config>` (hoặc `make train-run EXP=rq1`). Không có quyền dữ liệu thì mọi mục vẫn chạy
được trên dữ liệu giả (`make train-toy`), nhưng số không mang ý nghĩa.

## Chương 3: dữ liệu

| Luận văn | File | Lệnh / module |
|---|---|---|
| Mục 3 "Độ tin cậy của nhãn" (Kappa) | `agreement_kappa.csv`, `agreement_kappa_per_label.csv` | `run agreement` ([agreement.py](../model/experiments/agreement.py)); cần file xlsx gán nhãn của hai người (`annotations_xlsx`, private) |

## Chương 5: thực nghiệm

| Luận văn | File | Lệnh / module |
|---|---|---|
| `tab:c5-folds` Số video train / val / test mỗi fold | dòng `fold k: train/val/test = …` trong `run.log` | `folds` ([folds.py](../model/folds.py)) |
| `tab:c5-rq1` Bỏ từng nguồn khỏi cấu hình 4 nguồn | `ablation_sources_{creator,video}.csv` | `run sources_imbalance` |
| `tab:c5-missing` Thiếu một modality ở test | `rq3_missing_modality.csv` | `run rq3` |
| `tab:c5-fusion` Các cách ghép modality | `rq2_{creator,video}.csv`, `rq1_{creator,video}.csv` | `run rq2`, `run rq1` |
| `tab:c5-gate` Trọng số text của gated fusion theo nhãn | `rq2_gate_label_G.csv` (+ `rq2_gate_*.png`) | `run rq2` |
| `tab:c5-align` Độ sâu phép chiếu, trọng số alignment | `rq1_proj_depth_{creator,video}.csv`, `rq1_creator.csv` | `run rq1` |
| `tab:c5-calib` Calibration | `rq4_calibration.csv` | `run rq4_calibration` |
| `fig:c5-reliab` Reliability | `rq4_reliability.png` | `run rq4_calibration` |
| `tab:c5-loss` Đổi hàm loss | `r2_loss_{creator,video}.csv`, `r2_loss_boot.csv` | `run r2_loss` |
| `tab:c5-enc` Đổi encoder | `r3_encoder_{creator,video}.csv`, `r3_encoder_boot.csv` | `run r3_encoder` |
| `tab:c5-qwen-fold` P1 và Qwen2.5-VL zero-shot theo fold | `zeroshot_by_fold.csv`, `zeroshot_vs_model.csv` | `run zeroshot` (dự đoán Qwen: `zeroshot_qwen.csv`, cần GPU ~6 GB và `run_zeroshot: true`, hoặc lấy từ output notebook) |
| `tab:c5-qwen-label` Theo nhãn | `zeroshot_per_label.csv` | `run zeroshot` |
| `tab:c5-prof-k` Top-1 hồ sơ theo số video k | `rq5_stability_top1.csv` | `run rq5_profile` |
| `fig:c5-prof` Top-1 và MAE theo k | `rq5_stability.png`, `rq5_stability_mae.csv` | `run rq5_profile` |
| `tab:c5-prof-full` Toàn bộ hồ sơ | `rq5_full_profile.csv` | `run rq5_profile` |
| `tab:c5-prof-model` Hồ sơ từ P1 và từ concat thô | `r1_profile_by_size.csv` | `run r1_validity` |
| `tab:c5-overall` Chỉ số tổng hợp (macro / micro-F1, Hamming, CI95) | `overall_metrics.csv` | `run overall` |
| `tab:c5-perlabel` F1 theo nhãn | `error_per_label_creator.csv` | `run errors` |
| `fig:c5-confusion` Bỏ sót / đoán thừa giữa các nhãn | `error_confusion_creator.png`, `confusion_creator_P1.csv` | `run overall` |
| `tab:c5-media` Theo loại video (thường / slideshow) | `r1_by_media_type.csv` | `run r1_validity` |
| `tab:c5-others` Quy tắc cho nhãn Others | `r1_others_rule.csv`, `r1_others_rule_boot.csv` | `run r1_validity` |
| `tab:c5-rq6` Đợt B (creator mới) | `rq6_summary.csv` | `run rq6_new_creators`; cần nhãn người gán Đợt B (`rq6_labels`, private) |
| `tab:c5-rq6-label` Đợt B theo nhãn | `rq6_per_label.csv` | `run rq6_new_creators` |

Bảng chọn mô hình cuối và các phân tích không đưa vào bản chính: `summary` (`ablation_{creator,video}.csv`,
`ablation_raw.csv`), `round2` (`round2_*.csv`), `attention_pooling` (`attn_*.csv`), `r4_decision`
(`r4_decision.csv`, `r4_boot_all.csv`), `errors` (`hard_labels_*.csv`, `error_confused_pairs.csv`).

## Mô hình cuối và hệ thống

| Đầu ra | Lệnh / module |
|---|---|
| `final_model.pt` (+ `kltn_model.py` đi kèm) | `final` ([final.py](../model/final.py)) |
| `video_predictions.csv` (dự đoán OOF, CV theo creator) | `export` ([export.py](../model/export.py)) |
| `fig:c4-p1`, `fig:c6-arch` (sơ đồ) | `make docs-diagrams` → [docs/images/](images/) |

## Kiểm lại số

```bash
make train-verify RUN=data/model/runs/latest REF=data/model/cache
```

`verify` so từng ô của mọi CSV có ở cả hai thư mục (kể cả số nằm trong chuỗi như `0.77 [0.72, 0.79]`), sai số
cho phép `1e-6`, rồi liệt kê file lệch và file chỉ có ở một bên.
