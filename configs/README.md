# configs/

- [creators.txt](creators.txt): danh sách creator cần crawl, mỗi dòng một username.
- [model/](model/): config huấn luyện theo môi trường (`local.yaml`, `kaggle.yaml`, `toy.yaml`), ghi đè mặc định
  trong [model/config.py](../model/config.py); `data_manifest.json` chứa sha256 của dữ liệu private.

Ghi đè khi chạy: `--set khoá=giá_trị`.
