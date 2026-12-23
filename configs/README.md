# configs/

- `creators.txt`: danh sách creator cần crawl, mỗi dòng một username. File này không có trong git
  (dữ liệu riêng tư); tự tạo trước khi chạy `make crawl`.
- [model/](model/): config huấn luyện theo môi trường (`local.yaml`, `kaggle.yaml`, `toy.yaml`), ghi đè mặc định
  trong [model/config.py](../model/config.py); `data_manifest.json` chứa sha256 của dữ liệu private.

Ghi đè khi chạy: `--set khoá=giá_trị`.
