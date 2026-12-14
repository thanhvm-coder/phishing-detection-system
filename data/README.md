# Data Directory — Phishing Detection System

Thư mục này lưu trữ dữ liệu thô (`raw/`) và dữ liệu đã tiền xử lý chống rò rỉ (`processed/`).

## 1. Nguồn Dữ liệu (`data/raw/`)

### URL Phishing (Nhãn `1`)
- **OpenPhish (`openphish.txt`)**: Feed cộng đồng cập nhật liên tục (`https://openphish.com/feed.txt`).
- **PhishTank (`phishtank.csv`)**: Danh sách URL phishing đã xác minh (`online-valid.csv`). Nếu không cung cấp `PHISHTANK_APP_KEY` và bị giới hạn tốc độ (HTTP 403/429), script `ml_pipeline.download_data` tự động thử nguồn dự phòng công khai (`phishing_database_backup.txt`).

### URL Sạch / Benign (Nhãn `0`)
- **Alexa Top 1M (`alexa_top1m.csv`)**: Đọc từ file cục bộ (nếu bạn tự đặt vào `data/raw/alexa_top1m.csv`) hoặc tải từ bản lưu trữ công khai.
- **Tranco Top 1M (`tranco_top1m.csv`)**: Vì dịch vụ Alexa Top 1M đã ngừng hoạt động từ 05/2023, script tự động **fallback sang Tranco Top 1M** (`https://tranco-list.eu/top-1m.csv.zip`) khi không tải được Alexa.

### Tập Mẫu Nhanh (`sample_dataset.csv`)
- Hỗ trợ chế độ `--mode sample` (kèm `--offline-sample` nếu chạy không cần mạng) để tạo nhanh tập dữ liệu mẫu cân bằng dùng cho smoke-test pipeline.

## 2. Schema Dữ liệu Đã Làm sạch (`data/processed/`)

Các file `train.parquet`, `val.parquet`, `test.parquet` tuân thủ schema cố định:

| Cột | Kiểu | Mô tả |
| :--- | :--- | :--- |
| `url` | `string` | URL gốc trước khi chuẩn hóa |
| `normalized_url` | `string` | URL đã chuẩn hóa qua `shared.feature_extractor.normalize_url` |
| `label` | `int64` | `1` = phishing, `0` = benign |
| `source` | `string` | Nguồn dữ liệu (`phishtank`, `openphish`, `alexa_top1m`, `tranco_top1m`, ...) |
| `registrable_domain` | `string` | Tên miền gốc `eTLD+1` dùng làm khóa nhóm chống rò rỉ giữa Train/Val/Test |

Kèm theo `dataset_stats.json` ghi nhận phân bố lớp, tỷ lệ URL có path, và kết quả kiểm tra `0%` trùng lặp domain giữa 3 tập.

## 3. Lệnh Chuẩn bị Dữ liệu

```powershell
# Tải & tiền xử lý tập dữ liệu mẫu nhanh (offline, không cần mạng)
python -m ml_pipeline.download_data --mode sample --sample-size 1000 --offline-sample
python -m ml_pipeline.preprocess --use-sample

# Tải dữ liệu thực tế từ OpenPhish / PhishTank / Alexa (fallback Tranco Top 1M)
python -m ml_pipeline.download_data --mode real --max-benign 50000
python -m ml_pipeline.preprocess
```
