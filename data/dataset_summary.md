# Tóm tắt Dữ liệu & Truy xuất Nguồn gốc (Data Provenance)

- **Chế độ dữ liệu (`mode`):** `real`
- **Chứa dữ liệu giả lập (`contains_synthetic_data`):** `False`
- **Thời gian tiền xử lý (UTC):** `2026-12-14T14:37:40.890884+00:00`
- **Kiểm tra chống rò rỉ tên miền (`domain_leakage_free`):** `True` (0 domain giao nhau giữa Train / Val / Test)

## 1. Bảng Truy xuất Nguồn gốc Dữ liệu (`data_provenance.json`)

| Nguồn | Nhãn | URL Nguồn Tải | Thời gian tải (UTC) | Mẫu thô | Lỗi định dạng | Xung đột nhãn | Trùng lặp | Mẫu sạch cuối |
| :--- | :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `openphish` | Phishing (1) | `https://openphish.com/feed.txt` | `2026-12-14T14:14:08.643319+00:00` | 300 | 0 | 0 | 0 | 300 |
| `phishing_database` | Phishing (1) | `https://raw.githubusercontent.com/Phishing-Database/Phishing.Database/master/phishing-links-ACTIVE.txt` | `2026-12-14T14:14:14.284884+00:00` | 30,000 | 3 | 0 | 0 | 29,997 |
| `tranco_top1m` | Benign (0) | `https://tranco-list.eu/top-1m.csv.zip` | `2026-12-14T14:14:18.680577+00:00` | 30,000 | 0 | 0 | 0 | 30,000 |
| **Tổng cộng** | — | — | — | **60,300** | **3** | **0** | **0** | **60,297** |

## 2. Phân bố Tập Huấn luyện / Kiểm định / Kiểm thử (Grouped Stratified 70/15/15)

| Tập dữ liệu | Tổng mẫu | Phishing (1) | Benign (0) | Tỷ lệ Phishing | Unique eTLD+1 Domains |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `train` | 42,179 | 21,184 | 20,995 | 50.22% | 27,832 |
| `val` | 9,079 | 4,573 | 4,506 | 50.37% | 6,005 |
| `test` | 9,039 | 4,540 | 4,499 | 50.23% | 6,060 |

## 3. Xử lý Lệch Cấu trúc URL (Bare-Domain vs Full-URL Bias)

- **Áp dụng cân bằng path/scheme cho domain sạch:** `True`
- **Tỷ lệ URL Benign có path trước xử lý:** `0.00%`
- **Tỷ lệ URL Benign có path sau xử lý:** `64.70%`
- **Tỷ lệ URL Phishing có path:** `99.34%`
