# Phishing Website Detection System (XGBoost + URLNet + Chrome Extension MV3)

Hệ thống phát hiện và ngăn chặn trang web lừa đảo (phishing) theo thời gian thực đạt chuẩn hội đồng **Samsung Innovation Campus 2026**, kết hợp **XGBoost** (40 đặc trưng lexical/structural ngoại tuyến) và **URLNet (PyTorch 1D-CNN + ONNXRuntime)** thông qua **Flask Waitress API** (`< 200ms/request`) và **Chrome Extension (Manifest V3)**.

---

## 1. Sơ đồ Kiến trúc Hệ thống

```mermaid
flowchart TD
    DATA["Dữ liệu thực tế&nbsp;&nbsp;<br/>60.297 URL sạch&nbsp;&nbsp;"]
    SH["Shared Module&nbsp;&nbsp;<br/>40 Đặc trưng URL&nbsp;&nbsp;"]
    ML["Huấn luyện AI&nbsp;&nbsp;<br/>XGBoost + URLNet&nbsp;&nbsp;"]
    API["Backend API&nbsp;&nbsp;<br/>Flask + Waitress&nbsp;&nbsp;"]
    EXT_TAB["Chrome Tab&nbsp;&nbsp;<br/>Chặn tự động&nbsp;&nbsp;"]
    EXT_POP["SOC Dashboard&nbsp;&nbsp;<br/>Quét chủ động&nbsp;&nbsp;"]
    BLK["Trang cảnh báo&nbsp;&nbsp;<br/>Phishing / Lý do&nbsp;&nbsp;"]

    DATA -->|"Split 70/15/15&nbsp;&nbsp;"| ML
    SH -->|"Zero Skew&nbsp;&nbsp;"| ML
    SH -->|"Import trực tiếp&nbsp;&nbsp;"| API
    ML -->|"ONNX + XGBoost&nbsp;&nbsp;"| API
    EXT_TAB -->|"POST /api/check-url&nbsp;&nbsp;"| API
    EXT_POP -->|"POST /api/check-urls&nbsp;&nbsp;"| API
    API -->|"Chặn + reasons&nbsp;&nbsp;"| BLK
```

| Thành phần | Mô tả kỹ thuật chi tiết |
| :--- | :--- |
| **Dữ liệu thực tế** | OpenPhish (`300`), Phishing.Database (`29,997`), Tranco Top 1M (`30,000`); chia Grouped Stratified Split `70/15/15` theo `eTLD+1` (`0%` rò rỉ domain). |
| **Shared Module (`shared/`)** | Nguồn chân lý duy nhất tránh train/serve skew: 40 đặc trưng URL ngoại tuyến, Shannon Entropy, `URLTokenizer` char/word-level và giải thích `reasons`. |
| **Huấn luyện AI (`ml_pipeline/`)** | Huấn luyện XGBoost và mạng 1D-CNN `URLNet` (PyTorch + 10% `<UNK>` dropout), tối ưu ngưỡng trên Validation Set và xuất ONNX (`< 6 MB` artifacts). |
| **Backend API (`backend/`)** | Flask + Waitress WSGI nạp sẵn mô hình vào RAM (`nthread=1`, ONNXRuntime) + `TTLCache`, phục vụ `/api/check-url` và `/api/check-urls` (tối đa 50 URLs). |
| **Chrome Tab (`background.js`)** | Giám sát `chrome.tabs.onUpdated` với timeout `1500ms`, cơ chế fail-open (`OFF`) khi API ngoại tuyến, chuyển hướng phishing sang `blocked.html`. |
| **SOC Dashboard (`popup.html`)** | Kiểm tra chủ động hàng loạt trước khi truy cập (tối đa 50 URL/lần), 3 thẻ KPI, thanh tỷ lệ rủi ro, bộ lọc trạng thái và xuất báo cáo CSV UTF-8 BOM. |

---

## 2. Kết quả Thực nghiệm (Zero Hallucination)

*Toàn bộ số liệu được trích xuất trực tiếp từ [`data/data_provenance.json`](data/data_provenance.json), [`ml_pipeline/results/metrics.json`](ml_pipeline/results/metrics.json), [`ml_pipeline/results/latency_benchmark.json`](ml_pipeline/results/latency_benchmark.json) và đo kiểm trực tiếp trên server.*

| Hạng mục | Kết quả Thực nghiệm | Ngưỡng KPI | Trạng thái |
| :--- | :--- | :---: | :---: |
| **Nguồn dữ liệu thực tế (`data_provenance.json`)** | `60,300` thô → `60,297` sạch (`0` domain trùng giữa Train/Val/Test) | 0% rò rỉ | **PASS** |
| **Ensemble Test Set (`9,039` mẫu, 50/50)** | Accuracy **99.80%** · Precision **99.85%** · Recall **99.76%** · F1 **99.80%** · ROC-AUC **0.9999** | Acc/F1 >= 95%, Rec >= 94% | **PASS** |
| **XGBoost Test Set (`9,039` mẫu)** | Accuracy **98.96%** · Precision **99.47%** · Recall **98.46%** · F1 **98.96%** · ROC-AUC **0.9996** | Acc/F1 >= 95%, Rec >= 94% | **PASS** |
| **URLNet 1D-CNN Test Set (`9,039` mẫu)** | Accuracy **99.59%** · Precision **99.76%** · Recall **99.43%** · F1 **99.59%** · ROC-AUC **0.9995** | Acc/F1 >= 95%, Rec >= 94% | **PASS** |
| **Benchmark 500 HTTP Requests (`/api/check-url`)** | `500/500 OK` · Mean **5.384 ms** · P50 **5.624 ms** · P95 **7.058 ms** · Max **17.749 ms** | `< 200 ms` | **PASS** |
| **Quét Hàng loạt 50 URL (`/api/check-urls`)** | Cache-miss: **69.569 ms** (HTTP) · Cache-hit: **3.554 ms** (HTTP) | `< 200 ms` | **PASS** |
| **Kiểm tra chất lượng mã nguồn** | `ruff`: 0 lỗi · `mypy`: 0 lỗi (15 file) · `pytest`: **27/27 passed** | 100% pass | **PASS** |

Xem phân tích chi tiết phương pháp toán học và kết quả tại [`docs/CAPSTONE_REPORT.md`](docs/CAPSTONE_REPORT.md).

---

## 3. Hướng dẫn Cài đặt Từng bước (Sau khi Clone)

> Yêu cầu: **Python 3.10+** (khuyến nghị Python 3.12 trên Windows). Repository đã đính kèm sẵn trọng số mô hình gọn nhẹ (`< 6 MB` tổng cộng) trong `ml_pipeline/artifacts/` để chạy ngay mà không cần huấn luyện lại.

### Bước 1: Clone repository & Tạo môi trường ảo `.venv`
```powershell
git clone <YOUR_GITHUB_REPO_URL>
cd phishing-detection-system
python -m venv .venv
```

### Bước 2: Cài đặt thư viện
```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

### Bước 3: (Tùy chọn) Cấu hình `.env`
```powershell
Copy-Item .env.example .env
```
Mặc định `.env.example` đã cấu hình sẵn `MODEL_MODE=ensemble` (`xgboost` | `urlnet` | `ensemble`) và `USE_ONNX=true`.

### Bước 4: Khởi động nhanh Backend API (1-Click)
- Nhấp đúp chuột vào file [`start_server.bat`](start_server.bat) ở thư mục gốc (hoặc chạy `.\.venv\Scripts\python.exe -m backend.app`).
- Server sẽ khởi chạy tại `http://127.0.0.1:5000` với 3 endpoints:
  - `GET /api/health`
  - `POST /api/check-url` (phân tích 1 URL thời gian thực)
  - `POST /api/check-urls` (kiểm tra chủ động hàng loạt tối đa 50 URL/lần)

---

## 4. Hướng dẫn Nạp & Sử dụng Chrome Extension (Manifest V3)

1. Mở trình duyệt Chrome, truy cập `chrome://extensions`.
2. Bật **Developer mode** (góc trên bên phải).
3. Bấm **Load unpacked** và chọn thư mục `extension/` trong dự án.
4. Trải nghiệm 2 chế độ bảo vệ:
   - **Chặn tự động theo tab (`background.js`):** Khi mở/chuyển hướng đến trang phishing, hệ thống tự động chuyển hướng sang `blocked.html` hiển thị mức độ rủi ro và dấu hiệu bất thường (`reasons`). Khi backend ngoại tuyến, extension tự động **fail-open** (badge `OFF`) để không làm gián đoạn trình duyệt.
   - **SOC Dashboard kiểm tra chủ động (`popup.html`):** Bấm icon **Phishing Shield**, dán 1 hoặc nhiều URL (tối đa 50 URL/lần), bấm **Phân tích ngay** để xem 3 thẻ KPI tổng quan, thanh tỷ lệ rủi ro, bộ lọc (`Tất cả` | `Lừa đảo` | `An toàn`), điểm thành phần XGBoost/URLNet, lý do phát hiện và nút **Xuất báo cáo CSV**.

---

## 5. Cấu trúc Thư mục Dự án

```text
phishing-detection-system/
├── GEMINI.md                  # Quy tắc kiến trúc, KPI & chuẩn Samsung Innovation Campus 2026
├── start_server.bat           # Launcher 1-click khởi động Flask API bằng .venv
├── README.md                  # Hướng dẫn cài đặt, demo và tái lập thực nghiệm
├── requirements.txt           # Thư viện Python 3.10+ (CPU PyTorch, XGBoost, ONNXRuntime, Flask)
├── pyproject.toml             # Cấu hình ruff, mypy strict và pytest
├── .env.example               # Cấu hình mẫu API (MODEL_MODE=ensemble, USE_ONNX=true)
├── data/                      # Nhật ký truy xuất nguồn gốc & tóm tắt tập dữ liệu
│   ├── data_provenance.json   # URL nguồn tải, timestamp UTC và thống kê lọc
│   ├── dataset_summary.md     # Thống kê phân bố Train/Val/Test
│   ├── raw/                   # Dữ liệu thô (bị bỏ qua bởi .gitignore)
│   └── processed/             # Tập Parquet đã chia (bị bỏ qua bởi .gitignore)
├── shared/                    # Nguồn chân lý duy nhất tránh train/serve skew
│   ├── feature_extractor.py   # 40 đặc trưng offline + Shannon Entropy + giải thích reasons
│   ├── url_tokenizer.py       # Tokenizer char/word-level dùng chung cho URLNet
│   └── exceptions.py          # Hệ thống ngoại lệ chuẩn
├── ml_pipeline/               # Tiền xử lý, huấn luyện, đánh giá & notebook Colab
│   ├── artifacts/             # xgboost_model.json, urlnet.pt, urlnet.onnx, vocab & config
│   └── results/               # metrics.json, latency_benchmark.json, evaluation_report.md, biểu đồ
├── backend/                   # Flask + Waitress REST API & benchmark độ trễ HTTP
├── extension/                 # Chrome Extension Manifest V3 (background.js, SOC popup, blocked.html)
├── docs/CAPSTONE_REPORT.md    # Báo cáo tổng hợp Method & Results cho hội đồng
└── tests/                     # 27 unit & integration tests (pytest)
```

---

## 6. Lệnh Tái lập Huấn luyện & Kiểm thử (CLI)

```powershell
# Tải dữ liệu thực tế & tiền xử lý (70/15/15 theo registrable_domain)
.\.venv\Scripts\python.exe -m ml_pipeline.download_data --mode real --max-benign 30000 --max-phishing 30000
.\.venv\Scripts\python.exe -m ml_pipeline.preprocess

# Huấn luyện XGBoost & URLNet (kèm xuất ONNX; có sẵn ml_pipeline/train_urlnet_colab.ipynb cho Colab GPU)
.\.venv\Scripts\python.exe -m ml_pipeline.train_xgboost
.\.venv\Scripts\python.exe -m ml_pipeline.train_urlnet --device cpu --epochs 6 --batch-size 256

# Đánh giá độc lập trên Test Set & xuất metrics.json
.\.venv\Scripts\python.exe -m ml_pipeline.evaluate

# Kiểm tra tĩnh & chạy toàn bộ test
.\.venv\Scripts\python.exe -m ruff check shared ml_pipeline backend tests
.\.venv\Scripts\python.exe -m mypy shared ml_pipeline backend
.\.venv\Scripts\python.exe -m pytest -v

# Chạy benchmark độ trễ 500 HTTP requests (khi server đang chạy)
.\.venv\Scripts\python.exe -m backend.benchmark --num-requests 500
```
