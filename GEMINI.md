# GEMINI.md — Quy tắc Dự án Hệ thống Phát hiện Phishing

Tài liệu này cố định các quy tắc kiến trúc, chỉ tiêu kỹ thuật (KPIs) và chuẩn mã nguồn bắt buộc cho toàn bộ dự án **Phishing Detection System**. Mọi thay đổi mã nguồn, mô hình và API phải tuân thủ nghiêm ngặt các quy định dưới đây.

---

## 1. Cấu trúc Thư mục Bắt buộc

```text
phishing-detection-system/
├── GEMINI.md          # Tài liệu quy tắc cố định của dự án
├── data/              # Dữ liệu thô và dữ liệu đã làm sạch (PhishTank, OpenPhish, Tranco/Alexa Top 1M)
│   ├── raw/           # Dữ liệu gốc chưa qua xử lý
│   ├── processed/     # Tập train/val/test đã làm sạch và chống rò rỉ dữ liệu
│   └── data_provenance.json  # Nhật ký truy xuất nguồn gốc dữ liệu (URL, UTC timestamp, thống kê lọc)
├── shared/            # Mã nguồn dùng chung giữa ml_pipeline và backend (tránh train/serve skew)
│   ├── feature_extractor.py  # Trích xuất đặc trưng URL thống nhất cho train & inference
│   ├── url_tokenizer.py      # Chuẩn hóa & mã hóa char/word-level dùng chung cho URLNet
│   └── exceptions.py         # Hệ thống ngoại lệ dùng chung
├── ml_pipeline/       # Tiền xử lý, huấn luyện XGBoost & URLNet (CNN), đánh giá và xuất báo cáo
├── backend/           # Flask REST API phục vụ suy luận thời gian thực (< 200ms/request)
├── extension/         # Chrome Extension (Manifest V3) phát hiện, chặn và cảnh báo người dùng
└── tests/             # Unit tests, integration tests và benchmark độ trễ
```

### Quy tắc Chống Sai lệch Đặc trưng (Zero Train/Serve Skew)
- **`shared/feature_extractor.py`** là nguồn chân lý duy nhất (single source of truth) cho việc trích xuất đặc trưng dạng bảng (XGBoost). Cả `ml_pipeline/` và `backend/` bắt buộc import trực tiếp từ `shared/`, nghiêm cấm sao chép hoặc viết lại logic trích xuất đặc trưng ở hai nơi khác nhau.
- **`shared/url_tokenizer.py`** là nguồn chân lý duy nhất cho chuẩn hóa chuỗi và mã hóa token ký tự/từ phục vụ URLNet (CNN).
- Mọi hàm trong `shared/` phải **thuần xác định (deterministic)** và **chỉ xử lý ngoại tuyến (offline/lexical/structural)**; **nghiêm cấm** gọi mạng trực tiếp (DNS, WHOIS, HTTP GET, SSL handshake) trong đường dẫn suy luận đồng bộ để bảo vệ ngưỡng độ trễ < 200ms.

---

## 2. Chỉ tiêu Kỹ thuật Bắt buộc (KPIs)

### 2.1. Chất lượng Mô hình (Đánh giá trên Tập Kiểm thử — Test Set)
Mô hình cuối cùng (và từng mô hình thành phần XGBoost, URLNet, Ensemble) bắt buộc đạt các ngưỡng tối thiểu sau trên tập **Test Set** độc lập:
- **Accuracy** $\ge 95\%$
- **F1-Score** $\ge 95\%$
- **Recall** $\ge 94\%$ *(ưu tiên giảm thiểu False Negatives — bỏ sót trang phishing gây rủi ro trực tiếp cho người dùng)*

### 2.2. Báo cáo Đánh giá Đầy đủ
Mọi lần chạy đánh giá trong `ml_pipeline/` bắt buộc xuất đầy đủ **5 chỉ số**:
1. `Accuracy`
2. `Precision`
3. `Recall`
4. `F1-Score`
5. `ROC-AUC`

Kèm theo Confusion Matrix (TP, FP, TN, FN), ngưỡng phân loại (decision threshold) được chọn trên Validation Set, và so sánh giữa các mô hình (`XGBoost`, `URLNet`, `Ensemble`).

### 2.3. Chống Rò rỉ Dữ liệu (Data Leakage Prevention)
- Phải tách tập dữ liệu theo nhóm domain gốc (`eTLD+1` — Grouped Stratified Split) để cùng một tên miền phishing không xuất hiện đồng thời ở Train và Test.
- Phải xử lý sự chênh lệch cấu trúc URL giữa Alexa Top 1M (thường là domain trần) và PhishTank/OpenPhish (URL đầy đủ kèm path/query) trước khi huấn luyện để tránh mô hình học vẹt đặc trưng giả.
- Mọi bước hiệu chỉnh siêu tham số và tối ưu ngưỡng quyết định (threshold tuning nhằm đạt Recall $\ge 94\%$) chỉ được thực hiện trên **Validation Set**, tuyệt đối không điều chỉnh theo **Test Set**.

### 2.4. Hiệu năng API (Latency)
- **Tổng độ trễ (End-to-End Latency) của Flask API bắt buộc $< 200\text{ ms/request}$** (kiểm chứng cả trung bình và P95 trên môi trường chạy thực tế CPU).
- Bắt buộc nạp sẵn mô hình (XGBoost, URLNet, vocabulary, scaler/config) **một lần duy nhất khi khởi động server** (startup preloading), không nạp lại theo từng request.
- Chạy PyTorch URLNet ở chế độ `eval()` + `torch.inference_mode()` (khuyến khích hỗ trợ ONNX Runtime trên CPU) và áp dụng bộ nhớ đệm TTL (in-memory cache) cho các URL kiểm tra lặp lại.
- Mỗi response API nên trả về trường `latency_ms` để giám sát hiệu năng liên tục.

---

## 3. Chuẩn Mã nguồn (Coding Standards)

- **Phiên bản Python:** Python **3.10+** (môi trường hiện tại: Python 3.12). Sử dụng cú pháp type union hiện đại (`X | Y`, `list[str]`, `dict[str, float]`).
- **Type Hints bắt buộc:** 100% hàm, phương thức, tham số, giá trị trả về và thuộc tính lớp phải khai báo type hints đầy đủ.
- **Xử lý Ngoại lệ Rõ ràng:**
  - Sử dụng hệ thống custom exceptions định nghĩa trong `shared/exceptions.py` (`PhishingDetectionError`, `InvalidURLError`, `FeatureExtractionError`, `ModelLoadError`, `ModelInferenceError`).
  - Nghiêm cấm `except:` trần hoặc nuốt lỗi im lặng. Mọi khối `try/except` phải bắt đúng loại ngoại lệ cụ thể, ghi log có cấu trúc (`logging`) và trả mã lỗi HTTP phù hợp (400/422/500/503) ở tầng Flask API.
- **Tái lập (Reproducibility):** Cố định random seed (`42`) trong tiền xử lý, chia dữ liệu và huấn luyện mô hình.
- **Chrome Extension (Manifest V3):**
  - Tuân thủ nghiêm ngặt CSP của Manifest V3 (không inline script trong HTML).
  - Giao tiếp với Flask API luôn có timeout rõ ràng (`AbortController`) và cơ chế **fail-open** có cảnh báo trạng thái trên badge khi backend ngoại tuyến để không làm treo trình duyệt.

---

## 4. Tiêu chuẩn Hội đồng Samsung Innovation Campus 2026

### 4.1. Nguyên tắc Trung thực & Trích dẫn Nguồn (Zero Hallucination)
- **Nghiêm cấm dữ liệu giả lập trong kết quả chính thức:** Tuyệt đối không sử dụng dữ liệu giả lập (`synthetic`/`mock` data) trong huấn luyện chính thức hoặc bất kỳ báo cáo kết quả nào (dữ liệu mẫu tổng hợp chỉ được phép dùng cho unit test / smoke test kỹ thuật và phải tách biệt rõ ràng).
- **Truy xuất nguồn gốc dữ liệu bắt buộc (`data/data_provenance.json`):** Mọi nguồn dữ liệu tải về (PhishTank, OpenPhish, Tranco/Alexa) bắt buộc ghi nhật ký tự động vào `data/data_provenance.json`, gồm đầy đủ:
  - URL nguồn tải chính xác (`source_url`)
  - Thời gian tải theo chuẩn UTC ISO-8601 (`downloaded_at_utc`)
  - Số lượng mẫu thô ban đầu (`raw_count`)
  - Số mẫu bị loại do trùng lặp hoặc lỗi định dạng (`dropped_invalid_count`, `dropped_duplicate_count`, `dropped_conflicting_count`)
  - Số mẫu sạch cuối cùng (`clean_count`)
- **Số liệu thực nghiệm truy xuất tự động (`metrics.json`):** Mọi chỉ số đánh giá (`Accuracy`, `Precision`, `Recall`, `F1-Score`, `ROC-AUC`, `Latency`) trình bày trong báo cáo bắt buộc phải được đọc/sinh tự động từ file kết quả thực nghiệm (`metrics.json`); tuyệt đối không tự ước lượng hay điền số thủ công.

### 4.2. Nguyên tắc Tự xây dựng & Tinh gọn Kiến trúc (From-Scratch & Explainable)
- **Không lạm dụng hộp đen:** Hạn chế tối đa các thư viện tự động hóa hộp đen (AutoML, framework wrapper phức tạp che giấu cơ chế tính toán).
- **Tường minh từng bước toán học:** Các bước tiền xử lý URL, tính toán Shannon Entropy ($H(X) = -\sum p_i \log_2 p_i$), tách thành phần tên miền và kiến trúc mạng CNN (`URLNet`) phải được viết tường minh bằng Python/NumPy/PyTorch cơ bản để người thực hiện có thể giải thích rõ từng dòng toán học trước hội đồng.
- **Kiến trúc tinh gọn, trực diện:** Giữ cấu trúc mã nguồn rõ ràng, thẳng hàng, không tạo thêm các lớp trừu tượng (abstraction layers) dư thừa gây khó hiểu.
