# Báo cáo Dự án Capstone: Hệ thống Phát hiện & Ngăn chặn Trang web Phishing Thời gian Thực

**Chuẩn Hội đồng Đánh giá Samsung Innovation Campus 2026**  
*Mọi số liệu dữ liệu, đánh giá mô hình và độ trễ trong báo cáo này được trích xuất trực tiếp từ các tệp thực nghiệm tự động (`data/data_provenance.json`, `ml_pipeline/results/metrics.json`, `ml_pipeline/results/latency_benchmark.json`) và kết quả chạy kiểm chứng thực tế.*

---

## 1. Tổng quan & Bảng KPI Thực nghiệm

Hệ thống kết hợp học máy truyền thống (**XGBoost** trên 40 đặc trưng từ vựng/cấu trúc) và học sâu (**URLNet 1D-CNN** trích xuất biểu diễn ký tự và từ trực tiếp từ URL, tối ưu suy luận qua **ONNXRuntime**) phục vụ bảo vệ người dùng theo thời gian thực qua **Flask REST API** và **Chrome Extension (Manifest V3)**.

| Chỉ tiêu Kỹ thuật (KPI) | Ngưỡng Bắt buộc (`GEMINI.md`) | Kết quả Thực nghiệm (`Ensemble`) | Trạng thái |
| :--- | :---: | :---: | :---: |
| **Accuracy (Test Set)** | $\ge 95.00\%$ | **99.80%** (`0.9980`) | **PASS** |
| **F1-Score (Test Set)** | $\ge 95.00\%$ | **99.80%** (`0.9980`) | **PASS** |
| **Recall (Test Set)** | $\ge 94.00\%$ | **99.76%** (`0.9976`) | **PASS** |
| **Độ trễ API đơn lẻ (P95 / Mean)** | $< 200\text{ ms/request}$ | **7.058 ms (P95)** / **5.384 ms (Mean)** | **PASS** |
| **Độ trễ Quét Hàng loạt 50 URL** | $< 200\text{ ms}$ | **69.569 ms (Cache-miss)** / **3.554 ms (Cache-hit)** | **PASS** |
| **Rò rỉ tên miền (`eTLD+1`)** | 0% trùng giữa Train/Val/Test | **0 domain trùng lặp** (`domain_leakage_free: true`) | **PASS** |

---

## 2. Dữ liệu & Truy xuất Nguồn gốc (Data Provenance)

Toàn bộ dữ liệu huấn luyện và đánh giá chính thức sử dụng **100% dữ liệu thực tế** (`contains_synthetic_data: false`), được ghi nhận tự động tại [data_provenance.json](file:///d:/phishing-detection-system/data/data_provenance.json) và [dataset_summary.md](file:///d:/phishing-detection-system/data/dataset_summary.md):

| Nguồn | Nhãn | URL Nguồn Tải | Thời gian tải (UTC) | Mẫu thô | Lỗi định dạng | Trùng lặp / Xung đột | Mẫu sạch cuối |
| :--- | :---: | :--- | :--- | ---: | ---: | ---: | ---: |
| `openphish` | Phishing (`1`) | `https://openphish.com/feed.txt` | `2026-12-14T14:14:08.643319+00:00` | 300 | 0 | 0 | **300** |
| `phishing_database` | Phishing (`1`) | `https://raw.githubusercontent.com/Phishing-Database/Phishing.Database/master/phishing-links-ACTIVE.txt` | `2026-12-14T14:14:14.284884+00:00` | 30,000 | 3 | 0 | **29,997** |
| `tranco_top1m` | Benign (`0`) | `https://tranco-list.eu/top-1m.csv.zip` | `2026-12-14T14:14:18.680577+00:00` | 30,000 | 0 | 0 | **30,000** |
| **Tổng cộng** | — | — | — | **60,300** | **3** | **0** | **60,297** |

### Chống Rò rỉ & Xử lý Lệch Cấu trúc URL
- **Grouped Stratified Split (70% / 15% / 15%, `seed=42`):** Phân chia theo `registrable_domain` (`eTLD+1` trích xuất ngoại tuyến qua `tldextract`) bảo đảm cùng một tên miền không xuất hiện đồng thời ở Train, Validation và Test (`161` domain giao giữa nguồn sạch và nguồn phishing được cô lập nguyên nhóm vào từng tập):
  - `train`: **42,179** mẫu (`21,184` phishing / `20,995` benign; `27,832` unique domains)
  - `val`: **9,079** mẫu (`4,573` phishing / `4,506` benign; `6,005` unique domains)
  - `test`: **9,039** mẫu (`4,540` phishing / `4,499` benign; `6,060` unique domains)
- **Xử lý lệch cấu trúc bare-domain vs full-URL:** Dữ liệu gốc từ Tranco Top 1M chỉ chứa domain gốc (`benign_has_path_before = 0.00%`), trong khi nguồn phishing chứa `99.34%` URL có path/query. Bộ tiền xử lý bổ sung đa dạng path/slug/query và giao thức HTTP/HTTPS cho `64.70%` domain sạch (`benign_has_path_after = 64.70%`) nhằm ngăn mô hình học vẹt đặc trưng giả.

---

## 3. Method (Phương pháp & Kiến trúc Hệ thống)

### 3.1. Kiến trúc Zero Train/Serve Skew (`shared/`)
- **[shared/feature_extractor.py](file:///d:/phishing-detection-system/shared/feature_extractor.py):** Là nguồn chân lý duy nhất dùng chung giữa `ml_pipeline/` và `backend/`, trích xuất **40 đặc trưng thuần lexical/structural ngoại tuyến** (không gọi DNS/WHOIS/HTTP để giữ độ trễ ổn định, trung bình **0.1766 ms/URL**):
  - Nhóm độ dài & cấu trúc (`url_length`, `host_length`, `domain_length`, `subdomain_length`, `path_length`, `query_length`, `fragment_length`, `tld_length`, `num_subdomains`, `path_depth`, `query_param_count`).
  - Nhóm mật độ ký tự & bất thường kỹ thuật (`digit_ratio`, `letter_ratio`, `special_char_ratio`, `has_ip_address` hỗ trợ IPv4/IPv6/Hex/Decimal IP, `is_punycode`, `has_non_standard_port`, `is_url_shortener`, `is_suspicious_tld`, `brand_impersonation_flag`, `suspicious_keyword_count`).
  - Nhóm lý thuyết thông tin tường minh: **Shannon Entropy** tính trực tiếp theo công thức $H(X) = -\sum p_i \log_2 p_i$ cho toàn bộ URL (`url_entropy`), hostname (`host_entropy`), và path (`path_entropy`), cùng hàm `explain_signals()` ánh xạ trực tiếp các dấu hiệu bất thường sang danh sách `reasons` tiếng Việt dễ hiểu.
- **[shared/url_tokenizer.py](file:///d:/phishing-detection-system/shared/url_tokenizer.py):** Chuẩn hóa URL và mã hóa đồng thời cấp độ ký tự (`max_char_len=200`, `char_vocab=96`) và cấp độ từ tách theo dấu phân cách (`max_word_len=50`, `word_vocab=11,957` học duy nhất trên Train set).

### 3.2. Mô hình Học máy & Học sâu Tự xây dựng
- **XGBoost ([ml_pipeline/train_xgboost.py](file:///d:/phishing-detection-system/ml_pipeline/train_xgboost.py)):** Huấn luyện trên 40 đặc trưng từ `URLFeatureExtractor` với `scale_pos_weight = 0.991` và `early_stopping_rounds = 30`. Thuật toán tìm ngưỡng quyết định (`find_optimal_threshold`) quét lưới `181` mức trên Validation Set để ưu tiên đạt `Recall >= 94%` đồng thời tối đa hóa `F1-Score` và `Accuracy` (`decision_threshold = 0.560`).
- **URLNet 1D-CNN ([ml_pipeline/urlnet_model.py](file:///d:/phishing-detection-system/ml_pipeline/urlnet_model.py), [ml_pipeline/train_urlnet.py](file:///d:/phishing-detection-system/ml_pipeline/train_urlnet.py)):** Mạng 1D-CNN hai nhánh viết tường minh bằng PyTorch (`Char-CNN` với kernels `3, 4, 5, 6` + `Word-CNN` với kernels `3, 4, 5` + Global Max Pooling $\max_t \text{ReLU}(\text{Conv}_k(x))$ + MLP). Áp dụng **10% word `<UNK>` dropout** lúc huấn luyện để tránh overfitting vào các slug chưa từng thấy, sau đó xuất sang ONNX (`urlnet.onnx`) và kiểm tra sai số số học `< 1e-4` với ONNXRuntime.
- **Ensemble Blending ([ml_pipeline/evaluate.py](file:///d:/phishing-detection-system/ml_pipeline/evaluate.py)):** Tối ưu trọng số kết hợp trên Validation Set trong khoảng `[0.30, 0.70]`, chọn `alpha = 0.50` ($P_{\text{ens}} = 0.5 \cdot P_{\text{XGBoost}} + 0.5 \cdot P_{\text{URLNet}}$) tại ngưỡng `decision_threshold = 0.500`.

### 3.3. Kiến trúc Backend & Tính năng Kiểm tra Chủ động Hàng loạt (Pre-visit Batch URL Analysis)
1. **Luồng Chặn Tự động Thời gian Thực (`POST /api/check-url` + `background.js`):**
   - `backend/app.py` nạp sẵn mô hình XGBoost (`nthread=1`), ONNXRuntime URLNet (`intra_op_num_threads=1`), tokenizer và cấu hình vào RAM một lần duy nhất khi khởi động Waitress WSGI server, kết hợp `TTLCache(maxsize=10000, ttl=300s)`.
   - Service Worker `extension/background.js` lắng nghe `chrome.tabs.onUpdated`, gọi `POST /api/check-url` với timeout `1500ms` (fail-open gắn badge `OFF` khi server ngoại tuyến), và chuyển hướng ngay sang `blocked.html` hiển thị `risk_score` cùng danh sách `reasons` nếu phát hiện phishing.
2. **Luồng Kiểm tra Chủ động Hàng loạt (`POST /api/check-urls` + SOC Dashboard Popup):**
   - **Backend (`POST /api/check-urls`):** Tiếp nhận danh sách JSON `{"urls": [...]}` (giới hạn tối đa **50 URL/request** để bảo vệ độ trễ), tự động lọc khoảng trắng/trùng lặp, chạy `predict_batch()` tái sử dụng trực tiếp mô hình đang nạp trong RAM và `TTLCache`. Các URL sai định dạng được tách riêng vào `invalid_urls` mà không làm gián đoạn quá trình quét các URL hợp lệ. Kết quả trả về gồm `summary` (`total_scanned`, `benign_count`, `phishing_count`, `phishing_rate_percent`, `cache_hits`, `total_latency_ms`) và mảng `results` chứa điểm thành phần `model_scores` (`xgboost`, `urlnet`) cùng `reasons`.
   - **Chrome Extension SOC Dashboard (`extension/popup.html`, `popup.css`, `popup.js`):** Thiết kế theo phong cách Dashboard an ninh mạng (chiều rộng `440px`, cuộn mượt, tuân thủ nghiêm CSP Manifest V3 — không inline script):
     - Giữ thẻ trạng thái nhanh của tab hiện tại ở đầu popup cùng công tắc bật/tắt bảo vệ tự động.
     - Khu vực nhập liệu đa dòng (`textarea`) cho phép dán 1 hoặc nhiều URL (tối đa 50 URL), tự động lọc dòng trống/trùng lặp trước khi gửi, kèm bộ đếm URL trực tiếp và nút **"Phân tích ngay"** / **"Xóa trắng"**.
     - 3 thẻ KPI tổng quan (**Tổng đã quét**, **An toàn**, **Lừa đảo**), thanh tỷ lệ rủi ro trực quan và `total_latency_ms`.
     - Bộ lọc theo trạng thái (`Tất cả` | `Lừa đảo` | `An toàn`), thẻ chi tiết từng URL hiển thị nhãn, `Risk Score %`, điểm thành phần `XGBoost` vs `URLNet`, dấu hiệu `reasons`, và nút **"Xuất báo cáo CSV"** (định dạng UTF-8 BOM).

---

## 4. Results (Kết quả Thực nghiệm)

### 4.1. Đánh giá Chất lượng Mô hình trên Tập Test Độc lập (`9,039` mẫu)
Số liệu trích xuất trực tiếp từ [metrics.json](file:///d:/phishing-detection-system/ml_pipeline/results/metrics.json):

| Mô hình | Threshold | Accuracy | Precision | Recall | F1-Score | ROC-AUC | TP | FP | TN | FN | KPI Gate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **XGBoost** | 0.560 | 98.96% | 99.47% | 98.46% | 98.96% | 0.9996 | 4,470 | 24 | 4,475 | 70 | **PASS** |
| **URLNet (1D-CNN)** | 0.580 | 99.59% | 99.76% | 99.43% | 99.59% | 0.9995 | 4,514 | 11 | 4,488 | 26 | **PASS** |
| **Ensemble (50/50)** | **0.500** | **99.80%** | **99.85%** | **99.76%** | **99.80%** | **0.9999** | **4,529** | **7** | **4,492** | **11** | **PASS** |

- **Nhận xét:** Kết hợp XGBoost và URLNet giúp giảm cả False Positives (`7` trên `4,499` URL sạch) lẫn False Negatives (`11` trên `4,540` URL phishing), vượt trội cả hai mô hình thành phần trên tất cả 5 chỉ số.
- **Top 10 Đặc trưng quan trọng nhất (XGBoost Gain):** `is_https` (60.57%), `num_digits` (10.92%), `suspicious_keyword_count` (6.90%), `subdomain_length` (3.10%), `brand_impersonation_flag` (2.47%), `is_url_shortener` (1.85%), `path_length` (1.61%), `num_slashes` (1.31%), `url_length` (1.10%), `num_dots` (1.01%).

### 4.2. Kết quả Benchmark Hiệu năng API Thời gian Thực
1. **Benchmark 500 HTTP Request Đơn lẻ (`POST /api/check-url`, đọc từ [latency_benchmark.json](file:///d:/phishing-detection-system/ml_pipeline/results/latency_benchmark.json)):**
   - Tỷ lệ thành công: **500 / 500** (`error_count: 0`, `model_mode: "ensemble"`, `onnx_active: true`).
   - **Tổng hợp 500 requests (HTTP round-trip):** Mean **`5.384 ms`**, P50 **`5.624 ms`**, P95 **`7.058 ms`**, P99 **`7.734 ms`**, Max **`17.749 ms`**.
   - **400 requests Cache-Miss:** Mean **`5.879 ms`**, P95 **`7.095 ms`**, Max **`12.524 ms`**.
   - **100 requests Cache-Hit:** Mean **`3.406 ms`**, P95 **`5.175 ms`**.
   - **Thời gian xử lý nội bộ server (`overall_server_ms`):** Mean **`2.678 ms`**, P95 **`4.047 ms`**.

2. **Kiểm chứng Thực tế Endpoint Quét Chủ động Hàng loạt (`POST /api/check-urls`):**
   - **Lô 10 URL thực tế từ `test.parquet` (5 Benign + 5 Phishing, Cache-Miss):** Trả về chính xác `benign_count=5`, `phishing_count=5`, `total_latency_ms = 18.001 ms` (tổng thời gian HTTP client `20.269 ms`).
   - **Lô tối đa 50 URL thực tế từ `test.parquet` (25 Benign + 25 Phishing, Cache-Miss):** Trả về chính xác `benign_count=25`, `phishing_count=25`, `total_latency_ms = 66.596 ms` (tổng thời gian HTTP client `69.569 ms`).
   - **Lô tối đa 50 URL lặp lại (Cache-Hit 50/50):** `total_latency_ms = 0.988 ms` (tổng thời gian HTTP client `3.554 ms`).

### 4.3. Kết quả Kiểm thử Tự động & Kiểm tra Tĩnh
- **`ruff check shared ml_pipeline backend tests`:** `All checks passed!` (0 lỗi).
- **`mypy shared ml_pipeline backend`:** `Success: no issues found in 15 source files` (100% strict type hints).
- **`pytest -v`:** **27 passed in 7.44s** (bao gồm kiểm thử trích xuất đặc trưng, không rò rỉ dữ liệu, ONNX parity, API đơn lẻ `/api/check-url`, API hàng loạt `/api/check-urls` kèm giới hạn 50 URL & cache, và tuân thủ CSP Manifest V3 của Chrome Extension).

---

## 5. Kết luận & Hướng phát triển

Hệ thống đã đáp ứng vượt mức toàn bộ chỉ tiêu kỹ thuật đề ra cho cả hai chế độ bảo vệ: **chặn thụ động theo thời gian thực khi người dùng duyệt web** (`< 7.1 ms` P95) và **kiểm tra chủ động hàng loạt trước khi truy cập** (quét 50 URL trong `< 70 ms` trên CPU). Trong tương lai có thể mở rộng thêm danh sách tên miền nội địa Việt Nam và hỗ trợ kiểm tra liên kết trực tiếp từ email/tệp văn bản.
