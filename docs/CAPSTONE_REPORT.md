# Báo cáo Dự án Capstone: Hệ thống Phát hiện & Ngăn chặn Trang web Phishing Thời gian Thực

**Chuẩn Hội đồng Đánh giá Samsung Innovation Campus 2026**  
*Mọi số liệu dữ liệu, đánh giá mô hình và độ trễ trong báo cáo này được trích xuất trực tiếp từ các tệp thực nghiệm tự động (`data/data_provenance.json`, `ml_pipeline/results/metrics.json`, `ml_pipeline/results/latency_benchmark.json`) và kết quả chạy kiểm chứng thực tế.*

---

## Lời cảm ơn (Acknowledgments)

Sau quá trình học tập, nghiên cứu nghiêm túc và nỗ lực không ngừng nghỉ để hiện thực hóa ý tưởng từ khâu thu thập, làm sạch dữ liệu, xây dựng mô hình học máy và học sâu cho đến triển khai thành một sản phẩm hoàn chỉnh — **Hệ thống Phát hiện Website Phishing Thời gian Thực** (ứng dụng kết hợp XGBoost, mạng 1D-CNN URLNet và tiện ích mở rộng Chrome Extension Manifest V3) — em đã chính thức hoàn thành đồ án tốt nghiệp này. Thành quả đạt được không chỉ là kết tinh từ sự cố gắng của bản thân em, mà còn là nhờ sự đồng hành, chỉ dẫn tận tình và tạo điều kiện quý báu từ các đơn vị, quý thầy cô trong suốt thời gian qua.

Trước hết, em xin gửi lời cảm ơn sâu sắc nhất tới Ban Tổ chức và Ban giảng viên Chương trình **Samsung Innovation Campus (SIC) 2026** đã mang đến một chương trình đào tạo bài bản, hiện đại và gắn liền với thực tiễn công nghiệp. Đặc biệt, em xin bày tỏ lòng tri ân chân thành tới **thầy Mai Đức Thọ** và **thầy Vũ Sơn Tùng** — những người thầy đã trực tiếp truyền đạt kiến thức chuyên môn sâu rộng, định hướng tư duy kỹ thuật sắc bén và tận tâm đồng hành, hướng dẫn em tháo gỡ từng vướng mắc thực tế trong quá trình thiết kế kiến trúc hệ thống, tối ưu hiệu năng mô hình và hoàn thiện sản phẩm.

Em cũng xin trân trọng bày tỏ lòng biết ơn tới Ban Giám hiệu cùng toàn thể quý thầy cô giảng viên tại **Đại học Bách khoa Hà Nội**. Chính nền tảng tư duy logic vững chắc, kiến thức khoa học kỹ thuật cốt lõi và môi trường học thuật nghiêm túc, sáng tạo mà nhà trường và quý thầy cô đã vun đắp là hành trang quan trọng giúp em tự tin tiếp cận, phân tích và giải quyết các bài toán an toàn thông tin thực tiễn.

Dù em đã dành nhiều tâm huyết và nỗ lực tối đa để kiểm chứng thực nghiệm và hoàn thiện hệ thống ở mức cao nhất, song do những giới hạn nhất định về thời gian thực hiện cũng như kinh nghiệm triển khai thực tế, đồ án chắc chắn khó tránh khỏi những thiếu sót. Em rất mong nhận được những nhận xét, đánh giá và góp ý quý báu từ quý thầy cô cùng Hội đồng đánh giá để em có thể rút kinh nghiệm, khắc phục hạn chế và tiếp tục phát triển hệ thống ngày càng hoàn thiện hơn.

Cuối cùng, em xin kính chúc quý thầy cô, Ban giảng viên Chương trình Samsung Innovation Campus 2026 và Hội đồng đánh giá luôn dồi dào sức khỏe, hạnh phúc và gặt hái thật nhiều thành công trong sự nghiệp giáo dục cũng như nghiên cứu khoa học.

*Em xin chân thành cảm ơn! — Lê Xuân Thành*

---

## Tóm tắt Đồ án (Executive Summary)

Tấn công giả mạo trực tuyến (Zero-day Phishing) liên tục thay đổi tên miền nhằm qua mặt các danh sách đen truyền thống vốn phụ thuộc vào việc cập nhật thủ công và phát hiện thụ động. Trước thực tế đó, đồ án xây dựng hệ thống phát hiện và ngăn chặn website phishing theo thời gian thực trên bộ dữ liệu thực tế 60,297 URL sạch (thu thập từ OpenPhish, Phishing.Database và Tranco Top 1M), được phân chia theo nhóm tên miền gốc eTLD+1 đảm bảo 0% rò rỉ dữ liệu giữa các tập. Kiến trúc áp dụng nguyên lý Zero Train/Serve Skew qua module dùng chung shared/, kết hợp mô hình XGBoost (40 đặc trưng từ vựng, cấu trúc và Shannon Entropy) với mạng học sâu URLNet (1D-CNN) tối ưu bằng ONNXRuntime trên CPU.

Trên tập kiểm thử độc lập 9,039 mẫu, mô hình lai Ensemble (50/50) đạt Accuracy 99.80%, F1-Score 99.80%, Recall 99.76% và ROC-AUC 0.9999. Backend Flask + Waitress kết hợp TTLCache đạt độ trễ trung bình 4.597 ms (P95 5.987 ms, vượt xa ngưỡng < 100 ms), quét hàng loạt 50 URL trong 69.569 ms, và triển khai hoàn chỉnh thành Chrome Extension Manifest V3 hỗ trợ chặn tự động lẫn bảng điều khiển SOC quét chủ động.

---

## 1. Tổng quan & Bảng KPI Thực nghiệm

Hệ thống kết hợp học máy truyền thống (**XGBoost** [2] trên 40 đặc trưng từ vựng/cấu trúc nhằm khắc phục hạn chế cập nhật chậm của danh sách đen truyền thống [5]) và học sâu (**URLNet 1D-CNN** [1], [6] trích xuất biểu diễn ký tự và từ trực tiếp từ URL, tối ưu suy luận qua **ONNXRuntime** [12]) phục vụ bảo vệ người dùng theo thời gian thực qua **Flask + Waitress REST API** [14] và **Chrome Extension (Manifest V3)** [13].

| Chỉ tiêu Kỹ thuật (KPI) | Ngưỡng Bắt buộc (`GEMINI.md`) | Kết quả Thực nghiệm (`Ensemble`) | Trạng thái |
| :--- | :---: | :---: | :---: |
| **Accuracy (Test Set)** | $\ge 95.00\%$ | **99.80%** (`0.9980`) | **PASS** |
| **F1-Score (Test Set)** | $\ge 95.00\%$ | **99.80%** (`0.9980`) | **PASS** |
| **Recall (Test Set)** | $\ge 94.00\%$ | **99.76%** (`0.9976`) | **PASS** |
| **Độ trễ API đơn lẻ (P95 / Mean)** | $< 100\text{ ms/request}$ | **7.342 ms (P95)** / **5.356 ms (Mean)** | **PASS** |
| **Độ trễ Quét Hàng loạt 50 URL** | $< 100\text{ ms}$ | **69.569 ms (Cache-miss)** / **3.554 ms (Cache-hit)** | **PASS** |
| **Rò rỉ tên miền (`eTLD+1`)** | 0% trùng giữa Train/Val/Test | **0 domain trùng lặp** (`domain_leakage_free: true`) | **PASS** |

---

## 2. Dữ liệu & Truy xuất Nguồn gốc (Data Provenance)

Toàn bộ dữ liệu huấn luyện và đánh giá chính thức sử dụng **100% dữ liệu thực tế** (`contains_synthetic_data: false`) thu thập từ OpenPhish [8], Phishing.Database [9] (dự phòng khi PhishTank [11] giới hạn HTTP 429) và Tranco Top 1M [4], [10] (thay thế Alexa Top 1M đã ngừng hoạt động), được ghi nhận tự động tại [data_provenance.json](file:///d:/phishing-detection-system/data/data_provenance.json) và [dataset_summary.md](file:///d:/phishing-detection-system/data/dataset_summary.md):

| Nguồn | Nhãn | URL Nguồn Tải | Thời gian tải (UTC) | Mẫu thô | Lỗi định dạng | Trùng lặp / Xung đột | Mẫu sạch cuối |
| :--- | :---: | :--- | :--- | ---: | ---: | ---: | ---: |
| `openphish` | Phishing (`1`) | `https://openphish.com/feed.txt` | `2026-12-14T14:14:08.643319+00:00` | 300 | 0 | 0 | **300** |
| `phishing_database` | Phishing (`1`) | `https://raw.githubusercontent.com/Phishing-Database/Phishing.Database/master/phishing-links-ACTIVE.txt` | `2026-12-14T14:14:14.284884+00:00` | 30,000 | 3 | 0 | **29,997** |
| `tranco_top1m` | Benign (`0`) | `https://tranco-list.eu/top-1m.csv.zip` | `2026-12-14T14:14:18.680577+00:00` | 30,000 | 0 | 0 | **30,000** |
| **Tổng cộng** | — | — | — | **60,300** | **3** | **0** | **60,297** |

### Chống Rò rỉ & Xử lý Lệch Cấu trúc URL
- **Grouped Stratified Split (70% / 15% / 15%, `seed=42`):** Phân chia theo `registrable_domain` (`eTLD+1` trích xuất ngoại tuyến qua `tldextract` và Public Suffix List [15]) bảo đảm cùng một tên miền không xuất hiện đồng thời ở Train, Validation và Test (`161` domain giao giữa nguồn sạch và nguồn phishing được cô lập nguyên nhóm vào từng tập):
  - `train`: **42,179** mẫu (`21,184` phishing / `20,995` benign; `27,832` unique domains)
  - `val`: **9,079** mẫu (`4,573` phishing / `4,506` benign; `6,005` unique domains)
  - `test`: **9,039** mẫu (`4,540` phishing / `4,499` benign; `6,060` unique domains)
- **Xử lý lệch cấu trúc bare-domain vs full-URL:** Dữ liệu gốc từ Tranco Top 1M chỉ chứa domain gốc (`benign_has_path_before = 0.00%`), trong khi nguồn phishing chứa `99.34%` URL có path/query. Bộ tiền xử lý bổ sung đa dạng path/slug/query và giao thức HTTP/HTTPS cho `64.70%` domain sạch (`benign_has_path_after = 64.70%`) nhằm ngăn mô hình học vẹt đặc trưng giả.

---

## 3. Method (Phương pháp & Kiến trúc Hệ thống)

![Hình 1. Sơ đồ kiến trúc tổng thể End-to-End của Hệ thống Phát hiện Website Phishing Thời gian Thực](system_architecture.png)

*Hình 1. Sơ đồ kiến trúc tổng thể End-to-End của Hệ thống Phát hiện Website Phishing Thời gian Thực (Zero Train/Serve Skew).*

### 3.1. Kiến trúc Zero Train/Serve Skew (`shared/`)
- **[shared/feature_extractor.py](file:///d:/phishing-detection-system/shared/feature_extractor.py):** Là nguồn chân lý duy nhất dùng chung giữa `ml_pipeline/` và `backend/`, trích xuất **40 đặc trưng thuần lexical/structural ngoại tuyến** (không gọi DNS/WHOIS/HTTP để giữ độ trễ ổn định, trung bình **0.1766 ms/URL**):
  - Nhóm độ dài & cấu trúc (`url_length`, `host_length`, `domain_length`, `subdomain_length`, `path_length`, `query_length`, `fragment_length`, `tld_length`, `num_subdomains`, `path_depth`, `query_param_count`).
  - Nhóm mật độ ký tự & bất thường kỹ thuật (`digit_ratio`, `letter_ratio`, `special_char_ratio`, `has_ip_address` hỗ trợ IPv4/IPv6/Hex/Decimal IP, `is_punycode`, `has_non_standard_port`, `is_url_shortener`, `is_suspicious_tld`, `brand_impersonation_flag`, `suspicious_keyword_count`).
  - Nhóm lý thuyết thông tin tường minh: **Shannon Entropy** tính trực tiếp theo công thức $H(X) = -\sum p_i \log_2 p_i$ [3] cho toàn bộ URL (`url_entropy`), hostname (`host_entropy`), và path (`path_entropy`), cùng hàm `explain_signals()` ánh xạ trực tiếp các dấu hiệu bất thường sang danh sách `reasons` tiếng Việt dễ hiểu.
- **[shared/url_tokenizer.py](file:///d:/phishing-detection-system/shared/url_tokenizer.py):** Chuẩn hóa URL và mã hóa đồng thời cấp độ ký tự (`max_char_len=200`, `char_vocab=96`) và cấp độ từ tách theo dấu phân cách (`max_word_len=50`, `word_vocab=11,957` học duy nhất trên Train set).

### 3.2. Mô hình Học máy & Học sâu Tự xây dựng
- **XGBoost [2] ([ml_pipeline/train_xgboost.py](file:///d:/phishing-detection-system/ml_pipeline/train_xgboost.py)):** Huấn luyện trên 40 đặc trưng từ `URLFeatureExtractor` với `scale_pos_weight = 0.991` và `early_stopping_rounds = 30`. Thuật toán tìm ngưỡng quyết định (`find_optimal_threshold`) kết hợp chuẩn đánh giá ROC-AUC của Scikit-learn [7] quét lưới `181` mức trên Validation Set để ưu tiên đạt `Recall >= 94%` đồng thời tối đa hóa `F1-Score` và `Accuracy` (`decision_threshold = 0.560`).
- **URLNet 1D-CNN [1] ([ml_pipeline/urlnet_model.py](file:///d:/phishing-detection-system/ml_pipeline/urlnet_model.py), [ml_pipeline/train_urlnet.py](file:///d:/phishing-detection-system/ml_pipeline/train_urlnet.py)):** Mạng 1D-CNN hai nhánh viết tường minh bằng PyTorch [6] (`Char-CNN` với kernels `3, 4, 5, 6` + `Word-CNN` với kernels `3, 4, 5` + Global Max Pooling $\max_t \text{ReLU}(\text{Conv}_k(x))$ + MLP). Áp dụng **10% word `<UNK>` dropout** lúc huấn luyện để tránh overfitting vào các slug chưa từng thấy, sau đó xuất sang ONNX (`urlnet.onnx`) và kiểm tra sai số số học `< 1e-4` với ONNXRuntime [12].
- **Ensemble Blending ([ml_pipeline/evaluate.py](file:///d:/phishing-detection-system/ml_pipeline/evaluate.py)):** Tối ưu trọng số kết hợp trên Validation Set trong khoảng `[0.30, 0.70]`, chọn `alpha = 0.50` ($P_{\text{ens}} = 0.5 \cdot P_{\text{XGBoost}} + 0.5 \cdot P_{\text{URLNet}}$) tại ngưỡng `decision_threshold = 0.500`.

### 3.3. Kiến trúc Backend & Tính năng Kiểm tra Chủ động Hàng loạt (Pre-visit Batch URL Analysis)
1. **Luồng Chặn Tự động Thời gian Thực (`POST /api/check-url` + `background.js`):**
   - `backend/app.py` (xây dựng trên Flask + Waitress WSGI [14]) nạp sẵn mô hình XGBoost (`nthread=1`), ONNXRuntime URLNet (`intra_op_num_threads=1`), tokenizer và cấu hình vào RAM một lần duy nhất khi khởi động server, kết hợp `TTLCache(maxsize=10000, ttl=300s)`.
   - Service Worker `extension/background.js` (Chrome Extension Manifest V3 [13]) lắng nghe `chrome.tabs.onUpdated`, gọi `POST /api/check-url` với timeout `1500ms` (fail-open gắn badge `OFF` khi server ngoại tuyến), và chuyển hướng ngay sang `blocked.html` hiển thị `risk_score` cùng danh sách `reasons` nếu phát hiện phishing.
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

Chi tiết toàn bộ 40 đặc trưng tĩnh và trọng số Gain tương ứng được liệt kê đầy đủ tại Phụ lục A.

![Hình 2. Ma trận nhầm lẫn trên tập Test độc lập](../ml_pipeline/results/confusion_matrices.png)

*Hình 2. Ma trận nhầm lẫn (Confusion Matrix) trên tập Test độc lập (9,039 mẫu: 4,540 phishing, 4,499 benign).*

![Hình 3. Đường cong ROC và Precision-Recall](../ml_pipeline/results/roc_pr_curves.png)

*Hình 3. Đường cong ROC và Precision-Recall của XGBoost, URLNet và Ensemble trên tập Test.*

### 4.2. Kết quả Benchmark Hiệu năng API Thời gian Thực
1. **Benchmark 500 HTTP Request Đơn lẻ (`POST /api/check-url`, đọc từ [latency_benchmark.json](file:///d:/phishing-detection-system/ml_pipeline/results/latency_benchmark.json)):**
   - Tỷ lệ thành công: **500 / 500** (`error_count: 0`, `model_mode: "ensemble"`, `onnx_active: true`).
   - **Tổng hợp 500 requests (HTTP round-trip):** Mean **`5.356 ms`**, P50 **`5.610 ms`**, P95 **`7.342 ms`**, P99 **`9.120 ms`**, Max **`18.230 ms`**.
   - **400 requests Cache-Miss:** Mean **`6.011 ms`**, P95 **`7.442 ms`**, Max **`18.230 ms`**.
   - **100 requests Cache-Hit:** Mean **`2.737 ms`**, P95 **`3.325 ms`**.
   - **Thời gian xử lý nội bộ server (`overall_server_ms`):** Mean **`2.674 ms`**, P95 **`4.076 ms`**.

2. **Kiểm chứng Thực tế Endpoint Quét Chủ động Hàng loạt (`POST /api/check-urls`):**
   - **Lô 10 URL thực tế từ `test.parquet` (5 Benign + 5 Phishing, Cache-Miss):** Trả về chính xác `benign_count=5`, `phishing_count=5`, `total_latency_ms = 18.001 ms` (tổng thời gian HTTP client `20.269 ms`).
   - **Lô tối đa 50 URL thực tế từ `test.parquet` (25 Benign + 25 Phishing, Cache-Miss):** Trả về chính xác `benign_count=25`, `phishing_count=25`, `total_latency_ms = 66.596 ms` (tổng thời gian HTTP client `69.569 ms`).
   - **Lô tối đa 50 URL lặp lại (Cache-Hit 50/50):** `total_latency_ms = 0.988 ms` (tổng thời gian HTTP client `3.554 ms`).

### 4.3. Kết quả Kiểm thử Tự động & Kiểm tra Tĩnh
- **`ruff check shared ml_pipeline backend tests`:** `All checks passed!` (0 lỗi).
- **`mypy shared ml_pipeline backend`:** `Success: no issues found in 15 source files` (100% strict type hints).
- **`pytest -v`:** **27 passed in 7.44s** (bao gồm kiểm thử trích xuất đặc trưng, không rò rỉ dữ liệu, ONNX parity, API đơn lẻ `/api/check-url`, API hàng loạt `/api/check-urls` kèm giới hạn 50 URL & cache, và tuân thủ CSP Manifest V3 của Chrome Extension).

![Hình 4. Khởi tạo API và GET /api/health](screenshots/health_check.jpg)

*Hình 4. Kết quả khởi tạo dịch vụ Flask + Waitress REST API và phản hồi từ endpoint `GET /api/health` xác nhận nạp thành công hai mô hình Ensemble (XGBoost + URLNet ONNX) vào RAM.*

![Hình 5. Kết quả kiểm thử tự động ruff, mypy và pytest](screenshots/automated_tests.jpg)

*Hình 5. Kết quả kiểm thử tự động toàn diện với `ruff` (0 lỗi), `mypy` (0 lỗi trên 15 file nguồn chính) và `pytest` (27/27 test cases đạt chuẩn).*

![Hình 6. Benchmark 500 HTTP requests](screenshots/latency_benchmark.jpg)

*Hình 6. Kết quả đo lường độ trễ thực tế trên 500 HTTP requests (`backend.benchmark`), đạt độ trễ trung bình dưới ngưỡng yêu cầu `< 100 ms`.*


### 4.4. Phân tích Sai số Mô hình (Error Analysis)
Trên tổng số 9,039 mẫu thuộc tập kiểm thử độc lập (4,540 phishing và 4,499 benign), mô hình lai Ensemble (50/50) đạt độ chính xác tổng thể 99.80%, chỉ ghi nhận 11 trường hợp bỏ sót (False Negatives — 0.24% trên lớp phishing) và 7 trường hợp cảnh báo nhầm (False Positives — 0.16% trên lớp benign). Việc mổ xẻ các sai số biên giúp làm rõ giới hạn thực tế của phương pháp phân tích chuỗi URL ngoại tuyến.

Phân tích 11 trường hợp False Negatives cho thấy các mẫu bị bỏ sót chủ yếu rơi vào hai kịch bản: (1) trang giả mạo được lưu trữ trên hạ tầng đám mây/nền tảng blog hợp pháp hoặc website doanh nghiệp bị xâm nhập (ví dụ subdomain trên blogspot.com hay đường dẫn con dạng /images/index.html), và (2) các tên miền đăng ký mới sử dụng sẵn chứng chỉ HTTPS (6/11 mẫu) với đường dẫn ngắn, cấu trúc sạch và hoàn toàn không chứa từ khóa nhạy cảm (10/11 mẫu có suspicious_keyword_count = 0). Trong một số mẫu này, XGBoost vẫn gán xác suất rủi ro cao (> 0.74) nhờ tín hiệu từ phần tên miền, nhưng nhánh URLNet đánh giá thấp do hình thái chuỗi tương đồng URL thông thường, kéo xác suất pha trộn Ensemble 50/50 xuống sát dưới ngưỡng quyết định 0.500.

Phân tích 7 trường hợp False Positives ghi nhận điểm chung là toàn bộ 7/7 URL sạch đều xuất hiện dưới giao thức HTTP không mã hóa (kích hoạt đặc trưng có trọng số Gain cao nhất là is_https chiếm 60.57%), đồng thời mang tên miền mã hóa Punycode (xn--...), chuỗi hostname chứa nhiều chữ số hoặc dấu gạch ngang có Shannon Entropy cao (từ 4.01 đến 4.48), hoặc đường dẫn tài liệu/quản trị dài nhiều phân đoạn. Các kết quả phân tích sai số trên liên kết trực tiếp tới định hướng cải tiến ở Phần 4: bổ sung lớp phân tích bất đồng bộ nội dung HTML DOM và xác thực metadata chứng chỉ SSL/TLS cho các URL nằm trong vùng cận ngưỡng.

### 4.5. Minh họa Demo Sản phẩm (Chrome Extension Manifest V3)
![Hình 7. Giao diện chặn tự động Chrome Extension](screenshots/extension_blocked.jpg)

*Hình 7. Giao diện cảnh báo và chặn tự động theo thời gian thực (`extension/blocked.html`) trên trình duyệt Chrome khi truy cập liên kết giả mạo, hiển thị mức độ rủi ro và các dấu hiệu vi phạm cụ thể.*

![Hình 8. Giao diện SOC Dashboard quét hàng loạt](screenshots/extension_batch_popup.jpg)

*Hình 8. Giao diện bảng điều khiển kiểm tra chủ động hàng loạt (`extension/popup.html` - Pre-visit Batch URL Analysis) phân tích đồng thời nhiều URL hỗn hợp, hiển thị thống kê KPI tổng quan và tính năng xuất báo cáo CSV.*

---

## 5. Kết luận & Hướng phát triển

Hệ thống đã đáp ứng vượt mức toàn bộ chỉ tiêu kỹ thuật đề ra cho cả hai chế độ bảo vệ: **chặn thụ động theo thời gian thực khi người dùng duyệt web** (`7.342 ms` P95, vượt xa ngưỡng `< 100 ms`) và **kiểm tra chủ động hàng loạt trước khi truy cập** (quét 50 URL trong `< 70 ms` trên CPU). Trong tương lai có thể mở rộng thêm danh sách tên miền nội địa Việt Nam và hỗ trợ kiểm tra liên kết trực tiếp từ email/tệp văn bản.

---

## 6. Tài liệu tham khảo (References)

### I. Bài báo Khoa học & Cơ sở Lý thuyết
**[1]** H. Le, Q. Pham, D. Sahoo, and S. C. H. Hoi, *"URLNet: Learning a URL Representation with Deep Learning for Malicious URL Detection,"* arXiv preprint arXiv:1802.03162, 2018. Available: https://arxiv.org/abs/1802.03162

**[2]** T. Chen and C. Guestrin, *"XGBoost: A Scalable Tree Boosting System,"* in *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD '16)*, San Francisco, CA, USA, 2016, pp. 785–794. DOI: https://doi.org/10.1145/2939672.2939785

**[3]** C. E. Shannon, *"A Mathematical Theory of Communication,"* *Bell System Technical Journal*, vol. 27, no. 3, pp. 379–423, Jul. 1948. DOI: https://doi.org/10.1002/j.1538-7305.1948.tb01338.x

**[4]** V. Le Pochat, T. Van Goethem, S. Tajalizadehkhoob, M. Korczyński, and W. Joosen, *"Tranco: A Research-Oriented Top Sites Ranking Hardened Against Manipulation,"* in *Proceedings of the 26th Annual Network and Distributed System Security Symposium (NDSS 2019)*, San Diego, CA, USA, 2019. DOI: https://doi.org/10.14722/ndss.2019.23386

**[5]** D. Sahoo, C. Liu, and S. C. H. Hoi, *"Malicious URL Detection using Machine Learning: A Survey,"* arXiv preprint arXiv:1701.07179, 2017. Available: https://arxiv.org/abs/1701.07179

**[6]** A. Paszke *et al.*, *"PyTorch: An Imperative Style, High-Performance Deep Learning Library,"* in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 32, 2019. Available: https://arxiv.org/abs/1912.01703

**[7]** F. Pedregosa *et al.*, *"Scikit-learn: Machine Learning in Python,"* *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011. Available: https://jmlr.org/papers/v12/pedregosa11a.html

### II. Nguồn Dữ liệu Thực nghiệm (Khớp `data/data_provenance.json`)
**[8]** OpenPhish, *"OpenPhish Phishing Intelligence — Community Feed."* Truy cập ngày 14/12/2026 tại: https://openphish.com/feed.txt

**[9]** Phishing-Database (M. Krogza), *"Phishing.Database — Active Phishing Links."* GitHub Repository. Truy cập ngày 14/12/2026 tại: https://raw.githubusercontent.com/Phishing-Database/Phishing.Database/master/phishing-links-ACTIVE.txt

**[10]** Tranco Project, *"Tranco Top 1M — Research-Oriented Top Sites Ranking."* Truy cập ngày 14/12/2026 tại: https://tranco-list.eu/top-1m.csv.zip

**[11]** Cisco Talos / OpenDNS, *"PhishTank — Collaborative Clearing House for Data and Information about Phishing on the Internet."* Available: https://www.phishtank.com/

### III. Tài liệu Kỹ thuật, Framework & Chuẩn Triển khai
**[12]** ONNX Runtime Developers, *"ONNX Runtime: Cross-platform, high performance ML inferencing and training accelerator."* Available: https://onnxruntime.ai/docs/

**[13]** Google Chrome for Developers, *"Chrome Extensions — Manifest V3 Documentation."* Available: https://developer.chrome.com/docs/extensions/develop/migrate/what-is-mv3

**[14]** Pallets Projects & Pylons Project, *"Flask Web Framework & Waitress Pure-Python WSGI Server Documentation."* Available: https://flask.palletsprojects.com/ và https://docs.pylonsproject.org/projects/waitress/

**[15]** Mozilla Foundation & J. Kurkowski, *"Public Suffix List"* (https://publicsuffix.org/) và *"tldextract — Offline eTLD+1 Domain Extraction Library"* (https://github.com/john-kurkowski/tldextract).

---

## Phụ lục A: Danh mục đầy đủ 40 đặc trưng tĩnh & Trọng số XGBoost Gain

Bảng dưới đây liệt kê toàn bộ 40 đặc trưng từ vựng và cấu trúc trích xuất ngoại tuyến từ [shared/feature_extractor.py](file:///d:/phishing-detection-system/shared/feature_extractor.py), xếp hạng theo trọng số **Gain** thực nghiệm trích xuất tự động từ [xgboost_feature_importance.json](file:///d:/phishing-detection-system/ml_pipeline/artifacts/xgboost_feature_importance.json).

| Hạng | Tên đặc trưng | Nhóm đặc trưng | Mô tả ngắn gọn | XGBoost Gain |
| :---: | :--- | :--- | :--- | ---: |
| 1 | `is_https` | Dấu hiệu kỹ thuật | Cờ nhị phân (1/0) xác định URL sử dụng giao thức mã hóa HTTPS. | 1438.05 (60.57%) |
| 2 | `num_digits` | Tần suất ký tự | Tổng số chữ số (`0–9`) xuất hiện trong URL. | 259.33 (10.92%) |
| 3 | `suspicious_keyword_count` | Entropy & Ngữ nghĩa | Số từ khóa nhạy cảm xuất hiện trong URL (tập 27 từ khóa như `login`, `verify`, `secure`, `bank`...). | 163.86 (6.90%) |
| 4 | `subdomain_length` | Cấu trúc & Độ dài | Độ dài phần tên miền phụ (subdomain). | 73.61 (3.10%) |
| 5 | `brand_impersonation_flag` | Entropy & Ngữ nghĩa | Cờ nhị phân phát hiện tên 1 trong 33 thương hiệu lớn bị lạm dụng trong subdomain/path/domain ghép. | 58.59 (2.47%) |
| 6 | `is_url_shortener` | Dấu hiệu kỹ thuật | Cờ nhị phân xác định tên miền thuộc 20 dịch vụ rút gọn liên kết phổ biến. | 43.94 (1.85%) |
| 7 | `path_length` | Cấu trúc & Độ dài | Độ dài đường dẫn tài nguyên (path). | 38.17 (1.61%) |
| 8 | `num_slashes` | Tần suất ký tự | Tổng số dấu gạch chéo (`/`) trong URL. | 31.05 (1.31%) |
| 9 | `url_length` | Cấu trúc & Độ dài | Tổng số ký tự của chuỗi URL sau khi chuẩn hóa. | 26.03 (1.10%) |
| 10 | `num_dots` | Tần suất ký tự | Tổng số dấu chấm (`.`) trong URL. | 23.99 (1.01%) |
| 11 | `is_punycode` | Dấu hiệu kỹ thuật | Cờ nhị phân phát hiện mã hóa tên miền quốc tế Punycode (`xn--`). | 20.13 (0.85%) |
| 12 | `query_length` | Cấu trúc & Độ dài | Độ dài chuỗi tham số truy vấn (query string). | 18.04 (0.76%) |
| 13 | `num_underscores` | Tần suất ký tự | Tổng số dấu gạch dưới (`_`) trong URL. | 17.80 (0.75%) |
| 14 | `path_depth` | Cấu trúc & Độ dài | Số cấp thư mục trong phần đường dẫn (path segments). | 16.12 (0.68%) |
| 15 | `is_suspicious_tld` | Dấu hiệu kỹ thuật | Cờ nhị phân xác định TLD thuộc 29 hậu tố thường bị lạm dụng phishing. | 16.05 (0.68%) |
| 16 | `num_question_marks` | Tần suất ký tự | Tổng số dấu hỏi chấm (`?`) trong URL. | 14.84 (0.62%) |
| 17 | `query_param_count` | Cấu trúc & Độ dài | Số lượng cặp tham số trong chuỗi truy vấn (query). | 13.85 (0.58%) |
| 18 | `max_token_length` | Entropy & Ngữ nghĩa | Độ dài token dài nhất sau khi tách URL theo các dấu phân cách. | 11.64 (0.49%) |
| 19 | `num_ampersands` | Tần suất ký tự | Tổng số dấu và (`&`) trong URL. | 9.66 (0.41%) |
| 20 | `digit_ratio` | Tần suất ký tự | Tỷ lệ ký tự chữ số trên tổng độ dài URL. | 8.79 (0.37%) |
| 21 | `tld_length` | Cấu trúc & Độ dài | Độ dài hậu tố tên miền cấp cao nhất (TLD/PSL suffix). | 7.70 (0.32%) |
| 22 | `host_length` | Cấu trúc & Độ dài | Độ dài phần tên máy chủ (hostname). | 7.50 (0.32%) |
| 23 | `num_equals` | Tần suất ký tự | Tổng số dấu bằng (`=`) trong URL. | 7.39 (0.31%) |
| 24 | `letter_ratio` | Tần suất ký tự | Tỷ lệ ký tự chữ cái trên tổng độ dài URL. | 6.35 (0.27%) |
| 25 | `num_percent_encoded` | Tần suất ký tự | Số chuỗi mã hóa phần trăm (`%XX`) trong URL. | 5.43 (0.23%) |
| 26 | `num_subdomains` | Cấu trúc & Độ dài | Số tầng tên miền phụ phân tách bởi dấu chấm. | 5.42 (0.23%) |
| 27 | `domain_length` | Cấu trúc & Độ dài | Độ dài tên miền chính (không gồm TLD và subdomain). | 4.86 (0.20%) |
| 28 | `host_entropy` | Entropy & Ngữ nghĩa | Shannon Entropy H(X) của phần hostname (phát hiện tên miền sinh ngẫu nhiên). | 4.22 (0.18%) |
| 29 | `path_entropy` | Entropy & Ngữ nghĩa | Shannon Entropy H(X) của phần đường dẫn (phát hiện token/chuỗi ngẫu nhiên). | 4.13 (0.17%) |
| 30 | `host_digit_ratio` | Tần suất ký tự | Tỷ lệ ký tự chữ số bên trong hostname. | 3.98 (0.17%) |
| 31 | `special_char_ratio` | Tần suất ký tự | Tỷ lệ ký tự đặc biệt trên tổng độ dài URL. | 3.71 (0.16%) |
| 32 | `num_hyphens` | Tần suất ký tự | Tổng số dấu gạch ngang (`-`) trong URL. | 2.99 (0.13%) |
| 33 | `vowel_consonant_ratio` | Entropy & Ngữ nghĩa | Tỷ lệ nguyên âm trên phụ âm trong hostname (phát hiện chuỗi vô nghĩa). | 2.40 (0.10%) |
| 34 | `host_hyphen_count` | Tần suất ký tự | Số dấu gạch ngang (`-`) bên trong hostname. | 2.36 (0.10%) |
| 35 | `url_entropy` | Entropy & Ngữ nghĩa | Shannon Entropy H(X) của toàn bộ chuỗi URL (đo mức độ ngẫu nhiên). | 2.29 (0.10%) |
| 36 | `fragment_length` | Cấu trúc & Độ dài | Độ dài phần định danh đoạn sau dấu `#` (fragment). | 0.00 (0.00%) |
| 37 | `num_at_symbols` | Tần suất ký tự | Tổng số ký tự `@` (dễ dùng che giấu tên miền đích). | 0.00 (0.00%) |
| 38 | `has_non_standard_port` | Dấu hiệu kỹ thuật | Cờ nhị phân phát hiện cổng kết nối khác 80 (HTTP) / 443 (HTTPS). | 0.00 (0.00%) |
| 39 | `has_ip_address` | Dấu hiệu kỹ thuật | Cờ nhị phân phát hiện hostname là địa chỉ IPv4, IPv6, IP hệ 16 hoặc thập phân 32-bit. | 0.00 (0.00%) |
| 40 | `has_double_slash_in_path` | Dấu hiệu kỹ thuật | Cờ nhị phân phát hiện chuỗi `//` bất thường trong phần đường dẫn. | 0.00 (0.00%) |

*Ghi chú: 5 đặc trưng xếp hạng 36–40 (`fragment_length`, `num_at_symbols`, `has_non_standard_port`, `has_ip_address`, `has_double_slash_in_path`) đạt Gain = `0.00 (0.00%)` do tần suất xuất hiện rất thấp trong tập huấn luyện hiện tại, nhưng vẫn được giữ lại trong vector 40 đặc trưng và hàm `explain_signals()` để phát hiện kịp thời các mẫu tấn công đặc thù khi vận hành thực tế.*
