# Báo cáo Đánh giá Mô hình Phát hiện Phishing (Test Set)

- **Thời gian đánh giá (UTC):** `2026-12-14T14:42:48.096018+00:00`
- **Số mẫu Validation:** `9,079` | **Số mẫu Test độc lập:** `9,039`
- **Ensemble Weight:** `alpha=0.50` (`0.50 * XGBoost + 0.50 * URLNet`)

## 1. Bảng Chỉ số Đánh giá trên Tập Test (5 Chỉ số Bắt buộc + KPI Gate)

| Mô hình | Threshold | Accuracy | Precision | Recall | F1-Score | ROC-AUC | KPI Gate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| XGBoost | 0.560 | 98.96% | 99.47% | 98.46% | 98.96% | 0.9996 | **PASS** |
| URLNet (1D-CNN) | 0.580 | 99.59% | 99.76% | 99.43% | 99.59% | 0.9995 | **PASS** |
| Ensemble | 0.500 | 99.80% | 99.85% | 99.76% | 99.80% | 0.9999 | **PASS** |

## 2. Confusion Matrix trên Tập Test

| Mô hình | TP | FP | TN | FN |
| :--- | ---: | ---: | ---: | ---: |
| XGBoost | 4,470 | 24 | 4,475 | 70 |
| URLNet | 4,514 | 11 | 4,488 | 26 |
| Ensemble | 4,529 | 7 | 4,492 | 11 |

## 3. Độ trễ Suy luận Đơn lẻ trên CPU (200 URL Test thực tế)

| Thành phần | Mean (ms) | P50 (ms) | P95 (ms) | Max (ms) | < 200ms |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `xgboost` | 11.07 | 11.26 | 14.05 | 15.92 | **PASS** |
| `urlnet_pytorch` | 100.52 | 98.45 | 119.49 | 135.84 | **PASS** |
| `ensemble` | 15.48 | 15.44 | 19.81 | 23.93 | **PASS** |
| `urlnet_onnx` | 4.51 | 4.85 | 7.65 | 12.05 | **PASS** |

## 4. Top 10 Đặc trưng Quan trọng Nhất (XGBoost Gain)

| Hạng | Đặc trưng | Gain | Tỷ trọng chuẩn hóa |
| :---: | :--- | ---: | ---: |
| 1 | `is_https` | 1438.05 | 60.57% |
| 2 | `num_digits` | 259.33 | 10.92% |
| 3 | `suspicious_keyword_count` | 163.86 | 6.90% |
| 4 | `subdomain_length` | 73.61 | 3.10% |
| 5 | `brand_impersonation_flag` | 58.59 | 2.47% |
| 6 | `is_url_shortener` | 43.94 | 1.85% |
| 7 | `path_length` | 38.17 | 1.61% |
| 8 | `num_slashes` | 31.05 | 1.31% |
| 9 | `url_length` | 26.03 | 1.10% |
| 10 | `num_dots` | 23.99 | 1.01% |
