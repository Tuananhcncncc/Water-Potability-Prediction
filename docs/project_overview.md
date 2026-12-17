# Tổng quan dự án & Kiến trúc hệ thống (Project Overview)

## 1. Mục tiêu dự án

**Water Potability Prediction** là đồ án học thuật thuộc môn học **Kho dữ liệu và Khai phá dữ liệu**, nhằm thực hiện trọn vẹn một quy trình Khai phá dữ liệu (Data Mining / KDD) bằng Python:

1. Tiếp nhận và kiểm tra chất lượng bộ dữ liệu chất lượng nước gồm **3.276 mẫu** và **9 thuộc tính hóa-lý**.
2. Phân tích khám phá dữ liệu (EDA) để hiểu phân bố, độ mất cân bằng lớp, dữ liệu thiếu và mức độ tương quan giữa các chỉ số với nhãn `Potability`.
3. Tiền xử lý đúng chuẩn học máy, đảm bảo **không xảy ra rò rỉ dữ liệu (Data Leakage)** giữa tập huấn luyện và tập kiểm thử.
4. Huấn luyện và tối ưu mô hình phân lớp duy nhất là **`DecisionTreeClassifier`** thông qua **`GridSearchCV`** với kiểm định chéo phân tầng (`StratifiedKFold`).
5. Đánh giá khách quan trên tập kiểm thử độc lập bằng đầy đủ các chỉ số (`Accuracy`, `Precision`, `Recall`, `F1-score`, `Confusion Matrix`, `ROC Curve`, `AUC`).
6. Xây dựng ứng dụng web **Streamlit 6 trang báo cáo thực nghiệm** trực quan để phục vụ báo cáo, dự đoán mẫu mới và xuất dữ liệu CSV chuẩn UTF-8.

---

## 2. Nguồn dữ liệu và Thuộc tính

- **Nguồn:** Kaggle — *Water Potability* (`adityakadiwal/water-potability`).
- **Quy mô:** 3.276 dòng × 10 cột (`9` thuộc tính đầu vào + `1` biến mục tiêu).

| STT | Tên thuộc tính | Ý nghĩa | Đơn vị | Số giá trị thiếu |
|---|---|---|---|---|
| 1 | `ph` | Độ axit / kiềm của nước (0–14) | pH | 491 (14.99%) |
| 2 | `Hardness` | Độ cứng (hàm lượng Ca, Mg hòa tan) | mg/L | 0 (0.00%) |
| 3 | `Solids` | Tổng chất rắn hòa tan (TDS) | ppm (mg/L) | 0 (0.00%) |
| 4 | `Chloramines` | Hàm lượng chất khử trùng Chloramines | ppm (mg/L) | 0 (0.00%) |
| 5 | `Sulfate` | Hàm lượng ion Sunfat hòa tan | mg/L | 781 (23.84%) |
| 6 | `Conductivity` | Độ dẫn điện của nước | μS/cm | 0 (0.00%) |
| 7 | `Organic_carbon` | Tổng cacbon hữu cơ (TOC) | ppm (mg/L) | 0 (0.00%) |
| 8 | `Trihalomethanes` | Sản phẩm phụ khử trùng THMs | μg/L | 162 (4.95%) |
| 9 | `Turbidity` | Độ đục của nước | NTU | 0 (0.00%) |
| 10 | `Potability` | Biến mục tiêu (`0`: Không uống được, `1`: Uống được) | 0 / 1 | 0 (0.00%) |

---

## 3. Kiến trúc phần mềm theo module

Dự án tách biệt rõ ràng giữa **tầng dữ liệu/nghiệp vụ (`src/`)**, **tầng điều phối CLI (`scripts/`)**, **tầng giao diện (`app.py`, `pages/`)** và **tầng kiểm thử (`tests/`)**:

```text
data/raw & data/processed
        │
        ▼
src/data_loader.py ──► src/data_analysis.py (EDA & Biểu đồ)
        │
        ▼
src/preprocessing.py (Split 80/20 stratify=y + ColumnTransformer/SimpleImputer)
        │
        ▼
src/model_training.py (Scaling Experiment + GridSearchCV DecisionTreeClassifier)
        │
        ├──► models/*.joblib (Lưu Pipeline + Kết quả huấn luyện)
        │
        ▼
src/model_evaluation.py (Test Set: Accuracy, Precision, Recall, F1, CM, ROC-AUC)
        │
        ▼
src/prediction.py (Kiểm tra đầu vào + Dự đoán + Decision Path + Disclaimer)
        │
        ▼
app.py + pages/1..6_*.py (Streamlit Dashboard 6 trang + Xuất CSV UTF-8)
```

### Vai trò từng module trong `src/`

- [`src/config.py`](../src/config.py): Khai báo tập trung đường dẫn dữ liệu/mô hình/đầu ra, danh sách 9 thuộc tính, metadata mô tả từng chỉ số và hằng số `RANDOM_STATE = 42`, `TEST_SIZE = 0.2`, `CV_FOLDS = 5`.
- [`src/data_loader.py`](../src/data_loader.py): Đọc dữ liệu gốc (`raw`) và đã làm sạch (`cleaned`), kiểm tra schema, thống kê tổng quan và hỗ trợ xuất `CSV` chuẩn `utf-8-sig` (hỗ trợ tiếng Việt khi mở bằng Excel).
- [`src/data_analysis.py`](../src/data_analysis.py): Tính thống kê mô tả, so sánh theo lớp `Potability`, rút trích nhận xét định lượng và vẽ các biểu đồ Histogram, Boxplot, Heatmap tương quan.
- [`src/preprocessing.py`](../src/preprocessing.py): Kiểm tra missing values, duplicates, kiểm tra miền giá trị, phát hiện ngoại lệ IQR, chia Train/Test 80/20 và xây dựng `ColumnTransformer` + `Pipeline`.
- [`src/model_training.py`](../src/model_training.py): Chạy thực nghiệm so sánh có/không chuẩn hóa, tối ưu `DecisionTreeClassifier` bằng `GridSearchCV`, vẽ cấu trúc cây và Feature Importance, lưu/tải bằng `joblib`.
- [`src/model_evaluation.py`](../src/model_evaluation.py): Đánh giá trên tập Test độc lập, vẽ Confusion Matrix và đường cong ROC, tạo bảng đối chiếu CV vs Test.
- [`src/prediction.py`](../src/prediction.py): Xác thực 9 đầu vào từ người dùng, chạy suy luận từ Pipeline đã huấn luyện, trích xuất đường đi quyết định trên cây (`decision_path`) và gắn cảnh báo học thuật.
- [`src/ui_utils.py`](../src/ui_utils.py): Cache dữ liệu/mô hình cho Streamlit và đồng bộ CSS giao diện.
