# Báo cáo kiểm tra & Tiền xử lý dữ liệu (Preprocessing Report)

## 1. Đối chiếu dữ liệu gốc và dữ liệu làm sạch ban đầu

Dự án giữ nguyên dữ liệu gốc tại `data/raw/water_potability.csv` và sử dụng kết quả kiểm tra ban đầu từ `scripts/clean_water_data.py` tại `data/processed/water_potability_cleaned.csv`.

| Chỉ tiêu | Dữ liệu gốc (Raw) | Sau làm sạch ban đầu (Cleaned) | Thay đổi |
|---|---:|---:|---:|
| Số dòng | 3,276 | 3,276 | 0 |
| Số cột | 10 | 10 | 0 |
| Tổng ô thiếu (Missing Values) | 1,434 | 1,434 | 0 |
| Số dòng trùng lặp hoàn toàn | 0 | 0 | 0 |
| Số mẫu nhãn `0` (Không uống được) | 1,998 (60.99%) | 1,998 (60.99%) | 0 |
| Số mẫu nhãn `1` (Uống được) | 1,278 (39.01%) | 1,278 (39.01%) | 0 |

**Nhận xét:** Không có dòng trùng lặp hoàn toàn, tất cả 9 thuộc tính đầu vào đều ở kiểu `float64` và biến mục tiêu `Potability` ở kiểu `int64` (chỉ nhận giá trị `0` hoặc `1`). Không có giá trị âm hay `ph` nằm ngoài thang `[0, 14]`.

---

## 2. Thống kê dữ liệu thiếu (Missing Values)

Chỉ có 3 trên 9 thuộc tính bị thiếu dữ liệu (tổng `1,434` ô / `32,760` ô = `4.38%`):

| Thuộc tính | Số lượng thiếu | Tỷ lệ thiếu (%) | Số giá trị hợp lệ |
|---|---:|---:|---:|
| `Sulfate` | 781 | 23.84% | 2,495 |
| `ph` | 491 | 14.99% | 2,785 |
| `Trihalomethanes` | 162 | 4.95% | 3,114 |
| 6 thuộc tính còn lại & `Potability` | 0 | 0.00% | 3,276 |

**Vì sao không xóa các dòng bị thiếu?**
Nếu dùng `dropna()` xóa hết các dòng có ít nhất 1 ô thiếu, dữ liệu sẽ mất hơn 1.200 mẫu (~38% kích thước tập dữ liệu), làm giảm mạnh thông tin huấn luyện. Thay vào đó, dự án sử dụng **`SimpleImputer`** bên trong Scikit-learn `Pipeline`.

---

## 3. Phân tích giá trị ngoại lệ (Outliers - IQR)

| Thuộc tính | Q1 | Q3 | IQR | Ngưỡng dưới | Ngưỡng trên | Số ngoại lệ | Tỷ lệ (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ph` | 6.093 | 8.062 | 1.969 | 3.140 | 11.016 | 46 | 1.65% |
| `Hardness` | 176.851 | 216.667 | 39.817 | 117.125 | 276.393 | 83 | 2.53% |
| `Solids` | 15,666.690 | 27,332.762 | 11,666.072 | -1,832.417 | 44,831.870 | 47 | 1.43% |
| `Chloramines` | 6.127 | 8.115 | 1.987 | 3.146 | 11.096 | 61 | 1.86% |
| `Sulfate` | 307.699 | 359.950 | 52.251 | 229.323 | 438.326 | 41 | 1.64% |
| `Conductivity` | 365.734 | 481.792 | 116.058 | 191.648 | 655.879 | 11 | 0.34% |
| `Organic_carbon` | 12.066 | 16.558 | 4.492 | 5.328 | 23.295 | 25 | 0.76% |
| `Trihalomethanes` | 55.845 | 77.337 | 21.493 | 23.605 | 109.577 | 33 | 1.06% |
| `Turbidity` | 3.440 | 4.500 | 1.061 | 1.849 | 6.091 | 19 | 0.58% |

**Quyết định không xóa ngoại lệ máy móc:**
1. Toàn bộ giá trị đều nằm trong miền vật lý hợp lệ (không âm, `pH` trong `[0, 14]`); chúng phản ánh độ biến thiên tự nhiên của mẫu nước thực tế (nước cứng, độ mặn/chất rắn hòa tan cao, v.v.).
2. `DecisionTreeClassifier` chia nhánh theo thứ tự ngưỡng cắt nên ít nhạy cảm với độ lớn tuyệt đối của ngoại lệ.

---

## 4. Chiến lược chống Data Leakage & Imputation

- **Bước 1 — Chia tách trước tiền xử lý:**
  Sử dụng `train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)`:
  - Tập Training: **2.620 mẫu (80%)**
  - Tập Testing: **656 mẫu (20%)**
- **Bước 2 — Đóng gói `ColumnTransformer` + `SimpleImputer(strategy="median")` vào `Pipeline`:**
  - Chọn **Median (trung vị)** thay vì **Mean (trung bình)** vì trung vị bền vững hơn trước các giá trị ngoại lệ (như `Solids`, `Sulfate`).
  - Các giá trị trung vị học được **chỉ từ tập Training**:
    - `ph` (387 mẫu thiếu trong Train): `7.0350`
    - `Sulfate` (625 mẫu thiếu trong Train): `333.0735`
    - `Trihalomethanes` (134 mẫu thiếu trong Train): `66.5657`

---

## 5. Thực nghiệm so sánh có và không chuẩn hóa (Normalization)

Để phục vụ phân tích học thuật, dự án thực nghiệm `DecisionTreeClassifier(max_depth=7, min_samples_leaf=5, random_state=42)` với 5-Fold Stratified CV trên tập Training:

| Phương pháp tiền xử lý | CV Accuracy | CV Precision | CV Recall | CV F1-score | CV ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Không chuẩn hóa (Raw + SimpleImputer) | 0.6248 | 0.5558 | 0.2447 | 0.3308 | 0.5860 |
| `StandardScaler` (Z-score) | 0.6248 | 0.5558 | 0.2447 | 0.3308 | 0.5860 |
| `MinMaxScaler` (`[0, 1]`) | 0.6248 | 0.5558 | 0.2447 | 0.3308 | 0.5860 |

**Kết luận:** Chuẩn hóa dữ liệu không làm thay đổi hiệu năng của Decision Tree. Vì vậy, mô hình chính **không dùng Scaler** để giữ nguyên đơn vị đo thực tế (pH, mg/L, NTU...) trên các nút phân chia của cây, giúp kết quả dễ diễn giải trực tiếp.
