# Water Potability Prediction

Dự án học thuật cuối môn **Kho dữ liệu và Khai phá dữ liệu**: phân tích dữ liệu chất lượng nước và xây dựng mô hình dự đoán khả năng nước uống được (`Potability`) bằng thuật toán **Decision Tree Classification (`DecisionTreeClassifier`)**, tối ưu với `GridSearchCV` và trình bày trên **Streamlit Dashboard gồm 6 trang báo cáo thực nghiệm**.

> **Lưu ý học thuật:** Kết quả dự đoán của mô hình chỉ phục vụ mục đích nghiên cứu, học tập trên bộ dữ liệu Kaggle Water Potability; **không phải** là chứng nhận nước đạt chuẩn an toàn để uống trong thực tế.

---

## 1. Cấu trúc thư mục dự án

```text
Water-Potability-Prediction/
├── app.py                              # Điểm khởi chạy Streamlit (điều hướng 6 trang)
├── requirements.txt                    # Thư viện Python cần thiết
├── README.md                           # Tài liệu hướng dẫn chính
├── .gitignore
├── .streamlit/
│   └── config.toml                     # Cấu hình theme xanh dương - trắng cho Streamlit
├── .vscode/
│   └── launch.json                     # Cấu hình chạy/debug trực tiếp trên VS Code
├── data/
│   ├── raw/
│   │   └── water_potability.csv        # Dữ liệu gốc (3.276 mẫu, giữ nguyên để đối chiếu)
│   └── processed/
│       └── water_potability_cleaned.csv # Dữ liệu đã kiểm tra và làm sạch ban đầu
├── scripts/
│   ├── clean_water_data.py             # Chương trình làm sạch ban đầu
│   └── train_pipeline.py               # Script huấn luyện, tối ưu, đánh giá & xuất kết quả
├── src/
│   ├── __init__.py
│   ├── config.py                       # Cấu hình đường dẫn, thuộc tính và tham số
│   ├── data_loader.py                  # Đọc CSV, thống kê tổng quan, xuất CSV UTF-8
│   ├── data_analysis.py                # Phân tích EDA & vẽ biểu đồ Matplotlib/Seaborn
│   ├── preprocessing.py                # Chia Train/Test 80/20, IQR, ColumnTransformer, minh họa Model-ready
│   ├── model_training.py               # So sánh chuẩn hóa, GridSearchCV, trực quan cây, Joblib
│   ├── model_evaluation.py             # Đánh giá tập Test: Accuracy, Precision, Recall, F1, CM, ROC-AUC
│   ├── prediction.py                   # Kiểm tra đầu vào, dự đoán & giải thích đường đi cây
│   └── ui_utils.py                     # Theme xanh dương-trắng, cache, định dạng bảng & phân trang
├── pages/
│   ├── 1_Tong_Quan.py                  # Trang 1: Tổng quan dự án
│   ├── 2_Du_Lieu_Va_Tien_Xu_Ly.py      # Trang 2: Dữ liệu và tiền xử lý (Raw -> Cleaned -> Pipeline & Split)
│   ├── 3_Thuc_Nghiem_1_Imputation.py   # Trang 3: Thực nghiệm 1 – So sánh Mean vs Median Imputation
│   ├── 4_Thuc_Nghiem_2_GridSearchCV.py # Trang 4: Thực nghiệm 2 – Huấn luyện & tối ưu Decision Tree
│   ├── 5_Thuc_Nghiem_3_Danh_Gia.py     # Trang 5: Thực nghiệm 3 – Đánh giá mô hình trên tập Test
│   └── 6_Du_Doan_Va_Ket_Luan.py        # Trang 6: Dự đoán chất lượng nước & Kết luận
├── models/
│   ├── decision_tree_pipeline.joblib   # Pipeline tiền xử lý + mô hình đã huấn luyện
│   ├── training_results.joblib         # Lưu kết quả GridSearchCV & đánh giá thực tế
│   └── imputation_comparison.joblib    # Kết quả Thực nghiệm 1 (Mean vs Median Imputation)
├── outputs/
│   ├── charts/                         # Biểu đồ xuất dạng PNG (sinh bởi train_pipeline.py)
│   └── exports/                        # Bảng kết quả xuất dạng CSV UTF-8 (sinh bởi train_pipeline.py)
├── tests/
│   └── test_pipeline.py                # Kiểm thử tự động (14 test cases bằng pytest)
└── docs/
    ├── project_overview.md             # Mục tiêu & kiến trúc hệ thống
    ├── algorithm_explanation.md        # Giải thích Decision Tree, GridSearchCV & vấn đáp
    ├── preprocessing_report.md         # Báo cáo làm sạch, tiền xử lý & chống Data Leakage
    └── demo_guide.md                   # Hướng dẫn trình diễn trực tiếp trên VS Code
```

---

## 2. Cấu trúc 6 trang trên giao diện Streamlit

1. **Trang 1 — Tổng quan (`1_Tong_Quan.py`):** Mục tiêu dự án, bài toán phân loại nhị phân, dataset Kaggle (`3,276` mẫu, `9` thuộc tính, tỷ lệ Potable `39.01%` / Not Potable `60.99%`), thuật toán Decision Tree và quy trình 6 bước.
2. **Trang 2 — Dữ liệu và tiền xử lý (`2_Du_Lieu_Va_Tien_Xu_Ly.py`):**
   - **A. Khám phá dữ liệu ban đầu:** Kích thước, bảng xem trước dữ liệu gốc, kiểu dữ liệu, giá trị thiếu, trùng lặp (`0`) và phân bố nhãn.
   - **B. Quá trình tiền xử lý:** Chi tiết 3 cột thiếu (`Sulfate`, `ph`, `Trihalomethanes`), lý do chọn `SimpleImputer(strategy="median")` và xác nhận giữ nguyên `3,276` dòng (không xóa dòng thiếu).
   - **C. So sánh trước và sau tiền xử lý:** Đối chiếu `1,434 → 0` ô thiếu bằng `.transform()` từ Pipeline tập Train (không ghi đè file CSV).
   - **D. Chia tập dữ liệu:** `80:20` (`2,620` Train / `656` Test, `stratify=y, random_state=42`), kèm expander kiểm chứng IQR và thực nghiệm Scaler (`Không chuẩn hóa` vs `StandardScaler` vs `MinMaxScaler`).
3. **Trang 3 — Thực nghiệm 1: Xử lý giá trị thiếu (`3_Thuc_Nghiem_1_Imputation.py`):** So sánh `Mean Imputation` và `Median Imputation` trong Pipeline với cùng `DecisionTreeClassifier(random_state=42)` bằng 5-Fold Stratified CV trên tập Train (`Accuracy`, `Precision`, `Recall`, `F1-score`).
4. **Trang 4 — Thực nghiệm 2: Decision Tree & GridSearchCV (`4_Thuc_Nghiem_2_GridSearchCV.py`):** Không gian tìm kiếm (`384` tổ hợp × `5` folds, `refit='f1'`), tham số tối ưu, điểm CV tốt nhất, Top 5 cấu hình và expander công thức Gini/Entropy.
5. **Trang 5 — Thực nghiệm 3: Đánh giá mô hình (`5_Thuc_Nghiem_3_Danh_Gia.py`):** Đánh giá trên `656` mẫu Test độc lập (`Accuracy`, `Precision`, `Recall`, `F1-score`, `ROC-AUC`), Confusion Matrix, biểu đồ cột chỉ số, kết quả chi tiết hai lớp `0` và `1`, Feature Importance và nhận xét ngắn.
6. **Trang 6 — Dự đoán chất lượng nước & Kết luận (`6_Du_Doan_Va_Ket_Luan.py`):** Form nhập 9 chỉ số, điền nhanh mẫu tham chiếu, dự đoán & xác suất từ Pipeline đã huấn luyện, đường đi cây, cảnh báo học thuật, xuất CSV lịch sử dự đoán và kết luận tổng hợp.

---

## 3. Yêu cầu môi trường & Cài đặt

- **Python:** 3.10+ (đã kiểm thử trên Python 3.13.7)
- **IDE:** VS Code (hoặc terminal PowerShell)
- **Môi trường ảo:** `.venv`

### Các bước cài đặt từ đầu

1. Mở thư mục `Water-Potability-Prediction` bằng **VS Code**.
2. Mở Terminal (`Ctrl + ~`) và tạo môi trường ảo `.venv` (nếu chưa có):

```powershell
python -m venv .venv
```

3. Kích hoạt môi trường ảo (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

4.  Cài đặt các thư viện từ `requirements.txt`:

```powershell
pip install -r requirements.txt
```

---

## 4. Hướng dẫn chạy dự án

### Bước 1: Huấn luyện và đánh giá mô hình (tạo file `.joblib`, biểu đồ & CSV)

```powershell
python -m scripts.train_pipeline
```

### Bước 2: Chạy kiểm thử tự động

```powershell
pytest -v
```

### Bước 3: Khởi chạy giao diện Streamlit Dashboard

```powershell
streamlit run app.py
```

Sau khi chạy, mở trình duyệt tại địa chỉ `http://localhost:8501`.

> Ngoài ra, có thể nhấn `F5` trong VS Code (sử dụng cấu hình trong `.vscode/launch.json`) để chạy trực tiếp **Run Streamlit Dashboard (app.py)**.

---

## 5. Tóm tắt kết quả thực nghiệm (dữ liệu thật)

- **Tập dữ liệu:** 3.276 mẫu, 9 thuộc tính đầu vào, 1 biến mục tiêu (`Potability`: 60,99% nhãn `0`; 39,01% nhãn `1`). Tổng cộng có 1.434 ô dữ liệu thiếu (`ph`: 491, `Sulfate`: 781, `Trihalomethanes`: 162) và 0 dòng trùng lặp.
- **Chia dữ liệu:** 80% Training (2.620 mẫu) / 20% Testing (656 mẫu), phân tầng `stratify=y`, `random_state=42`.
- **Tiền xử lý & Thực nghiệm 1 (Imputation):** `ColumnTransformer` + `SimpleImputer` fit duy nhất trên tập Training. Thực nghiệm 1 (5-Fold CV trên Train với `DecisionTreeClassifier(random_state=42)`) chứng minh **Median Imputation** (`Accuracy = 0.5935`, `F1 = 0.5015`) vượt trội hơn **Mean Imputation** (`Accuracy = 0.5809`, `F1 = 0.4821`). Ngoài ra, thực nghiệm kiểm chứng Scaler cho thấy **Không chuẩn hóa**, **StandardScaler** và **MinMaxScaler** cho kết quả 5-Fold CV giống hệt nhau (`CV Accuracy = 0.6248`, `CV F1 = 0.3308`, `CV ROC-AUC = 0.5860` ở `max_depth=7, min_samples_leaf=5`).
- **Siêu tham số tối ưu (GridSearchCV, 384 tổ hợp, 5-fold Stratified CV, `refit="f1"`):**
  `criterion='entropy'`, `max_depth=None`, `min_samples_split=20`, `min_samples_leaf=2`, `class_weight='balanced'` (độ sâu cây `28`, `243` nút lá).
- **Kết quả đánh giá trên tập Test độc lập (656 mẫu):**
  - Accuracy: **0.5793** (57.93%)
  - Precision (lớp 1): **0.4655** (46.55%)
  - Recall (lớp 1): **0.5273** (52.73%)
  - F1-score (lớp 1): **0.4945** (49.45%)
  - ROC-AUC: **0.5825** (58.25%)
  - Confusion Matrix: `TN = 245`, `FP = 155`, `FN = 121`, `TP = 135`
- **Top 3 thuộc tính quan trọng nhất (Feature Importance):** `Sulfate` (`15.15%`), `Chloramines` (`14.31%`), `Hardness` (`13.58%`).

---

## 6. Tài liệu chi tiết

- [Tổng quan dự án & Kiến trúc (project_overview.md)](docs/project_overview.md)
- [Giải thích thuật toán & Chuẩn bị vấn đáp (algorithm_explanation.md)](docs/algorithm_explanation.md)
- [Báo cáo kiểm tra & Tiền xử lý dữ liệu (preprocessing_report.md)](docs/preprocessing_report.md)
- [Hướng dẫn trình diễn trên VS Code (demo_guide.md)](docs/demo_guide.md)
