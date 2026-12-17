# Hướng dẫn trình diễn trực tiếp trên VS Code (Demo Guide)

Tài liệu này giúp bạn chuẩn bị và trình diễn dự án **Water Potability Prediction** trước giảng viên môn **Kho dữ liệu và Khai phá dữ liệu** theo cấu trúc **6 trang báo cáo thực nghiệm**.

---

## 1. Chuẩn bị trước buổi trình diễn (Checklist)

1. Mở thư mục `Water-Potability-Prediction` bằng **VS Code**.
2. Kiểm tra Python Interpreter trong VS Code (`Ctrl + Shift + P` → `Python: Select Interpreter`) và chọn `.\.venv\Scripts\python.exe`.
3. Chạy kiểm thử nhanh trong Terminal (`Ctrl + ~`):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   pytest -v
   ```
   Đảm bảo toàn bộ `14/14` test đều `PASSED`.
4. Khởi chạy Streamlit Dashboard:
   ```powershell
   streamlit run app.py
   ```
   (Hoặc bấm `F5` chọn cấu hình **Run Streamlit Dashboard (app.py)**).

---

## 2. Kịch bản trình diễn 6 trang Dashboard (7–10 phút)

1. **Trang 1 — Tổng quan (`1_Tong_Quan.py`):** Giới thiệu ngắn gọn mục tiêu bài toán phân loại nhị phân, tập dữ liệu Kaggle (`3,276` mẫu, `9` thuộc tính, tỷ lệ Potable `39.01%` / Not Potable `60.99%`), thuật toán `DecisionTreeClassifier` và quy trình 6 bước.
2. **Trang 2 — Dữ liệu và tiền xử lý (`2_Du_Lieu_Va_Tien_Xu_Ly.py`):**
   - Mục A: Xem dữ liệu gốc (`data/raw/water_potability.csv`), kiểu dữ liệu, `1,434` ô thiếu, `0` dòng trùng lặp.
   - Mục B & C: Giải thích không xóa dòng thiếu (`3,276` dòng vẫn giữ nguyên), xử lý bằng `SimpleImputer(median)` trong Pipeline và đối chiếu bảng trước/sau (`1,434 → 0` ô thiếu).
   - Mục D: Trình bày chia `80:20` (`2,620` Train / `656` Test, `stratify=y, random_state=42`) chống Data Leakage; mở expander kiểm chứng IQR & Scaler nếu được hỏi.
3. **Trang 3 — Thực nghiệm 1 (`3_Thuc_Nghiem_1_Imputation.py`):** Trình bày so sánh công bằng `Mean Imputation` vs `Median Imputation` trên cùng tập Train với 5-Fold CV (`Median` đạt `Accuracy = 0.5935`, `F1 = 0.5015` cao hơn `Mean` `0.5809`, `0.4821`).
4. **Trang 4 — Thực nghiệm 2 (`4_Thuc_Nghiem_2_GridSearchCV.py`):** Trình bày không gian tìm kiếm `GridSearchCV` (`384` tổ hợp × `5` folds, `refit='f1'`), tham số tốt nhất, điểm CV tốt nhất và bảng Top 5 cấu hình.
5. **Trang 5 — Thực nghiệm 3 (`5_Thuc_Nghiem_3_Danh_Gia.py`):** Trình bày kết quả trên `656` mẫu Test độc lập (`Accuracy = 0.5793`, `Precision = 0.4655`, `Recall = 0.5273`, `F1 = 0.4945`, `ROC-AUC = 0.5825`), Confusion Matrix (`TN=245, FP=155, FN=121, TP=135`), bảng chi tiết 2 lớp và `Feature Importance`.
6. **Trang 6 — Dự đoán & Kết luận (`6_Du_Doan_Va_Ket_Luan.py`):** Bấm nút điền mẫu thực tế (hoặc nhập thông số bất kỳ), nhấn **Dự đoán**, xem xác suất 2 lớp, đường đi quyết định, lưu ý học thuật, xuất CSV lịch sử và tóm tắt phần Kết luận ngắn gọn ở cuối trang.
