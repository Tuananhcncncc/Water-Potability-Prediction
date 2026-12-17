# Giải thích thuật toán Decision Tree & Kết quả thực nghiệm

Tài liệu này trình bày cơ sở lý thuyết của **`DecisionTreeClassifier`**, cách tối ưu siêu tham số bằng **`GridSearchCV`**, phân tích kết quả thực tế của dự án và bộ câu hỏi – trả lời gợi ý cho buổi **vấn đáp bảo vệ đồ án**.

---

## 1. Thuật toán Decision Tree Classifier

### 1.1. Nguyên lý hoạt động
`DecisionTreeClassifier` (trong Scikit-learn sử dụng biến thể tối ưu của thuật toán **CART** — *Classification and Regression Trees*) là mô hình học có giám sát dạng cây phân cấp. Mô hình học một tập hợp các luật điều kiện dạng **`if - else`** dựa trên các thuộc tính đầu vào để phân loại mẫu dữ liệu vào các nhãn mục tiêu (`0` hoặc `1`).

Cấu trúc cây gồm:
- **Nút gốc (Root Node):** Chứa toàn bộ tập dữ liệu huấn luyện (2.620 mẫu).
- **Nút trong (Internal Nodes):** Mỗi nút kiểm tra một điều kiện trên một thuộc tính tại một ngưỡng cắt $t$ (ví dụ: $Sulfate \le 333.07$).
- **Nút lá (Leaf Nodes):** Đưa ra nhãn dự đoán cuối cùng và phân phối xác suất của từng lớp tại nút lá đó.

### 1.2. Cách phân chia nút: Gini Impurity và Entropy
Tại mỗi nút $D$, thuật toán tìm cặp `(thuộc tính j, ngưỡng t)` chia $D$ thành $D_{left}$ và $D_{right}$ sao cho độ hỗn tạp sau khi chia giảm nhiều nhất (**Impurity Decrease** lớn nhất).

1. **Gini Impurity:**
   $$Gini(D) = 1 - \sum_{k=1}^{C} p_k^2$$
2. **Entropy (Information Gain):**
   $$Entropy(D) = - \sum_{k=1}^{C} p_k \log_2(p_k)$$

Trong đó $p_k$ là tỷ lệ mẫu thuộc lớp $k$ trong tập $D$. Giá trị bằng `0` khi nút thuần nhất (chỉ gồm 1 lớp).

### 1.3. Cách xây dựng cây và điều kiện dừng
1. Bắt đầu từ nút gốc với toàn bộ dữ liệu Training.
2. Duyệt tất cả các thuộc tính và ngưỡng ứng viên để chọn phép chia làm giảm Gini/Entropy nhiều nhất.
3. Tiếp tục đệ quy trên hai tập con $D_{left}$ và $D_{right}$.
4. Dừng phân nhánh khi thỏa một trong các điều kiện: nút đã thuần nhất, đạt độ sâu tối đa (`max_depth`), số mẫu tại nút nhỏ hơn `min_samples_split`, hoặc nhánh con sau khi chia có ít hơn `min_samples_leaf` mẫu.

### 1.4. Input và Output
- **Input:** Vector gồm 9 thuộc tính số của một mẫu nước đã được điền giá trị thiếu (`SimpleImputer`).
- **Output:** Nhãn dự đoán `0` (Không uống được theo nhãn dataset) hoặc `1` (Uống được theo nhãn dataset), kèm xác suất dự đoán $P(y=0|x), P(y=1|x)$ tính từ tỷ lệ lớp tại nút lá tương ứng.

### 1.5. Ưu điểm và Nhược điểm
- **Ưu điểm:**
  - Trực quan, dễ giải thích được từng quyết định theo đường đi của cây (White-box model).
  - Xử lý tự nhiên quan hệ phi tuyến và tương tác giữa nhiều thuộc tính (rất phù hợp khi tương quan tuyến tính đơn biến thấp như bộ dữ liệu này).
  - Không yêu cầu chuẩn hóa (Scaling) dữ liệu đầu vào.
- **Nhược điểm:**
  - Rất dễ **overfitting** nếu để cây phát triển tự do không giới hạn.
  - Nhạy cảm với thay đổi nhỏ trong tập huấn luyện (có phương sai cao hơn các mô hình ensemble như Random Forest).

---

## 2. Tối ưu siêu tham số bằng GridSearchCV

Để tránh chọn tham số cảm tính và tuyệt đối không làm rò rỉ dữ liệu Test, dự án áp dụng **`GridSearchCV`** với **`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`** chỉ trên **tập Training (2.620 mẫu)**:

- **Không gian tìm kiếm (384 tổ hợp × 5 folds = 1.920 lần huấn luyện):**
  - `criterion`: `["gini", "entropy"]`
  - `max_depth`: `[3, 5, 7, 10, 15, None]`
  - `min_samples_split`: `[2, 5, 10, 20]`
  - `min_samples_leaf`: `[1, 2, 5, 10]`
  - `class_weight`: `[None, "balanced"]`
- **Chỉ số lựa chọn mô hình (`refit="f1"`):** Vì dữ liệu mất cân bằng (60.99% lớp `0` vs 39.01% lớp `1`), tối ưu theo `F1-score` giúp mô hình cân bằng giữa `Precision` và `Recall` của lớp `1`, tránh tình trạng thiên lệch đoán toàn lớp `0`.

### Cấu hình tốt nhất tìm được trên tập Training
- `criterion`: `entropy`
- `max_depth`: `None`
- `min_samples_split`: `20`
- `min_samples_leaf`: `2`
- `class_weight`: `balanced`
- Độ sâu thực tế của cây: `28`, tổng số nút lá: `243`.

---

## 3. Phân tích kết quả thực nghiệm (dữ liệu thật)

| Chỉ số | CV Mean (Training 5-Fold) | CV Std | Tập Test (656 mẫu) | Chênh lệch (Test - CV) |
|---|---:|---:|---:|---:|
| Accuracy | 0.6015 | 0.0250 | **0.5793** | -0.0222 |
| Precision (Lớp 1) | 0.4917 | 0.0261 | **0.4655** | -0.0262 |
| Recall (Lớp 1) | 0.5929 | 0.0524 | **0.5273** | -0.0656 |
| F1-score (Lớp 1) | 0.5366 | 0.0307 | **0.4945** | -0.0421 |
| ROC-AUC | 0.6251 | 0.0202 | **0.5825** | -0.0426 |

**Confusion Matrix trên tập Test (656 mẫu):**
- `TN = 245` (Thực tế `0`, dự đoán `0`)
- `FP = 155` (Thực tế `0`, dự đoán nhầm `1`)
- `FN = 121` (Thực tế `1`, dự đoán nhầm `0`)
- `TP = 135` (Thực tế `1`, dự đoán `1`)

**Độ quan trọng thuộc tính (Feature Importance):**
1. `Sulfate`: **15.15%**
2. `Chloramines`: **14.31%**
3. `Hardness`: **13.58%**
4. `ph`: **12.88%**
5. `Turbidity`: **11.16%**
6. `Solids`: **10.73%**
7. `Trihalomethanes`: **7.78%**
8. `Conductivity`: **7.42%**
9. `Organic_carbon`: **6.99%**

**Nhận xét chuyên môn:**
1. Độ chính xác ~58%–60% và ROC-AUC ~0.58–0.63 trên một cây quyết định đơn lẻ là kết quả phản ánh đúng bản chất khó của bộ dữ liệu Kaggle Water Potability (tương quan tuyến tính đơn biến với nhãn cực thấp, tối đa chỉ `0.0337` ở `Solids`, hai lớp chồng lấn mạnh trong không gian đặc trưng).
2. Nhờ `class_weight="balanced"` và tối ưu theo `F1`, mô hình đạt `Recall = 0.5273` trên lớp `1` (thay vì chỉ `~0.24` như khi không cân bằng lớp trong thực nghiệm scaling cơ sở).
3. Chú ý `Train_F1 = 0.8231` trong khi `CV_F1 = 0.5366` và `Test_F1 = 0.4945`, cho thấy cây sâu (`max_depth=None, min_samples_split=20`) vẫn có xu hướng khớp khá sát tập huấn luyện — đây là đặc điểm cố hữu của một cây quyết định đơn lẻ trên dữ liệu nhiễu.

---

## 4. Gợi ý trả lời câu hỏi vấn đáp (Q&A)

1. **Tại sao không dùng Accuracy để chọn tham số trên GridSearchCV?**
   > Vì tập dữ liệu mất cân bằng (60.99% nhãn `0`, 39.01% nhãn `1`). Nếu chỉ tối ưu Accuracy, cây dễ thiên về đoán nhãn `0` dẫn đến Recall của lớp `1` rất thấp. Chọn `refit="f1"` giúp cân bằng Precision và Recall trên lớp `1`.

2. **Tại sao Decision Tree không cần StandardScaler hoặc MinMaxScaler?**
   > Vì Decision Tree chỉ so sánh thứ tự $x_j \le t$ trên từng thuộc tính riêng lẻ. Các phép biến đổi tuyến tính đơn điệu tăng như StandardScaler hay MinMaxScaler không làm thay đổi thứ tự tương đối giữa các điểm dữ liệu, do đó cấu trúc phân chia và hiệu năng mô hình giữ nguyên (đã chứng minh bằng thực nghiệm: cả 3 phương pháp đều cho `CV Accuracy = 0.6248`, `CV F1 = 0.3308`, `CV ROC-AUC = 0.5860`).

3. **Làm thế nào để chứng minh dự án không có Data Leakage?**
   > Tập Test (20% = 656 mẫu) được tách ngay từ đầu bằng `train_test_split(..., stratify=y, random_state=42)`. Bộ điền thiếu `SimpleImputer(strategy="median")` được đặt trong `Pipeline` nên khi chạy `GridSearchCV` và `fit`, giá trị trung vị chỉ được tính trên các fold Training (hoặc toàn bộ `X_train` 2.620 mẫu), tuyệt đối không dùng thông tin của `X_test`.

4. **Nếu muốn cải thiện độ chính xác hơn nữa trong tương lai thì làm gì?**
   > Do bài toán yêu cầu sử dụng duy nhất thuật toán `DecisionTreeClassifier`, mô hình giữ ở mức đơn cây để đảm bảo tính diễn giải. Nếu mở rộng ngoài phạm vi môn học, có thể thử các phương pháp ensemble từ nhiều cây quyết định như `RandomForestClassifier`, `GradientBoostingClassifier` hoặc `XGBoost` để giảm phương sai.
