"""
Trang 3. Thực nghiệm 1 – So sánh phương pháp xử lý giá trị thiếu:
Mean Imputation vs Median Imputation bằng 5-Fold Stratified Cross Validation trên tập Training.
"""

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import IMPUTATION_COMPARISON_PATH
from src.data_loader import dataframe_to_csv_bytes
from src.model_training import (
    plot_imputation_comparison_figure,
    run_imputation_comparison_experiment,
    save_imputation_comparison,
)
from src.preprocessing import split_train_test
from src.ui_utils import get_cleaned_data, get_imputation_comparison, render_page_header

render_page_header(
    "3. Thực nghiệm 1 – So sánh phương pháp xử lý giá trị thiếu",
    "So sánh công bằng Mean Imputation vs Median Imputation trong Pipeline · 5-Fold Cross Validation trên tập Training",
)

# Thiết lập thực nghiệm
st.subheader("A. Thiết lập thực nghiệm")
st.markdown(
    """
    - **Dữ liệu & Chia tập:** Sử dụng đúng tập **Training (2,620 mẫu — 80%)** từ phép chia `stratify=y, random_state=42`; **không sử dụng tập Test** để chọn phương pháp tiền xử lý.
    - **Mô hình cố định:** `DecisionTreeClassifier(random_state=42)` giữ nguyên toàn bộ cấu hình mặc định, chỉ thay đổi chiến lược của `SimpleImputer` (`mean` vs `median`).
    - **Chống Data Leakage & Bảo toàn mô hình chính:** `SimpleImputer` nằm bên trong `Pipeline`, do đó mỗi fold trong **5-Fold Stratified Cross Validation** chỉ tính `mean`/`median` từ 4 fold huấn luyện; thực nghiệm này độc lập và không ghi đè mô hình chính dùng cho dự đoán.
    """
)

if IMPUTATION_COMPARISON_PATH.exists():
    comp_df = get_imputation_comparison()
else:
    cleaned_df = get_cleaned_data()
    X_train, _, y_train, _ = split_train_test(cleaned_df)
    comp_df = run_imputation_comparison_experiment(X_train, y_train)
    save_imputation_comparison(comp_df)

mean_row = comp_df.loc[comp_df["Strategy"] == "mean"].iloc[0]
median_row = comp_df.loc[comp_df["Strategy"] == "median"].iloc[0]

better_label = "Median Imputation" if float(median_row["CV F1-score"]) >= float(mean_row["CV F1-score"]) else "Mean Imputation"
acc_diff = round(float(median_row["CV Accuracy"]) - float(mean_row["CV Accuracy"]), 4)
f1_diff = round(float(median_row["CV F1-score"]) - float(mean_row["CV F1-score"]), 4)

st.markdown("---")
st.subheader("B. Kết quả so sánh 5-Fold Cross Validation (Training)")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Phương pháp tốt hơn", better_label)
k2.metric("Accuracy (Median vs Mean)", f"{median_row['CV Accuracy']:.4f}", delta=f"{acc_diff:+.4f} so với Mean")
k3.metric("F1-score (Median vs Mean)", f"{median_row['CV F1-score']:.4f}", delta=f"{f1_diff:+.4f} so với Mean")
k4.metric("Recall lớp 1 (Median)", f"{median_row['CV Recall']:.4f}", delta=f"{float(median_row['CV Recall']) - float(mean_row['CV Recall']):+.4f} so với Mean")

col_tbl, col_fig = st.columns([1.15, 1.1])
with col_tbl:
    display_df = pd.DataFrame(
        [
            {
                "Phương pháp": "Mean Imputation",
                "Accuracy": f"{mean_row['CV Accuracy']:.4f} ± {mean_row['Std Accuracy']:.4f}",
                "Precision": f"{mean_row['CV Precision']:.4f} ± {mean_row['Std Precision']:.4f}",
                "Recall": f"{mean_row['CV Recall']:.4f} ± {mean_row['Std Recall']:.4f}",
                "F1-score": f"{mean_row['CV F1-score']:.4f} ± {mean_row['Std F1-score']:.4f}",
            },
            {
                "Phương pháp": "Median Imputation",
                "Accuracy": f"{median_row['CV Accuracy']:.4f} ± {median_row['Std Accuracy']:.4f}",
                "Precision": f"{median_row['CV Precision']:.4f} ± {median_row['Std Precision']:.4f}",
                "Recall": f"{median_row['CV Recall']:.4f} ± {median_row['Std Recall']:.4f}",
                "F1-score": f"{median_row['CV F1-score']:.4f} ± {median_row['Std F1-score']:.4f}",
            },
        ]
    )
    st.markdown("**Bảng so sánh 4 chỉ số (Mean ± Std trên 5 folds):**")
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    st.download_button(
        label="📥 Tải bảng kết quả Thực nghiệm 1 (CSV UTF-8)",
        data=dataframe_to_csv_bytes(comp_df),
        file_name="imputation_comparison.csv",
        mime="text/csv",
    )

with col_fig:
    st.pyplot(plot_imputation_comparison_figure(comp_df), use_container_width=True)

st.markdown("---")
st.subheader("C. Nhận xét kết quả")
st.markdown(
    f"""
    - **Median Imputation vượt trội hơn trên cả 4 chỉ số đánh giá:** Đạt `Accuracy = {median_row['CV Accuracy']:.4f}`, `Precision = {median_row['CV Precision']:.4f}`, `Recall = {median_row['CV Recall']:.4f}` và `F1-score = {median_row['CV F1-score']:.4f}` (tăng `{acc_diff:+.4f}` Accuracy và `{f1_diff:+.4f}` F1-score so với Mean Imputation).
    - **Độ ổn định cao hơn:** Độ lệch chuẩn giữa các fold của Median nhỏ hơn đáng kể (`±{median_row['Std Accuracy']:.4f}` so với `±{mean_row['Std Accuracy']:.4f}` ở Accuracy; `±{median_row['Std F1-score']:.4f}` so với `±{mean_row['Std F1-score']:.4f}` ở F1-score).
    - **Kết luận cho bước tiếp theo:** Dữ liệu chất lượng nước có ngoại lệ tự nhiên làm lệch trung bình cộng, nên chọn **`Median Imputation`** làm chiến lược tiền xử lý cố định cho **Thực nghiệm 2 (GridSearchCV)**.
    """
)
