"""
Trang 1. Tổng quan — Mục tiêu dự án, bài toán, dataset, thuật toán và quy trình tổng quát.
"""

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FEATURE_COLUMNS, FEATURE_METADATA, TARGET_COLUMN
from src.data_loader import get_dataset_summary
from src.ui_utils import get_raw_data, render_page_header

render_page_header(
    "1. Tổng quan dự án",
    "Đề tài học phần Kho dữ liệu và Khai phá dữ liệu · Dự đoán khả năng nước uống được (Water Potability Prediction)",
)

raw_df = get_raw_data()
summary = get_dataset_summary(raw_df)
pot_0 = summary["potability_df"].loc[summary["potability_df"]["Nhãn"] == 0].iloc[0]
pot_1 = summary["potability_df"].loc[summary["potability_df"]["Nhãn"] == 1].iloc[0]

# KPI nổi bật
k1, k2, k3, k4 = st.columns(4)
k1.metric("Tổng số mẫu dữ liệu", f"{summary['n_rows']:,}")
k2.metric("Số thuộc tính đầu vào", f"{summary['n_features']} chỉ số")
k3.metric(
    "Potable (Nhãn 1)",
    f"{int(pot_1['Số lượng']):,} mẫu",
    delta=f"{pot_1['Tỷ lệ (%)']}% tổng dữ liệu",
    delta_color="off",
)
k4.metric(
    "Not Potable (Nhãn 0)",
    f"{int(pot_0['Số lượng']):,} mẫu",
    delta=f"{pot_0['Tỷ lệ (%)']}% tổng dữ liệu",
    delta_color="off",
)

# Thanh tỷ lệ hai lớp gọn nhẹ
st.markdown(
    f"""
    <div style="margin: 8px 0 18px 0;">
        <div style="display:flex; justify-content:space-between; font-size:0.84rem; color:#243B53; margin-bottom:4px;">
            <span><strong>Not Potable (0):</strong> {int(pot_0['Số lượng']):,} mẫu ({pot_0['Tỷ lệ (%)']}%)</span>
            <span><strong>Potable (1):</strong> {int(pot_1['Số lượng']):,} mẫu ({pot_1['Tỷ lệ (%)']}%)</span>
        </div>
        <div style="display:flex; height:10px; border-radius:5px; overflow:hidden; border:1px solid #CBE4F9;">
            <div style="width:{pot_0['Tỷ lệ (%)']}%; background-color:#0B4F8A;"></div>
            <div style="width:{pot_1['Tỷ lệ (%)']}%; background-color:#0E9AA7;"></div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Thông tin cốt lõi dạng 2 cột súc tích
col_info1, col_info2 = st.columns(2)

with col_info1:
    st.subheader("Thông tin bài toán & Dữ liệu")
    st.markdown(
        f"""
        - **Mục tiêu dự án:** Xây dựng quy trình khai phá dữ liệu hoàn chỉnh để phân tích chất lượng nước và dự đoán khả năng uống được (`Potability`), trực quan hóa trên Streamlit.
        - **Bài toán phân loại:** Phân loại nhị phân (`Binary Classification`) từ **9 thuộc tính hóa-lý** thành 2 nhãn: `1` (*Potable — Uống được theo nhãn dataset*) và `0` (*Not Potable — Không uống được*).
        - **Dataset sử dụng:** Kaggle *Water Potability* (`data/raw/water_potability.csv`) gồm **{summary['n_rows']:,} mẫu**, có **{summary['total_missing']:,} ô thiếu** ở 3 cột (`Sulfate`, `ph`, `Trihalomethanes`) và **{summary['duplicate_count']} dòng trùng lặp**.
        - **Thuật toán chính:** `DecisionTreeClassifier` (Scikit-learn), kết hợp `SimpleImputer` trong `Pipeline` và tối ưu bằng `GridSearchCV`.
        """
    )

with col_info2:
    st.subheader("Quy trình thực hiện tổng quát")
    st.markdown(
        """
        1. **Khám phá & làm sạch ban đầu:** Kiểm tra kiểu dữ liệu, trùng lặp và miền giá trị (`water_potability_cleaned.csv`).
        2. **Chia dữ liệu chuẩn:** Tách `80% Train (2,620)` / `20% Test (656)` theo `stratify=y`, `random_state=42`.
        3. **Thực nghiệm 1 (Imputation):** So sánh `Mean` vs `Median Imputation` bằng 5-Fold CV trên tập Train.
        4. **Thực nghiệm 2 (Tối ưu mô hình):** Chạy `GridSearchCV` (5-Fold CV trên Train) tìm siêu tham số tối ưu cho Decision Tree.
        5. **Thực nghiệm 3 (Đánh giá độc lập):** Đánh giá mô hình tốt nhất trên tập Test với Confusion Matrix, Accuracy, Precision, Recall, F1-score và ROC-AUC.
        6. **Dự đoán thực tế:** Nhập 9 chỉ số mẫu mới qua Pipeline đã huấn luyện.
        """
    )

st.markdown("---")
st.subheader("Danh mục 9 thuộc tính đầu vào và biến mục tiêu")
meta_rows = [
    {
        "Thuộc tính": col,
        "Tên gọi": FEATURE_METADATA[col]["label"],
        "Đơn vị": FEATURE_METADATA[col]["unit"],
        "Mô tả ngắn": FEATURE_METADATA[col]["description"],
    }
    for col in FEATURE_COLUMNS
]
meta_rows.append(
    {
        "Thuộc tính": TARGET_COLUMN,
        "Tên gọi": "Biến mục tiêu",
        "Đơn vị": "0 / 1",
        "Mô tả ngắn": "0: Not Potable (Không uống được) · 1: Potable (Uống được)",
    }
)
st.dataframe(pd.DataFrame(meta_rows), use_container_width=True, hide_index=True)
