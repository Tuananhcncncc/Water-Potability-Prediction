"""
Trang 2. Dữ liệu và tiền xử lý —
A. Khám phá ban đầu · B. Quá trình tiền xử lý · C. So sánh trước/sau · D. Chia tập dữ liệu.
"""

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FEATURE_COLUMNS, MODEL_ARTIFACT_PATH, TARGET_COLUMN, TRAINING_RESULTS_PATH
from src.data_loader import get_dataset_summary
from src.model_training import run_scaling_comparison_experiment
from src.preprocessing import (
    build_model_ready_preview,
    check_domain_ranges,
    compute_iqr_outliers,
    split_train_test,
)
from src.ui_utils import (
    build_water_column_config,
    get_cleaned_data,
    get_model_pipeline,
    get_raw_data,
    get_training_artifacts,
    render_page_header,
    render_paginated_dataframe,
)

render_page_header(
    "2. Dữ liệu và tiền xử lý",
    "Khám phá dữ liệu gốc · Xử lý giá trị thiếu bằng Median Imputation trong Pipeline · So sánh trước/sau · Chia Train/Test 80:20",
)

raw_df = get_raw_data()
cleaned_df = get_cleaned_data()
raw_summary = get_dataset_summary(raw_df)

if not (MODEL_ARTIFACT_PATH.exists() and TRAINING_RESULTS_PATH.exists()):
    st.error("Chưa có file Pipeline đã huấn luyện. Vui lòng chạy `python -m scripts.train_pipeline`.")
    st.stop()

pipeline = get_model_pipeline()
mr_bundle = build_model_ready_preview(pipeline, cleaned_df)
model_ready_df: pd.DataFrame = mr_bundle["model_ready_df"]
missing_comp_df: pd.DataFrame = mr_bundle["missing_comparison_df"]
had_missing_mask = mr_bundle["had_missing_mask"]

# ------------------------------------------------------------------
# A. KHÁM PHÁ DỮ LIỆU BAN ĐẦU
# ------------------------------------------------------------------
st.subheader("A. Khám phá dữ liệu ban đầu (`data/raw/water_potability.csv`)")
a1, a2, a3, a4 = st.columns(4)
a1.metric("Kích thước dataset", f"{raw_df.shape[0]:,} × {raw_df.shape[1]}")
a2.metric("Tổng giá trị thiếu", f"{raw_summary['total_missing']:,} ô", delta=f"{raw_summary['total_missing_pct']}%", delta_color="off")
a3.metric("Dòng trùng lặp", f"{raw_summary['duplicate_count']:,} dòng")
pot_0 = raw_summary["potability_df"].loc[raw_summary["potability_df"]["Nhãn"] == 0].iloc[0]
pot_1 = raw_summary["potability_df"].loc[raw_summary["potability_df"]["Nhãn"] == 1].iloc[0]
a4.metric(
    "Phân bố Potability (0 / 1)",
    f"{int(pot_0['Số lượng']):,} / {int(pot_1['Số lượng']):,}",
    delta=f"{pot_0['Tỷ lệ (%)']}% / {pot_1['Tỷ lệ (%)']}%",
    delta_color="off",
)

col_a1, col_a2 = st.columns([1.15, 1.35])
with col_a1:
    st.markdown("**Kiểu dữ liệu & Thống kê giá trị thiếu:**")
    st.dataframe(
        raw_summary["missing_df"],
        use_container_width=True,
        hide_index=True,
        column_config={"Tỷ lệ thiếu (%)": st.column_config.NumberColumn("Tỷ lệ thiếu (%)", format="%.2f%%")},
    )

with col_a2:
    st.markdown("**Xem trước dữ liệu gốc:**")
    render_paginated_dataframe(raw_df, key_prefix="p2_raw", default_rows=10, source_label="Raw")

st.markdown("---")

# ------------------------------------------------------------------
# B. QUÁ TRÌNH TIỀN XỬ LÝ
# ------------------------------------------------------------------
st.subheader("B. Quá trình tiền xử lý dữ liệu")

st.markdown(
    """
    - **Bước 1 — Kiểm tra và làm sạch ban đầu (`scripts/clean_water_data.py` → `water_potability_cleaned.csv`):**
      Kiểm tra kiểu dữ liệu (`float64`/`int64`), kiểm tra miền giá trị vật lý (không có giá trị âm, `ph` trong `[0, 14]`) và trùng lặp (`0` dòng).
      **Không xóa các dòng bị thiếu**: toàn bộ **3,276 dòng** được giữ nguyên và **1,434 ô thiếu vẫn còn** trong tệp CSV sau làm sạch ban đầu để tránh mất ~38% dữ liệu và tránh Data Leakage.
    - **Bước 2 — Xử lý giá trị thiếu bằng `SimpleImputer(strategy="median")` trong `Pipeline`:**
      Chỉ 3 thuộc tính có giá trị thiếu là `Sulfate` (`781` ô — `23.84%`), `ph` (`491` ô — `14.99%`) và `Trihalomethanes` (`162` ô — `4.95%`).
      **Lý do chọn Median Imputation:** Các chỉ số hóa-lý có ngoại lệ theo IQR, nên giá trị trung vị (`median`) ổn định hơn giá trị trung bình (`mean`), đồng thời kết quả **Thực nghiệm 1** xác nhận `Median` cho hiệu năng 5-Fold CV tốt hơn `Mean`.
    - **Kiểm tra dữ liệu sau xử lý trong Pipeline:** Sau khi áp dụng `.transform()` bằng `SimpleImputer(median)` đã `fit` trên tập Training, toàn bộ **3,276 dòng** được giữ nguyên và số giá trị thiếu giảm từ **1,434 → 0**.
    """
)

missing_detail_df = missing_comp_df[missing_comp_df["Thiếu trước xử lý"] > 0].copy()
missing_detail_df["Tỷ lệ thiếu trước xử lý (%)"] = (
    missing_detail_df["Thiếu trước xử lý"] / len(cleaned_df) * 100.0
).round(2)
st.dataframe(
    missing_detail_df[
        ["Thuộc tính", "Thiếu trước xử lý", "Tỷ lệ thiếu trước xử lý (%)", "Thiếu sau xử lý", "Giá trị điền (Median từ Train)"]
    ],
    use_container_width=True,
    hide_index=True,
    column_config={
        "Tỷ lệ thiếu trước xử lý (%)": st.column_config.NumberColumn("Tỷ lệ thiếu trước xử lý (%)", format="%.2f%%"),
        "Giá trị điền (Median từ Train)": st.column_config.NumberColumn("Giá trị điền (Median từ Train)", format="%.4f"),
    },
)

st.markdown("---")

# ------------------------------------------------------------------
# C. SO SÁNH TRƯỚC VÀ SAU TIỀN XỬ LÝ
# ------------------------------------------------------------------
st.subheader("C. So sánh trước và sau tiền xử lý (Minh họa biến đổi từ Pipeline)")

comp_overview_df = pd.DataFrame(
    [
        {
            "Chỉ tiêu": "Số dòng dữ liệu",
            "Trước Imputation (water_potability_cleaned.csv)": f"{cleaned_df.shape[0]:,}",
            "Sau Imputation (Pipeline.transform minh họa)": f"{model_ready_df.shape[0]:,}",
        },
        {
            "Chỉ tiêu": "Số cột",
            "Trước Imputation (water_potability_cleaned.csv)": f"{cleaned_df.shape[1]}",
            "Sau Imputation (Pipeline.transform minh họa)": f"{model_ready_df.shape[1]}",
        },
        {
            "Chỉ tiêu": "Tổng số giá trị thiếu",
            "Trước Imputation (water_potability_cleaned.csv)": f"{int(cleaned_df.isna().sum().sum()):,}",
            "Sau Imputation (Pipeline.transform minh họa)": f"{int(model_ready_df.isna().sum().sum()):,}",
        },
        {
            "Chỉ tiêu": "Phân bố Potability (0 / 1)",
            "Trước Imputation (water_potability_cleaned.csv)": f"{int((cleaned_df[TARGET_COLUMN] == 0).sum()):,} / {int((cleaned_df[TARGET_COLUMN] == 1).sum()):,}",
            "Sau Imputation (Pipeline.transform minh họa)": f"{int((model_ready_df[TARGET_COLUMN] == 0).sum()):,} / {int((model_ready_df[TARGET_COLUMN] == 1).sum()):,}",
        },
    ]
)
st.dataframe(comp_overview_df, use_container_width=True, hide_index=True)

st.markdown("**Minh họa các dòng từng bị thiếu trước và sau khi điền Median (từ tập Train):**")
col_before, col_after = st.columns(2)
sample_missing_idx = cleaned_df.index[had_missing_mask][:10]
col_cfg = build_water_column_config(cleaned_df)

with col_before:
    st.caption("Trước xử lý (còn `None/NaN` ở `ph`, `Sulfate`, `Trihalomethanes`):")
    st.dataframe(
        cleaned_df.loc[sample_missing_idx, ["ph", "Sulfate", "Trihalomethanes", TARGET_COLUMN]],
        use_container_width=True,
        column_config=col_cfg,
    )

with col_after:
    st.caption("Sau xử lý bằng `SimpleImputer(median)` đã fit trên Train:")
    st.dataframe(
        model_ready_df.loc[sample_missing_idx, ["ph", "Sulfate", "Trihalomethanes", TARGET_COLUMN]],
        use_container_width=True,
        column_config=col_cfg,
    )

st.markdown(
    '<div class="note-box">'
    '<strong>Lưu ý kỹ thuật:</strong> Bảng sau xử lý ở trên chỉ dùng <code>.transform()</code> từ bộ điền thiếu đã <code>fit</code> trên tập Training để minh họa dữ liệu sau khi điền thiếu. '
    'Tệp <code>water_potability_cleaned.csv</code> và <code>water_potability.csv</code> trên ổ đĩa không bị ghi đè.'
    '</div>',
    unsafe_allow_html=True,
)

st.markdown("---")

# ------------------------------------------------------------------
# D. CHIA TẬP DỮ LIỆU & CHỐNG DATA LEAKAGE
# ------------------------------------------------------------------
st.subheader("D. Chia tập dữ liệu (Train/Test = 80:20)")
X_train, X_test, y_train, y_test = split_train_test(cleaned_df)

d1, d2, d3 = st.columns(3)
d1.metric("Tập Training (80%)", f"{len(X_train):,} mẫu", delta="Dùng fit Imputer, CV & GridSearchCV", delta_color="off")
d2.metric("Tập Testing (20%)", f"{len(X_test):,} mẫu", delta="Giữ độc lập để đánh giá cuối cùng", delta_color="off")
d3.metric("Tham số chia tập", "stratify=y · random_state=42", delta="Bảo toàn tỷ lệ lớp 60.99% / 39.01%", delta_color="off")

split_dist_df = pd.DataFrame(
    [
        {
            "Tập dữ liệu": "Toàn bộ (3,276)",
            "Not Potable (0)": int((cleaned_df[TARGET_COLUMN] == 0).sum()),
            "Potable (1)": int((cleaned_df[TARGET_COLUMN] == 1).sum()),
            "Tỷ lệ lớp 1 (%)": round(float(cleaned_df[TARGET_COLUMN].mean() * 100), 2),
        },
        {
            "Tập dữ liệu": "Training 80% (2,620)",
            "Not Potable (0)": int((y_train == 0).sum()),
            "Potable (1)": int((y_train == 1).sum()),
            "Tỷ lệ lớp 1 (%)": round(float(y_train.mean() * 100), 2),
        },
        {
            "Tập dữ liệu": "Testing 20% (656)",
            "Not Potable (0)": int((y_test == 0).sum()),
            "Potable (1)": int((y_test == 1).sum()),
            "Tỷ lệ lớp 1 (%)": round(float(y_test.mean() * 100), 2),
        },
    ]
)
st.dataframe(split_dist_df, use_container_width=True, hide_index=True)

st.markdown(
    """
    - **Vai trò hai tập dữ liệu:** Tập **Training (80%)** dùng để học giá trị `median`, thực hiện 5-Fold Cross Validation và tìm siêu tham số tối ưu; tập **Testing (20%)** chỉ dùng một lần ở bước đánh giá cuối cùng.
    - **Phòng tránh Data Leakage:** Mọi tham số tiền xử lý (`SimpleImputer`) đều được đóng gói bên trong Scikit-learn `Pipeline`, đảm bảo trong Cross Validation mỗi fold chỉ học `median` từ phần huấn luyện của fold đó, tuyệt đối không dùng thông tin từ tập Test.
    """
)

# Bảo toàn nội dung kiểm chứng miền giá trị, IQR và Scaler ở expander riêng
with st.expander("🔬 Kiểm chứng bổ sung: Miền giá trị, Ngoại lệ (IQR) & Thực nghiệm chuẩn hóa (Scaler)"):
    st.markdown("**1. Kiểm tra miền giá trị vật lý/hóa học:**")
    st.dataframe(check_domain_ranges(cleaned_df), use_container_width=True, hide_index=True)

    st.markdown("**2. Thống kê ngoại lệ theo phương pháp 1.5 × IQR (không xóa ngoại lệ máy móc):**")
    st.dataframe(compute_iqr_outliers(cleaned_df), use_container_width=True, hide_index=True)

    st.markdown("**3. Thực nghiệm kiểm chứng chuẩn hóa dữ liệu (Không chuẩn hóa vs StandardScaler vs MinMaxScaler — 5-Fold CV trên Train, `max_depth=7, min_samples_leaf=5`):**")
    artifacts = get_training_artifacts()
    scaling_df = artifacts.get("scaling_comparison_df")
    if scaling_df is None:
        scaling_df = run_scaling_comparison_experiment(X_train, y_train)
    st.dataframe(scaling_df, use_container_width=True, hide_index=True)
    st.caption(
        "Kết luận: Cả 3 phương pháp cho kết quả CV giống hệt nhau (Accuracy = 0.6248, F1 = 0.3308), chứng minh Decision Tree không bắt buộc chuẩn hóa dữ liệu."
    )
