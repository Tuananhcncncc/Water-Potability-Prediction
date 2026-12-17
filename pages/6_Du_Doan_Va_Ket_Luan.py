"""
Trang 6. Dự đoán chất lượng nước & Kết luận —
A. Dự đoán mẫu mới bằng Pipeline đã huấn luyện · B. Kết luận ngắn gọn.
"""

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FEATURE_COLUMNS, FEATURE_METADATA, MODEL_ARTIFACT_PATH, TRAINING_RESULTS_PATH
from src.data_loader import dataframe_to_csv_bytes
from src.prediction import (
    ACADEMIC_DISCLAIMER,
    build_prediction_export_df,
    predict_water_potability,
)
from src.preprocessing import split_train_test
from src.ui_utils import get_cleaned_data, get_model_pipeline, get_training_artifacts, render_page_header

render_page_header(
    "6. Dự đoán chất lượng nước & Kết luận",
    "Sử dụng Pipeline DecisionTreeClassifier đã huấn luyện để dự đoán mẫu mới và tổng kết đề tài",
)

if not (MODEL_ARTIFACT_PATH.exists() and TRAINING_RESULTS_PATH.exists()):
    st.error("Chưa có tệp mô hình đã huấn luyện. Vui lòng chạy `python -m scripts.train_pipeline`.")
    st.stop()

pipeline = get_model_pipeline()
artifacts = get_training_artifacts()
test_eval = artifacts["test_evaluation"]
cleaned_df = get_cleaned_data()

# ------------------------------------------------------------------
# A. DỰ ĐOÁN CHẤT LƯỢNG NƯỚC (GIỮ NGUYÊN CHỨC NĂNG HIỆN CÓ)
# ------------------------------------------------------------------
st.subheader("A. Dự đoán chất lượng nước")

if "prediction_history" not in st.session_state:
    st.session_state["prediction_history"] = []

for col in FEATURE_COLUMNS:
    state_key = f"input_{col}"
    if state_key not in st.session_state:
        st.session_state[state_key] = float(FEATURE_METADATA[col]["default_input"])

# Chọn nhanh mẫu thực tế từ tập Test (TN / TP) hoặc đặt lại mặc định
_, X_test, _, y_test = split_train_test(cleaned_df)
y_test_pred = pipeline.predict(X_test)
tn_candidates = X_test.loc[(y_test == 0) & (y_test_pred == 0)].dropna()
tp_candidates = X_test.loc[(y_test == 1) & (y_test_pred == 1)].dropna()
sample_0_row = tn_candidates.iloc[0] if not tn_candidates.empty else X_test.loc[y_test == 0].dropna().iloc[0]
sample_1_row = tp_candidates.iloc[0] if not tp_candidates.empty else X_test.loc[y_test == 1].dropna().iloc[0]

btn_col1, btn_col2, btn_col3 = st.columns(3)
with btn_col1:
    if st.button("📌 Mẫu thực tế: Not Potable (Nhãn 0)", use_container_width=True):
        for col in FEATURE_COLUMNS:
            st.session_state[f"input_{col}"] = round(float(sample_0_row[col]), 3)
        st.rerun()
with btn_col2:
    if st.button("📌 Mẫu thực tế: Potable (Nhãn 1)", use_container_width=True):
        for col in FEATURE_COLUMNS:
            st.session_state[f"input_{col}"] = round(float(sample_1_row[col]), 3)
        st.rerun()
with btn_col3:
    if st.button("🔄 Đặt lại giá trị mặc định", use_container_width=True):
        for col in FEATURE_COLUMNS:
            st.session_state[f"input_{col}"] = float(FEATURE_METADATA[col]["default_input"])
        st.rerun()

with st.form("prediction_form"):
    cols_grid = st.columns(3)
    user_inputs = {}
    for idx, col in enumerate(FEATURE_COLUMNS):
        meta = FEATURE_METADATA[col]
        with cols_grid[idx % 3]:
            user_inputs[col] = st.number_input(
                label=f"{meta['label']} ({meta['unit']})",
                min_value=0.0,
                max_value=14.0 if col == "ph" else 1000000.0,
                step=0.1 if col in ("ph", "Chloramines", "Organic_carbon", "Turbidity") else 1.0,
                format="%.3f",
                key=f"input_{col}",
                help=f"{meta['description']} {meta['reference_note']}",
            )

    submitted = st.form_submit_button("🔍 Dự đoán (Predict)", type="primary", use_container_width=True)

if submitted:
    try:
        result = predict_water_potability(pipeline, user_inputs)
        st.session_state["last_prediction_result"] = result
        st.session_state["prediction_history"].append(build_prediction_export_df(result))
    except ValueError as err:
        st.error(str(err))

if "last_prediction_result" in st.session_state:
    res = st.session_state["last_prediction_result"]
    st.markdown("---")

    for warn_msg in res["warnings"]:
        st.warning(warn_msg)

    res_col1, res_col2 = st.columns([1.15, 1.0])
    with res_col1:
        if res["predicted_class"] == 1:
            st.success(f"**Kết quả: Potable (1) — {res['predicted_label']}**")
        else:
            st.error(f"**Kết quả: Not Potable (0) — {res['predicted_label']}**")
        st.markdown(res["explanation"])

    with res_col2:
        p0 = res["prob_non_potable"]
        p1 = res["prob_potable"]
        st.markdown(f"- Xác suất **Not Potable (0)**: `{p0:.2%}`")
        st.progress(min(max(p0, 0.0), 1.0))
        st.markdown(f"- Xác suất **Potable (1)**: `{p1:.2%}`")
        st.progress(min(max(p1, 0.0), 1.0))

    with st.expander("🌳 Đường đi quyết định trên cây (Decision Path)", expanded=False):
        for step_idx, step_text in enumerate(res["decision_path"], start=1):
            st.markdown(f"{step_idx}. {step_text}")

    st.markdown(
        f'<div class="disclaimer-box">⚠️ {ACADEMIC_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )

if st.session_state["prediction_history"]:
    st.markdown("---")
    history_df = pd.concat(st.session_state["prediction_history"], ignore_index=True)
    h_left, h_right = st.columns([3.0, 1.2], vertical_alignment="center")
    with h_left:
        st.markdown(f"**Lịch sử dự đoán trong phiên ({len(history_df)} mẫu):**")
    with h_right:
        st.download_button(
            label="📥 Xuất lịch sử dự đoán (CSV)",
            data=dataframe_to_csv_bytes(history_df),
            file_name="water_potability_prediction_history.csv",
            mime="text/csv",
            use_container_width=True,
        )
    st.dataframe(history_df, use_container_width=True, hide_index=True)

st.markdown("---")

# ------------------------------------------------------------------
# B. KẾT LUẬN NGẮN GỌN
# ------------------------------------------------------------------
st.subheader("B. Kết luận")
cm = test_eval["confusion_matrix"]
fp, fn = int(cm[0, 1]), int(cm[1, 0])

st.markdown(
    f"""
    1. **Kết quả đạt được:** Đã xây dựng và đánh giá hoàn chỉnh mô hình phân loại chất lượng nước `DecisionTreeClassifier` theo quy trình chuẩn chống Data Leakage (`Pipeline` + `SimpleImputer(median)` fit trên Train, `80:20` stratified split) cùng ứng dụng Streamlit minh họa trực tiếp.
    2. **Kết quả nổi bật:** Thực nghiệm 1 chứng minh `Median Imputation` tốt hơn `Mean Imputation` (`CV F1 = 0.5015` vs `0.4821`); mô hình tối ưu từ `GridSearchCV` (`384` tổ hợp) đạt trên tập Test độc lập (`656` mẫu): **Accuracy = {test_eval['accuracy']:.4f}**, **Precision = {test_eval['precision']:.4f}**, **Recall (Potable) = {test_eval['recall']:.4f}**, **F1-score = {test_eval['f1_score']:.4f}**, **ROC-AUC = {test_eval['roc_auc']:.4f}**.
    3. **Hạn chế:** Với bộ dữ liệu có độ chồng lấn lớn giữa hai lớp, một cây quyết định đơn lẻ (`độ sâu = {artifacts['tree_depth']}`) vẫn còn nhầm lẫn (`FP = {fp}`, `FN = {fn}`) và dễ nhạy cảm với nhiễu hơn mô hình kết hợp.
    4. **Hướng phát triển:** Mở rộng thử nghiệm các thuật toán ensemble dựa trên cây quyết định (`RandomForest`, `GradientBoosting`, `XGBoost`) và bổ sung kỹ thuật tạo đặc trưng hoặc điều chỉnh ngưỡng quyết định để giảm tỷ lệ `FP`/`FN`.
    """
)
