"""
Trang 5. Thực nghiệm 3 – Đánh giá mô hình tốt nhất trên tập Test độc lập.
"""

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODEL_ARTIFACT_PATH, TRAINING_RESULTS_PATH
from src.model_evaluation import plot_confusion_matrix_figure, plot_test_metrics_bar_figure
from src.ui_utils import get_training_artifacts, render_page_header

render_page_header(
    "5. Thực nghiệm 3 – Đánh giá mô hình",
    "Đánh giá khách quan mô hình Decision Tree tốt nhất trên tập Test độc lập (656 mẫu — 20%)",
)

if not (MODEL_ARTIFACT_PATH.exists() and TRAINING_RESULTS_PATH.exists()):
    st.error("Chưa có kết quả đánh giá. Vui lòng chạy `python -m scripts.train_pipeline`.")
    st.stop()

artifacts = get_training_artifacts()
test_eval = artifacts["test_evaluation"]
cv_vs_test_df = artifacts["cv_vs_test_df"]
fi_df = artifacts["feature_importance_df"]
report_df: pd.DataFrame = test_eval["classification_report_df"]

# KPI trên tập Test độc lập
k0, k1, k2, k3, k4, k5 = st.columns(6)
k0.metric("Số mẫu Test", f"{test_eval['n_test_samples']:,}")
k1.metric("Accuracy", f"{test_eval['accuracy']:.4f}")
k2.metric("Precision (Lớp 1)", f"{test_eval['precision']:.4f}")
k3.metric("Recall (Lớp 1)", f"{test_eval['recall']:.4f}")
k4.metric("F1-score (Lớp 1)", f"{test_eval['f1_score']:.4f}")
k5.metric("ROC-AUC", f"{test_eval['roc_auc']:.4f}")

st.markdown("---")

# Confusion Matrix và Biểu đồ cột các chỉ số đánh giá
col_cm, col_bar = st.columns(2)
with col_cm:
    st.subheader("Confusion Matrix (Tập Test)")
    st.pyplot(plot_confusion_matrix_figure(test_eval["confusion_matrix"]), use_container_width=True)

with col_bar:
    st.subheader("Biểu đồ các chỉ số đánh giá")
    st.pyplot(plot_test_metrics_bar_figure(test_eval), use_container_width=True)

st.markdown("---")

# Đánh giá chi tiết cả hai lớp (Not Potable 0 và Potable 1) + Feature Importance
col_cls, col_fi = st.columns([1.15, 1.0])

with col_cls:
    st.subheader("Kết quả chi tiết theo từng lớp (0 và 1)")
    per_class_df = report_df.loc[["Không uống được (0)", "Uống được (1)"]].reset_index().rename(
        columns={
            "index": "Lớp",
            "precision": "Precision",
            "recall": "Recall",
            "f1-score": "F1-score",
            "support": "Số mẫu (Support)",
        }
    )
    per_class_df["Số mẫu (Support)"] = per_class_df["Số mẫu (Support)"].astype(int)
    st.dataframe(per_class_df, use_container_width=True, hide_index=True)

    st.markdown("**Đối chiếu Cross-Validation (Training) vs Test Set:**")
    st.dataframe(cv_vs_test_df, use_container_width=True, hide_index=True)

with col_fi:
    st.subheader("Độ quan trọng thuộc tính (Feature Importance)")
    fi_ranked = fi_df.copy()
    fi_ranked.insert(0, "Hạng", range(1, len(fi_ranked) + 1))
    st.dataframe(
        fi_ranked,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Tỷ lệ (%)": st.column_config.ProgressColumn(
                "Tỷ lệ (%)",
                format="%.2f%%",
                min_value=0.0,
                max_value=float(fi_ranked["Tỷ lệ (%)"].max()) * 1.15,
            ),
        },
    )

st.markdown("---")
st.subheader("Nhận xét ngắn gọn kết quả đánh giá")

cm = test_eval["confusion_matrix"]
tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
recall_0 = float(report_df.loc["Không uống được (0)", "recall"])

st.markdown(
    f"""
    - **Mức độ dự đoán tổng thể:** Mô hình đạt **Accuracy = {test_eval['accuracy']:.4f}** (`57.93%`) và **ROC-AUC = {test_eval['roc_auc']:.4f}** trên `{test_eval['n_test_samples']:,}` mẫu Test độc lập. Kết quả cao hơn mức đoán ngẫu nhiên (`0.50`) và phản ánh đúng độ khó của dữ liệu khi 9 thuộc tính hóa-lý có phân bố chồng lấn giữa hai lớp.
    - **Khả năng nhận diện nước uống được (Potable = 1):** Đạt **Recall = {test_eval['recall']:.4f}** (`135 / 256` mẫu thực tế uống được), **Precision = {test_eval['precision']:.4f}** và **F1-score = {test_eval['f1_score']:.4f}**; lớp **Not Potable (0)** đạt Recall `{recall_0:.4f}` (`245 / 400` mẫu).
    - **Hạn chế qua Confusion Matrix:** Vẫn còn **FP = {fp}** mẫu *Not Potable* bị dự đoán nhầm là *Potable* và **FN = {fn}** mẫu *Potable* bị bỏ sót, cho thấy một cây quyết định đơn lẻ chưa tách rạch ròi hoàn toàn biên phân loại ở các vùng giao thoa.
    """
)
