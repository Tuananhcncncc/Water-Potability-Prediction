"""
Trang 4. Thực nghiệm 2 – Huấn luyện và tối ưu Decision Tree bằng GridSearchCV.
"""

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODEL_ARTIFACT_PATH, TRAINING_RESULTS_PATH
from src.data_loader import dataframe_to_csv_bytes
from src.model_training import DEFAULT_PARAM_GRID
from src.ui_utils import get_training_artifacts, render_page_header

render_page_header(
    "4. Thực nghiệm 2 – Huấn luyện và tối ưu Decision Tree",
    "Tối ưu siêu tham số bằng GridSearchCV · 5-Fold Stratified Cross Validation trên tập Training (2,620 mẫu)",
)

if not (MODEL_ARTIFACT_PATH.exists() and TRAINING_RESULTS_PATH.exists()):
    st.error("Chưa có kết quả huấn luyện. Vui lòng chạy `python -m scripts.train_pipeline`.")
    st.stop()

artifacts = get_training_artifacts()
best_params = artifacts["best_params"]
cv_metrics = artifacts["best_cv_metrics"]
cv_results_df = artifacts["cv_results_df"]

# ------------------------------------------------------------------
# A. CẤU HÌNH MÔ HÌNH & GRIDSEARCHCV
# ------------------------------------------------------------------
st.subheader("A. Cấu hình mô hình và không gian tìm kiếm GridSearchCV")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Thuật toán", "DecisionTreeClassifier")
k2.metric("Tổng số tổ hợp", f"{artifacts['n_candidates']} cấu hình", delta=f"{artifacts['n_candidates'] * artifacts['cv_folds']:,} lần fit (5 folds)", delta_color="off")
k3.metric("Tiêu chí chọn (refit)", artifacts["refit_metric"].upper(), delta="Tối ưu cân bằng lớp 1", delta_color="off")
k4.metric("Tiền xử lý Pipeline", f"SimpleImputer({artifacts['imputer_strategy']})", delta="Không dùng Scaler", delta_color="off")

grid_rows = [
    {"Tham số": k.replace("classifier__", ""), "Phạm vi tìm kiếm trong GridSearchCV": str(v), "Số giá trị": len(v)}
    for k, v in DEFAULT_PARAM_GRID.items()
]
st.dataframe(pd.DataFrame(grid_rows), use_container_width=True, hide_index=True)

st.markdown("---")

# ------------------------------------------------------------------
# B. KẾT QUẢ TỐI ƯU
# ------------------------------------------------------------------
st.subheader("B. Kết quả tối ưu trên tập Training")

col_b1, col_b2 = st.columns([0.95, 1.35])
with col_b1:
    st.markdown("**Tham số tốt nhất & Cấu trúc cây:**")
    param_rows = [{"Siêu tham số": k, "Giá trị tốt nhất": str(v)} for k, v in best_params.items()]
    param_rows.append({"Siêu tham số": "Độ sâu thực tế (tree_depth)", "Giá trị tốt nhất": str(artifacts["tree_depth"])})
    param_rows.append({"Siêu tham số": "Số nút lá (n_leaves)", "Giá trị tốt nhất": str(artifacts["tree_n_leaves"])})
    st.dataframe(pd.DataFrame(param_rows), use_container_width=True, hide_index=True)

with col_b2:
    st.markdown(f"**Điểm Cross Validation tốt nhất ({artifacts['cv_folds']}-Fold trên Training):**")
    cv_table = pd.DataFrame(
        [
            {"Chỉ số": "Accuracy", "CV Mean": cv_metrics["cv_accuracy_mean"], "CV Std (±)": cv_metrics["cv_accuracy_std"]},
            {"Chỉ số": "Precision (Lớp 1)", "CV Mean": cv_metrics["cv_precision_mean"], "CV Std (±)": cv_metrics["cv_precision_std"]},
            {"Chỉ số": "Recall (Lớp 1)", "CV Mean": cv_metrics["cv_recall_mean"], "CV Std (±)": cv_metrics["cv_recall_std"]},
            {"Chỉ số": "F1-score (Lớp 1) [Refit]", "CV Mean": cv_metrics["cv_f1_mean"], "CV Std (±)": cv_metrics["cv_f1_std"]},
            {"Chỉ số": "ROC-AUC", "CV Mean": cv_metrics["cv_roc_auc_mean"], "CV Std (±)": cv_metrics["cv_roc_auc_std"]},
        ]
    )
    st.dataframe(cv_table, use_container_width=True, hide_index=True)

hdr_t1, hdr_t2 = st.columns([3.0, 1.2], vertical_alignment="center")
with hdr_t1:
    st.markdown("**Bảng Top 5 cấu hình tốt nhất từ GridSearchCV:**")
with hdr_t2:
    st.download_button(
        label="📥 Tải toàn bộ GridSearchCV (CSV)",
        data=dataframe_to_csv_bytes(cv_results_df),
        file_name="gridsearch_cv_results.csv",
        mime="text/csv",
        use_container_width=True,
    )

top5_cols = [
    "Rank",
    "criterion",
    "max_depth",
    "min_samples_split",
    "min_samples_leaf",
    "class_weight",
    "CV_Accuracy",
    "CV_Precision",
    "CV_Recall",
    "CV_F1",
    "CV_ROC_AUC",
]
st.dataframe(cv_results_df[top5_cols].head(5), use_container_width=True, hide_index=True)

st.markdown("---")

# ------------------------------------------------------------------
# C. NHẬN XÉT & CÔNG THỨC (EXPANDER)
# ------------------------------------------------------------------
st.subheader("C. Nhận xét kết quả tối ưu")
st.markdown(
    f"""
    - **Vai trò của `refit='f1'` và `class_weight='balanced'`:** Do tập dữ liệu mất cân bằng (`60.99%` lớp 0 vs `39.01%` lớp 1), việc cân bằng trọng số lớp giúp mô hình không bỏ qua nhóm nước uống được, đưa CV Recall lên `{cv_metrics['cv_recall_mean']:.4f}` và CV F1 đạt `{cv_metrics['cv_f1_mean']:.4f}`.
    - **Ảnh hưởng của `min_samples_split=20` và `min_samples_leaf=2`:** Mặc dù `max_depth=None` cho phép cây mở rộng (`tree_depth={artifacts['tree_depth']}`), ràng buộc tối thiểu 20 mẫu mới tách nút giúp hạn chế việc chia nhánh quá vụn trên các vùng nhiễu.
    - **Tiêu chí phân chia `criterion='entropy'`:** Đạt kết quả tốt nhất (`CV ROC-AUC = {cv_metrics['cv_roc_auc_mean']:.4f}`), nhỉnh hơn nhẹ so với cấu hình `gini` đứng hạng 2 (`CV F1 = 0.5348`).
    """
)

with st.expander("📘 Tham khảo công thức Gini Impurity & Entropy (Lý thuyết Decision Tree)"):
    st.markdown(
        """
        Tại mỗi nút $D$ có $C$ lớp và tỷ lệ mẫu lớp $k$ là $p_k$, `DecisionTreeClassifier` chọn phép chia làm giảm độ hỗn tạp nhiều nhất:
        - **Gini Impurity:** $Gini(D) = 1 - \\sum_{k=1}^{C} p_k^2$
        - **Entropy:** $Entropy(D) = - \\sum_{k=1}^{C} p_k \\log_2(p_k)$
        """
    )
