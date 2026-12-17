"""
Điểm khởi chạy chính của ứng dụng Streamlit Water Potability Prediction.
Chạy: streamlit run app.py
"""

from pathlib import Path
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ui_utils import apply_custom_css, render_sidebar_status

st.set_page_config(
    page_title="Water Potability Prediction — Đồ án Khai phá dữ liệu",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_custom_css()

pages = [
    st.Page("pages/1_Tong_Quan.py", title="1. Tổng quan", icon="🏠", default=True),
    st.Page("pages/2_Du_Lieu_Va_Tien_Xu_Ly.py", title="2. Dữ liệu và tiền xử lý", icon="🧹"),
    st.Page("pages/3_Thuc_Nghiem_1_Imputation.py", title="3. Thực nghiệm 1: Missing Values", icon="🧪"),
    st.Page("pages/4_Thuc_Nghiem_2_GridSearchCV.py", title="4. Thực nghiệm 2: Decision Tree", icon="🌳"),
    st.Page("pages/5_Thuc_Nghiem_3_Danh_Gia.py", title="5. Thực nghiệm 3: Đánh giá mô hình", icon="📊"),
    st.Page("pages/6_Du_Doan_Va_Ket_Luan.py", title="6. Dự đoán & Kết luận", icon="🔮"),
]

pg = st.navigation(pages)
render_sidebar_status()
pg.run()
