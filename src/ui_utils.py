"""
Các hàm tiện ích dùng chung cho giao diện Streamlit:
theme xanh dương - trắng chuẩn báo cáo học thuật, định dạng bảng và phân trang gọn.
"""

import math
from typing import Any

import pandas as pd
import streamlit as st

from src.config import FEATURE_COLUMNS, IMPUTATION_COMPARISON_PATH, MODEL_ARTIFACT_PATH, TARGET_COLUMN, TRAINING_RESULTS_PATH
from src.data_loader import load_cleaned_data, load_raw_data
from src.model_training import load_imputation_comparison, load_model_pipeline, load_training_artifacts


def apply_custom_css() -> None:
    """Áp dụng giao diện xanh dương - xanh nước biển - trắng tinh gọn cho báo cáo đồ án."""
    st.markdown(
        """
        <style>
        .block-container,
        div[data-testid="stMainBlockContainer"] {
            padding-top: 4.5rem !important;
            padding-bottom: 2.2rem;
            max-width: 1280px;
        }
        section[data-testid="stSidebar"] {
            background-color: #F4F8FC;
            border-right: 1px solid #DCEAF7;
        }
        .report-header {
            background: linear-gradient(90deg, #F0F7FF 0%, #FFFFFF 100%);
            border-left: 4px solid #0284C7;
            border-bottom: 1px solid #DCEAF7;
            padding: 0.75rem 1.1rem;
            border-radius: 4px;
            margin-bottom: 1.1rem;
        }
        .report-title {
            font-size: 1.5rem;
            font-weight: 700;
            color: #0B4F8A;
            margin: 0;
            line-height: 1.25;
        }
        .report-meta {
            font-size: 0.88rem;
            color: #486581;
            margin-top: 0.25rem;
        }
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #D9E8F6;
            border-top: 3px solid #0284C7;
            border-radius: 6px;
            padding: 12px 14px;
            box-shadow: 0 1px 2px rgba(11, 79, 138, 0.04);
        }
        div[data-testid="stMetric"] label {
            color: #486581 !important;
            font-size: 0.82rem !important;
            font-weight: 600 !important;
        }
        div[data-testid="stMetricValue"] {
            color: #0B4F8A !important;
            font-size: 1.45rem !important;
            font-weight: 700 !important;
        }
        button[data-baseweb="tab"] {
            font-weight: 600;
            color: #334E68;
            padding: 0.45rem 0.9rem;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #0B4F8A;
            border-bottom-color: #0284C7 !important;
        }
        .note-box {
            background-color: #F0F7FF;
            border-left: 3px solid #0284C7;
            padding: 9px 14px;
            border-radius: 4px;
            color: #102A43;
            font-size: 0.9rem;
            margin: 6px 0 12px 0;
        }
        .disclaimer-box {
            background-color: #FFFBEB;
            border-left: 3px solid #D97706;
            padding: 9px 14px;
            border-radius: 4px;
            color: #78350F;
            font-size: 0.9rem;
            margin-top: 10px;
        }
        .sidebar-card {
            background-color: #FFFFFF;
            border: 1px solid #D9E8F6;
            border-left: 3px solid #0284C7;
            border-radius: 6px;
            padding: 10px 12px;
            font-size: 0.84rem;
            color: #243B53;
            line-height: 1.5;
        }
        .status-dot {
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background-color: #0E9AA7;
            margin-right: 6px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str = "") -> None:
    """Hiển thị tiêu đề trang thống nhất, không lặp dòng."""
    meta_html = f'<div class="report-meta">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f'<div class="report-header"><div class="report-title">{title}</div>{meta_html}</div>',
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def get_raw_data() -> pd.DataFrame:
    """Đọc và cache dữ liệu gốc."""
    return load_raw_data()


@st.cache_data(show_spinner=False)
def get_cleaned_data() -> pd.DataFrame:
    """Đọc và cache dữ liệu đã làm sạch ban đầu."""
    return load_cleaned_data()


@st.cache_resource(show_spinner=False)
def get_model_pipeline():
    """Tải và cache Pipeline mô hình đã huấn luyện."""
    return load_model_pipeline(MODEL_ARTIFACT_PATH)


@st.cache_resource(show_spinner=False)
def get_training_artifacts():
    """Tải và cache toàn bộ kết quả huấn luyện và đánh giá."""
    return load_training_artifacts(TRAINING_RESULTS_PATH)


@st.cache_data(show_spinner=False)
def get_imputation_comparison() -> pd.DataFrame:
    """Tải và cache kết quả Thực nghiệm 1 (Mean vs Median Imputation)."""
    return load_imputation_comparison(IMPUTATION_COMPARISON_PATH)


def build_water_column_config(df: pd.DataFrame) -> dict[str, Any]:
    """Định dạng hiển thị số thập phân gọn cho 9 thuộc tính nước và nhãn Potability."""
    config: dict[str, Any] = {}
    for col in FEATURE_COLUMNS:
        if col in df.columns:
            fmt = "%.1f" if col == "Solids" else "%.2f"
            config[col] = st.column_config.NumberColumn(col, format=fmt)
    if TARGET_COLUMN in df.columns:
        config[TARGET_COLUMN] = st.column_config.NumberColumn(TARGET_COLUMN, format="%d")
    return config


def render_paginated_dataframe(
    df: pd.DataFrame,
    key_prefix: str,
    default_rows: int = 15,
    source_label: str = "",
    format_water_cols: bool = True,
) -> None:
    """Hiển thị bảng dữ liệu có thanh phân trang gọn gàng và dễ đọc."""
    total_rows = len(df)
    if total_rows == 0:
        st.info("Không có dòng dữ liệu phù hợp với bộ lọc hiện tại.")
        return

    page_size_options = [10, 15, 20, 50]
    default_idx = page_size_options.index(default_rows) if default_rows in page_size_options else 1

    c1, c2, c3 = st.columns([1.0, 1.0, 2.5], vertical_alignment="bottom")
    with c1:
        page_size = st.selectbox(
            "Số dòng / trang",
            options=page_size_options,
            index=default_idx,
            key=f"{key_prefix}_page_size",
        )
    total_pages = max(1, math.ceil(total_rows / int(page_size)))
    with c2:
        page_num = st.number_input(
            f"Trang (1–{total_pages})",
            min_value=1,
            max_value=total_pages,
            value=1,
            step=1,
            key=f"{key_prefix}_page_num",
        )

    start_idx = (int(page_num) - 1) * int(page_size)
    end_idx = min(start_idx + int(page_size), total_rows)
    with c3:
        prefix = f"{source_label} · " if source_label else ""
        st.caption(f"{prefix}Dòng {start_idx + 1:,}–{end_idx:,} / {total_rows:,}")

    col_cfg = build_water_column_config(df) if format_water_cols else None
    st.dataframe(
        df.iloc[start_idx:end_idx],
        use_container_width=True,
        column_config=col_cfg,
    )


def render_sidebar_status() -> None:
    """Hiển thị thẻ thông tin đồ án gọn gàng trong thanh điều hướng bên."""
    with st.sidebar:
        st.markdown("---")
        model_ready = MODEL_ARTIFACT_PATH.exists() and TRAINING_RESULTS_PATH.exists()
        status_text = (
            '<span class="status-dot"></span>Mô hình đã sẵn sàng'
            if model_ready
            else "Chưa có file mô hình"
        )
        st.markdown(
            f"""
            <div class="sidebar-card">
                <strong>Water Potability Prediction</strong><br/>
                Môn: Kho dữ liệu & Khai phá dữ liệu<br/>
                Thuật toán: <code>DecisionTreeClassifier</code><br/>
                Tối ưu: <code>GridSearchCV</code> (5-Fold CV)<br/>
                Dữ liệu: 3,276 mẫu × 9 thuộc tính<br/>
                <div style="margin-top:6px; font-weight:600; color:#0B4F8A;">{status_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
