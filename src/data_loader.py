"""
Module tải, kiểm tra cấu trúc và xuất dữ liệu cho dự án Water Potability Prediction.
"""

from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    CLEANED_DATA_PATH,
    FEATURE_COLUMNS,
    POTABILITY_LABELS,
    RAW_DATA_PATH,
    TARGET_COLUMN,
)


def load_dataset(file_path: Path) -> pd.DataFrame:
    """Đọc tập dữ liệu CSV và kiểm tra tính hợp lệ của các cột bắt buộc."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu: {path}")

    df = pd.read_csv(path, encoding="utf-8-sig")
    if df.empty:
        raise ValueError(f"Tệp dữ liệu rỗng: {path}")

    expected_cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_cols = [col for col in expected_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Tệp dữ liệu thiếu các cột bắt buộc: {', '.join(missing_cols)}"
        )

    return df


def load_raw_data(file_path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Đọc dữ liệu gốc (raw) để phục vụ đối chiếu và báo cáo."""
    return load_dataset(file_path)


def load_cleaned_data(file_path: Path = CLEANED_DATA_PATH) -> pd.DataFrame:
    """Đọc dữ liệu đã làm sạch ban đầu làm đầu vào chính cho mô hình."""
    return load_dataset(file_path)


def get_dataset_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Tính toán các thông số tổng quan của tập dữ liệu."""
    n_rows, n_cols = df.shape
    missing_counts = df.isna().sum()
    missing_pct = (missing_counts / n_rows * 100.0) if n_rows > 0 else missing_counts

    missing_df = pd.DataFrame(
        {
            "Thuộc tính": missing_counts.index,
            "Kiểu dữ liệu": [str(dtype) for dtype in df.dtypes.values],
            "Số lượng thiếu": missing_counts.values.astype(int),
            "Tỷ lệ thiếu (%)": missing_pct.round(2).values,
            "Giá trị hợp lệ": (n_rows - missing_counts.values).astype(int),
        }
    )

    duplicate_count = int(df.duplicated().sum())
    total_missing = int(missing_counts.sum())
    total_cells = n_rows * n_cols
    total_missing_pct = round((total_missing / total_cells * 100.0), 2) if total_cells else 0.0

    target_counts = df[TARGET_COLUMN].value_counts().sort_index()
    potability_rows = []
    for label_val in [0, 1]:
        cnt = int(target_counts.get(label_val, 0))
        pct = round((cnt / n_rows * 100.0), 2) if n_rows > 0 else 0.0
        potability_rows.append(
            {
                "Nhãn": label_val,
                "Mô tả": POTABILITY_LABELS.get(label_val, str(label_val)),
                "Số lượng": cnt,
                "Tỷ lệ (%)": pct,
            }
        )
    potability_df = pd.DataFrame(potability_rows)

    return {
        "n_rows": int(n_rows),
        "n_cols": int(n_cols),
        "n_features": len(FEATURE_COLUMNS),
        "total_missing": total_missing,
        "total_missing_pct": total_missing_pct,
        "duplicate_count": duplicate_count,
        "missing_df": missing_df,
        "potability_df": potability_df,
    }


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Chuyển DataFrame thành bytes CSV chuẩn UTF-8 (có BOM) để tải xuống tiếng Việt."""
    return df.to_csv(index=False).encode("utf-8-sig")


def save_dataframe_csv(df: pd.DataFrame, output_path: Path) -> Path:
    """Lưu DataFrame ra tệp CSV chuẩn UTF-8."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path
