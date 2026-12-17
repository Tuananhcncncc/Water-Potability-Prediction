"""
Module tiền xử lý dữ liệu: kiểm tra thiếu, trùng lặp, ngoại lệ IQR, chia Train/Test
và xây dựng Scikit-learn ColumnTransformer/Pipeline chống Data Leakage.
"""

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.config import FEATURE_COLUMNS, RANDOM_STATE, TARGET_COLUMN, TEST_SIZE


ScalerOption = Literal["none", "standard", "minmax"]
ImputerOption = Literal["median", "mean"]


def compute_missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Thống kê số lượng và tỷ lệ giá trị thiếu cho từng cột."""
    n_rows = len(df)
    rows = []
    for col in df.columns:
        miss_cnt = int(df[col].isna().sum())
        miss_pct = round((miss_cnt / n_rows * 100.0), 2) if n_rows else 0.0
        rows.append(
            {
                "Thuộc tính": col,
                "Số lượng thiếu": miss_cnt,
                "Tỷ lệ thiếu (%)": miss_pct,
                "Số lượng hợp lệ": int(n_rows - miss_cnt),
            }
        )
    return pd.DataFrame(rows)


def check_domain_ranges(df: pd.DataFrame) -> pd.DataFrame:
    """Kiểm tra các giá trị vi phạm miền hợp lệ vật lý/hóa học (chỉ báo cáo, không xóa)."""
    rows = []
    for col in FEATURE_COLUMNS:
        series = df[col].dropna()
        neg_count = int((series < 0).sum())
        extra_note = "Hợp lệ (>= 0)"
        out_of_domain = neg_count

        if col == "ph":
            invalid_ph = int(((series < 0) | (series > 14)).sum())
            out_of_domain = invalid_ph
            extra_note = "Hợp lệ trong [0, 14]" if invalid_ph == 0 else f"Có {invalid_ph} mẫu ngoài [0, 14]"
        elif neg_count > 0:
            extra_note = f"Có {neg_count} giá trị âm"

        rows.append(
            {
                "Thuộc tính": col,
                "Giá trị nhỏ nhất": round(float(series.min()), 4) if len(series) else np.nan,
                "Giá trị lớn nhất": round(float(series.max()), 4) if len(series) else np.nan,
                "Số giá trị âm": neg_count,
                "Vi phạm miền": out_of_domain,
                "Nhận xét miền": extra_note,
            }
        )
    return pd.DataFrame(rows)


def compute_iqr_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Phát hiện giá trị ngoại lệ theo phương pháp IQR (chỉ thống kê, không xóa máy móc)."""
    rows = []
    for col in FEATURE_COLUMNS:
        values = df[col].dropna()
        if values.empty:
            continue
        q1 = float(values.quantile(0.25))
        q3 = float(values.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_mask = (values < lower) | (values > upper)
        outlier_count = int(outlier_mask.sum())
        outlier_pct = round(outlier_count / len(values) * 100.0, 2)

        rows.append(
            {
                "Thuộc tính": col,
                "Q1": round(q1, 3),
                "Q3": round(q3, 3),
                "IQR": round(iqr, 3),
                "Ngưỡng dưới": round(lower, 3),
                "Ngưỡng trên": round(upper, 3),
                "Số ngoại lệ": outlier_count,
                "Tỷ lệ ngoại lệ (%)": outlier_pct,
            }
        )
    return pd.DataFrame(rows)


def compare_raw_and_cleaned(raw_df: pd.DataFrame, cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """So sánh các chỉ số cơ bản giữa dữ liệu gốc (raw) và dữ liệu sau làm sạch ban đầu."""
    comparison = pd.DataFrame(
        {
            "Chỉ tiêu": [
                "Số dòng",
                "Số cột",
                "Tổng ô thiếu (Missing Values)",
                "Số dòng trùng lặp hoàn toàn",
                "Số dòng nhãn 0 (Không uống được)",
                "Số dòng nhãn 1 (Uống được)",
            ],
            "Dữ liệu gốc (Raw)": [
                int(raw_df.shape[0]),
                int(raw_df.shape[1]),
                int(raw_df.isna().sum().sum()),
                int(raw_df.duplicated().sum()),
                int((raw_df[TARGET_COLUMN] == 0).sum()),
                int((raw_df[TARGET_COLUMN] == 1).sum()),
            ],
            "Sau làm sạch ban đầu (Cleaned)": [
                int(cleaned_df.shape[0]),
                int(cleaned_df.shape[1]),
                int(cleaned_df.isna().sum().sum()),
                int(cleaned_df.duplicated().sum()),
                int((cleaned_df[TARGET_COLUMN] == 0).sum()),
                int((cleaned_df[TARGET_COLUMN] == 1).sum()),
            ],
        }
    )
    comparison["Thay đổi"] = (
        comparison["Sau làm sạch ban đầu (Cleaned)"] - comparison["Dữ liệu gốc (Raw)"]
    )
    return comparison


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Tách ma trận đặc trưng X (9 thuộc tính) và biến mục tiêu y (Potability)."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int).copy()
    return X, y


def split_train_test(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Chia dữ liệu Train/Test theo tỷ lệ 80/20 có phân tầng (stratify=y).
    Tập Test được tách độc lập hoàn toàn trước mọi bước fit tiền xử lý hay tối ưu mô hình.
    """
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    return X_train, X_test, y_train, y_test


def build_preprocessor(
    imputer_strategy: ImputerOption = "median",
    scaler_type: ScalerOption = "none",
) -> ColumnTransformer:
    """
    Xây dựng ColumnTransformer xử lý 9 thuộc tính số.
    - SimpleImputer: điền giá trị thiếu (chỉ fit trên tập Training).
    - Scaler (tùy chọn): StandardScaler, MinMaxScaler hoặc không chuẩn hóa.
    """
    if imputer_strategy not in ("median", "mean"):
        raise ValueError(f"imputer_strategy không hợp lệ: {imputer_strategy}")
    if scaler_type not in ("none", "standard", "minmax"):
        raise ValueError(f"scaler_type không hợp lệ: {scaler_type}")

    steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy=imputer_strategy)),
    ]

    if scaler_type == "standard":
        steps.append(("scaler", StandardScaler()))
    elif scaler_type == "minmax":
        steps.append(("scaler", MinMaxScaler()))

    numeric_pipeline = Pipeline(steps=steps)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, FEATURE_COLUMNS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def inspect_train_imputation_values(
    X_train: pd.DataFrame,
    strategy: ImputerOption = "median",
) -> pd.DataFrame:
    """
    Fit SimpleImputer chỉ trên X_train để hiển thị giá trị điền học được
    (phục vụ giải thích quy trình chống Data Leakage).
    """
    imputer = SimpleImputer(strategy=strategy)
    imputer.fit(X_train[FEATURE_COLUMNS])
    train_missing = X_train[FEATURE_COLUMNS].isna().sum()

    return pd.DataFrame(
        {
            "Thuộc tính": FEATURE_COLUMNS,
            "Số giá trị thiếu (Train)": train_missing.values.astype(int),
            f"Giá trị điền ({strategy} trên Train)": np.round(imputer.statistics_, 4),
        }
    )


def build_model_ready_preview(
    pipeline: Pipeline,
    cleaned_df: pd.DataFrame,
) -> dict[str, object]:
    """
    Sử dụng đúng preprocessor đã fit trên tập Training trong Pipeline đã huấn luyện
    để biến đổi dữ liệu phục vụ minh họa bảng Model-ready trên giao diện.

    Lưu ý: Chỉ gọi .transform() (không fit lại), không dùng bảng này để huấn luyện
    hoặc đánh giá thay thế tập Test độc lập, và không ghi đè dữ liệu gốc.
    """
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    transformed_array = preprocessor.transform(cleaned_df[FEATURE_COLUMNS])

    model_ready_df = pd.DataFrame(
        transformed_array,
        columns=FEATURE_COLUMNS,
        index=cleaned_df.index,
    )
    model_ready_df[TARGET_COLUMN] = cleaned_df[TARGET_COLUMN].astype(int)

    num_pipeline = preprocessor.named_transformers_["num"]
    imputer: SimpleImputer = num_pipeline.named_steps["imputer"]
    learned_medians = np.round(imputer.statistics_, 4)

    missing_before = cleaned_df[FEATURE_COLUMNS + [TARGET_COLUMN]].isna().sum()
    missing_after = model_ready_df[FEATURE_COLUMNS + [TARGET_COLUMN]].isna().sum()

    missing_comparison_df = pd.DataFrame(
        {
            "Thuộc tính": FEATURE_COLUMNS + [TARGET_COLUMN],
            "Thiếu trước xử lý": missing_before.values.astype(int),
            "Thiếu sau xử lý": missing_after.values.astype(int),
            "Giá trị điền (Median từ Train)": list(learned_medians) + [None],
        }
    )

    stage_summary_df = pd.DataFrame(
        {
            "Chỉ tiêu": [
                "Số dòng",
                "Số cột",
                "Tổng số giá trị thiếu",
                "Số dòng có ít nhất 1 ô thiếu",
            ],
            "Trước imputation (Cleaned)": [
                int(cleaned_df.shape[0]),
                int(cleaned_df.shape[1]),
                int(cleaned_df.isna().sum().sum()),
                int(cleaned_df.isna().any(axis=1).sum()),
            ],
            "Sau imputation (Model-ready minh họa)": [
                int(model_ready_df.shape[0]),
                int(model_ready_df.shape[1]),
                int(model_ready_df.isna().sum().sum()),
                int(model_ready_df.isna().any(axis=1).sum()),
            ],
        }
    )

    return {
        "model_ready_df": model_ready_df,
        "missing_comparison_df": missing_comparison_df,
        "stage_summary_df": stage_summary_df,
        "had_missing_mask": cleaned_df[FEATURE_COLUMNS].isna().any(axis=1),
    }
