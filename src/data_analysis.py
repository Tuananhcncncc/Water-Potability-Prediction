"""
Module phân tích khám phá dữ liệu (EDA) và trực quan hóa bằng Matplotlib/Seaborn.
"""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FEATURE_COLUMNS, TARGET_COLUMN

# Thiết lập style thống nhất cho biểu đồ học thuật
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["axes.edgecolor"] = "#CCCCCC"
plt.rcParams["axes.linewidth"] = 0.8


def compute_descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Tính bảng thống kê mô tả cho 9 thuộc tính đầu vào."""
    stats = df[FEATURE_COLUMNS].describe().T
    stats["missing"] = df[FEATURE_COLUMNS].isna().sum()
    stats["missing_%"] = (stats["missing"] / len(df) * 100.0).round(2)
    stats["skewness"] = df[FEATURE_COLUMNS].skew().round(3)
    stats = stats.rename(
        columns={
            "count": "Số mẫu hợp lệ",
            "mean": "Trung bình",
            "std": "Độ lệch chuẩn",
            "min": "Nhỏ nhất",
            "25%": "Q1 (25%)",
            "50%": "Trung vị (50%)",
            "75%": "Q3 (75%)",
            "max": "Lớn nhất",
            "missing": "Thiếu",
            "missing_%": "Thiếu (%)",
            "skewness": "Độ lệch (Skew)",
        }
    )
    return stats.round(3)


def compute_target_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """So sánh trung bình và trung vị từng thuộc tính theo nhãn Potability (0 vs 1)."""
    rows = []
    for col in FEATURE_COLUMNS:
        g0 = df.loc[df[TARGET_COLUMN] == 0, col].dropna()
        g1 = df.loc[df[TARGET_COLUMN] == 1, col].dropna()
        mean_0 = float(g0.mean()) if len(g0) else np.nan
        mean_1 = float(g1.mean()) if len(g1) else np.nan
        med_0 = float(g0.median()) if len(g0) else np.nan
        med_1 = float(g1.median()) if len(g1) else np.nan
        corr = float(df[[col, TARGET_COLUMN]].corr().iloc[0, 1])
        rows.append(
            {
                "Thuộc tính": col,
                "TB (Potability=0)": round(mean_0, 3),
                "TB (Potability=1)": round(mean_1, 3),
                "TV (Potability=0)": round(med_0, 3),
                "TV (Potability=1)": round(med_1, 3),
                "Tương quan với Potability": round(corr, 4),
            }
        )
    return pd.DataFrame(rows)


def extract_eda_insights(df: pd.DataFrame) -> dict[str, Any]:
    """Rút trích các nhận xét định lượng hoàn toàn từ dữ liệu thực tế."""
    n_total = len(df)
    counts = df[TARGET_COLUMN].value_counts()
    n_0 = int(counts.get(0, 0))
    n_1 = int(counts.get(1, 0))
    pct_0 = round(n_0 / n_total * 100.0, 2) if n_total else 0.0
    pct_1 = round(n_1 / n_total * 100.0, 2) if n_total else 0.0

    missing_series = df[FEATURE_COLUMNS].isna().sum()
    missing_cols = missing_series[missing_series > 0].to_dict()

    corr_with_target = (
        df[FEATURE_COLUMNS + [TARGET_COLUMN]]
        .corr()[TARGET_COLUMN]
        .drop(TARGET_COLUMN)
    )
    abs_corr = corr_with_target.abs().sort_values(ascending=False)
    top_corr_feature = str(abs_corr.index[0])
    top_corr_value = float(corr_with_target[top_corr_feature])

    corr_matrix = df[FEATURE_COLUMNS].corr()
    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    stacked = upper_tri.stack()
    max_pair = stacked.abs().idxmax()
    max_pair_corr = float(stacked[max_pair])

    return {
        "n_total": n_total,
        "n_0": n_0,
        "n_1": n_1,
        "pct_0": pct_0,
        "pct_1": pct_1,
        "missing_cols": missing_cols,
        "top_corr_feature": top_corr_feature,
        "top_corr_value": round(top_corr_value, 4),
        "max_feature_pair": max_pair,
        "max_feature_pair_corr": round(max_pair_corr, 4),
    }


def plot_potability_distribution(df: pd.DataFrame) -> plt.Figure:
    """Vẽ biểu đồ phân bố biến mục tiêu Potability (số lượng và tỷ lệ)."""
    counts = df[TARGET_COLUMN].value_counts().sort_index()
    labels = ["Không uống được (0)", "Uống được (1)"]
    values = [int(counts.get(0, 0)), int(counts.get(1, 0))]
    colors = ["#E05A47", "#2A9D8F"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    bars = axes[0].bar(labels, values, color=colors, width=0.55, edgecolor="#333333", linewidth=0.7)
    axes[0].set_title("Số lượng mẫu theo nhãn Potability", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Số mẫu")
    axes[0].set_ylim(0, max(values) * 1.18 if values else 1)
    for bar, val in zip(bars, values):
        pct = val / sum(values) * 100 if sum(values) else 0
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + max(values) * 0.02,
            f"{val:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    axes[1].pie(
        values,
        labels=labels,
        autopct="%1.1f%%",
        startangle=90,
        colors=colors,
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
        textprops={"fontsize": 9.5},
    )
    axes[1].set_title("Tỷ lệ phân bố lớp Potability", fontsize=11, fontweight="bold")

    fig.tight_layout()
    return fig


def plot_all_histograms(df: pd.DataFrame) -> plt.Figure:
    """Vẽ lưới Histogram + KDE cho tất cả 9 thuộc tính."""
    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    axes = axes.flatten()

    for idx, col in enumerate(FEATURE_COLUMNS):
        ax = axes[idx]
        series = df[col].dropna()
        sns.histplot(series, kde=True, ax=ax, color="#2E6F95", bins=30, edgecolor="white")
        ax.set_title(f"Phân phối: {col}", fontsize=10.5, fontweight="bold")
        ax.set_xlabel(col, fontsize=9)
        ax.set_ylabel("Tần suất", fontsize=9)
        ax.axvline(series.mean(), color="#D62828", linestyle="--", linewidth=1.2, label="Mean")
        ax.axvline(series.median(), color="#2A9D8F", linestyle="-", linewidth=1.2, label="Median")
        ax.legend(fontsize=8)

    fig.suptitle("Biểu đồ phân phối Histogram các thuộc tính chất lượng nước", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    return fig


def plot_all_boxplots(df: pd.DataFrame) -> plt.Figure:
    """Vẽ lưới Boxplot cho tất cả 9 thuộc tính để quan sát độ phân tán và ngoại lệ."""
    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    axes = axes.flatten()

    for idx, col in enumerate(FEATURE_COLUMNS):
        ax = axes[idx]
        sns.boxplot(x=df[col].dropna(), ax=ax, color="#5FA8D3", fliersize=3)
        ax.set_title(f"Boxplot: {col}", fontsize=10.5, fontweight="bold")
        ax.set_xlabel(col, fontsize=9)

    fig.suptitle("Biểu đồ Boxplot phát hiện ngoại lệ và độ phân tán", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    return fig


def plot_single_feature_by_potability(df: pd.DataFrame, feature: str) -> plt.Figure:
    """Vẽ so sánh phân phối (Histogram + Boxplot) của 1 thuộc tính theo nhãn Potability."""
    if feature not in FEATURE_COLUMNS:
        raise ValueError(f"Thuộc tính không hợp lệ: {feature}")

    plot_df = df[[feature, TARGET_COLUMN]].dropna().copy()
    plot_df["Nhãn"] = plot_df[TARGET_COLUMN].map({0: "Không uống được (0)", 1: "Uống được (1)"})

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))

    sns.histplot(
        data=plot_df,
        x=feature,
        hue="Nhãn",
        kde=True,
        stat="density",
        common_norm=False,
        palette={"Không uống được (0)": "#E05A47", "Uống được (1)": "#2A9D8F"},
        ax=axes[0],
        alpha=0.45,
    )
    axes[0].set_title(f"Phân phối {feature} theo Potability", fontsize=11, fontweight="bold")
    axes[0].set_xlabel(feature)
    axes[0].set_ylabel("Mật độ")

    sns.boxplot(
        data=plot_df,
        x="Nhãn",
        y=feature,
        hue="Nhãn",
        legend=False,
        palette={"Không uống được (0)": "#E05A47", "Uống được (1)": "#2A9D8F"},
        ax=axes[1],
        fliersize=3,
    )
    axes[1].set_title(f"Boxplot {feature} theo Potability", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Trạng thái Potability")
    axes[1].set_ylabel(feature)

    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df: pd.DataFrame) -> plt.Figure:
    """Vẽ bản đồ nhiệt tương quan Pearson giữa các thuộc tính và Potability."""
    corr = df[FEATURE_COLUMNS + [TARGET_COLUMN]].corr()

    fig, ax = plt.subplots(figsize=(10, 7.5))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".3f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Ma trận tương quan (Correlation Heatmap) các thuộc tính", fontsize=12.5, fontweight="bold", pad=12)
    fig.tight_layout()
    return fig
