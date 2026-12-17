"""
Module đánh giá mô hình trên tập Kiểm thử (Testing set) độc lập.
Tính các chỉ số bắt buộc: Accuracy, Precision, Recall, F1-score, Confusion Matrix, ROC Curve, AUC.
"""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline


def evaluate_model_on_test(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Đánh giá hiệu năng mô hình trên tập Test độc lập."""
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    auc = float(roc_auc_score(y_test, y_prob))
    cm = confusion_matrix(y_test, y_pred)
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)

    report_dict = classification_report(
        y_test,
        y_pred,
        target_names=["Không uống được (0)", "Uống được (1)"],
        output_dict=True,
        zero_division=0,
    )
    report_df = pd.DataFrame(report_dict).T.round(4)

    metrics_table = pd.DataFrame(
        [
            {"Chỉ số": "Accuracy", "Giá trị": round(acc, 4), "Phần trăm (%)": round(acc * 100, 2)},
            {"Chỉ số": "Precision (Lớp 1)", "Giá trị": round(prec, 4), "Phần trăm (%)": round(prec * 100, 2)},
            {"Chỉ số": "Recall (Lớp 1)", "Giá trị": round(rec, 4), "Phần trăm (%)": round(rec * 100, 2)},
            {"Chỉ số": "F1-score (Lớp 1)", "Giá trị": round(f1, 4), "Phần trăm (%)": round(f1 * 100, 2)},
            {"Chỉ số": "ROC-AUC", "Giá trị": round(auc, 4), "Phần trăm (%)": round(auc * 100, 2)},
        ]
    )

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(auc, 4),
        "confusion_matrix": cm,
        "fpr": fpr,
        "tpr": tpr,
        "thresholds": thresholds,
        "classification_report_df": report_df,
        "metrics_table": metrics_table,
        "n_test_samples": int(len(y_test)),
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


def build_cv_vs_test_comparison(
    best_cv_metrics: dict[str, float],
    test_eval: dict[str, Any],
) -> pd.DataFrame:
    """Tạo bảng đối chiếu kết quả Cross-Validation (Training) và tập Test."""
    rows = [
        {
            "Chỉ số": "Accuracy",
            "CV Mean (Training)": best_cv_metrics["cv_accuracy_mean"],
            "CV Std": best_cv_metrics["cv_accuracy_std"],
            "Test Set": test_eval["accuracy"],
            "Chênh lệch (Test - CV)": round(test_eval["accuracy"] - best_cv_metrics["cv_accuracy_mean"], 4),
        },
        {
            "Chỉ số": "Precision",
            "CV Mean (Training)": best_cv_metrics["cv_precision_mean"],
            "CV Std": best_cv_metrics["cv_precision_std"],
            "Test Set": test_eval["precision"],
            "Chênh lệch (Test - CV)": round(test_eval["precision"] - best_cv_metrics["cv_precision_mean"], 4),
        },
        {
            "Chỉ số": "Recall",
            "CV Mean (Training)": best_cv_metrics["cv_recall_mean"],
            "CV Std": best_cv_metrics["cv_recall_std"],
            "Test Set": test_eval["recall"],
            "Chênh lệch (Test - CV)": round(test_eval["recall"] - best_cv_metrics["cv_recall_mean"], 4),
        },
        {
            "Chỉ số": "F1-score",
            "CV Mean (Training)": best_cv_metrics["cv_f1_mean"],
            "CV Std": best_cv_metrics["cv_f1_std"],
            "Test Set": test_eval["f1_score"],
            "Chênh lệch (Test - CV)": round(test_eval["f1_score"] - best_cv_metrics["cv_f1_mean"], 4),
        },
        {
            "Chỉ số": "ROC-AUC",
            "CV Mean (Training)": best_cv_metrics["cv_roc_auc_mean"],
            "CV Std": best_cv_metrics["cv_roc_auc_std"],
            "Test Set": test_eval["roc_auc"],
            "Chênh lệch (Test - CV)": round(test_eval["roc_auc"] - best_cv_metrics["cv_roc_auc_mean"], 4),
        },
    ]
    return pd.DataFrame(rows)


def plot_confusion_matrix_figure(cm: np.ndarray) -> plt.Figure:
    """Vẽ Confusion Matrix kèm số lượng và tỷ lệ phần trăm từng ô."""
    total = int(cm.sum())
    annotations = np.empty_like(cm, dtype=object)
    cell_names = [["TN", "FP"], ["FN", "TP"]]

    for i in range(2):
        for j in range(2):
            cnt = int(cm[i, j])
            pct = (cnt / total * 100.0) if total > 0 else 0.0
            annotations[i, j] = f"{cell_names[i][j]}\n{cnt:,}\n({pct:.1f}%)"

    fig, ax = plt.subplots(figsize=(6.2, 5))
    sns.heatmap(
        cm,
        annot=annotations,
        fmt="",
        cmap="Blues",
        cbar=True,
        square=True,
        linewidths=1,
        linecolor="white",
        xticklabels=["Dự đoán: 0 (Không uống được)", "Dự đoán: 1 (Uống được)"],
        yticklabels=["Thực tế: 0 (Không uống được)", "Thực tế: 1 (Uống được)"],
        ax=ax,
    )
    ax.set_title("Ma trận nhầm lẫn (Confusion Matrix) trên tập Test", fontsize=11.5, fontweight="bold", pad=12)
    ax.set_xlabel("Nhãn dự đoán", fontsize=10)
    ax.set_ylabel("Nhãn thực tế", fontsize=10)
    fig.tight_layout()
    return fig


def plot_roc_curve_figure(
    fpr: np.ndarray,
    tpr: np.ndarray,
    roc_auc: float,
) -> plt.Figure:
    """Vẽ đường cong ROC và hiển thị giá trị AUC."""
    fig, ax = plt.subplots(figsize=(6.2, 5))
    ax.plot(
        fpr,
        tpr,
        color="#2E6F95",
        linewidth=2.2,
        label=f"Decision Tree (AUC = {roc_auc:.4f})",
    )
    ax.plot(
        [0, 1],
        [0, 1],
        color="#888888",
        linestyle="--",
        linewidth=1.3,
        label="Ngẫu nhiên (AUC = 0.5000)",
    )
    ax.fill_between(fpr, tpr, alpha=0.12, color="#2E6F95")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=10)
    ax.set_ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=10)
    ax.set_title("Đường cong ROC (Receiver Operating Characteristic)", fontsize=11.5, fontweight="bold", pad=12)
    ax.legend(loc="lower right", fontsize=9.5)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    return fig


def plot_test_metrics_bar_figure(test_eval: dict[str, Any]) -> plt.Figure:
    """Vẽ biểu đồ cột các chỉ số đánh giá mô hình trên tập Test độc lập."""
    labels = ["Accuracy", "Precision\n(Lớp 1)", "Recall\n(Lớp 1)", "F1-score\n(Lớp 1)", "ROC-AUC"]
    values = [
        float(test_eval["accuracy"]),
        float(test_eval["precision"]),
        float(test_eval["recall"]),
        float(test_eval["f1_score"]),
        float(test_eval["roc_auc"]),
    ]
    colors = ["#0B4F8A", "#1D6FA5", "#0E9AA7", "#0284C7", "#38BDF8"]

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    bars = ax.bar(labels, values, color=colors, width=0.55, edgecolor="#0B4F8A", linewidth=0.8)
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("Giá trị chỉ số", fontsize=9.5)
    ax.set_title("Các chỉ số đánh giá trên tập Test độc lập", fontsize=11, fontweight="bold", color="#0B4F8A", pad=10)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.015,
            f"{val:.4f}\n({val * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#102A43",
        )
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig
