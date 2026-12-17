"""
Module huấn luyện và tối ưu mô hình DecisionTreeClassifier bằng GridSearchCV.
Bao gồm thực nghiệm so sánh có/không chuẩn hóa dữ liệu và trực quan hóa cây quyết định.
"""

from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

from src.config import (
    CV_FOLDS,
    FEATURE_COLUMNS,
    IMPUTATION_COMPARISON_PATH,
    MODEL_ARTIFACT_PATH,
    RANDOM_STATE,
    TRAINING_RESULTS_PATH,
    ensure_directories,
)
from src.preprocessing import ImputerOption, ScalerOption, build_preprocessor


DEFAULT_PARAM_GRID = {
    "classifier__criterion": ["gini", "entropy"],
    "classifier__max_depth": [3, 5, 7, 10, 15, None],
    "classifier__min_samples_split": [2, 5, 10, 20],
    "classifier__min_samples_leaf": [1, 2, 5, 10],
    "classifier__class_weight": [None, "balanced"],
}


def build_model_pipeline(
    imputer_strategy: ImputerOption = "median",
    scaler_type: ScalerOption = "none",
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Tạo Pipeline hoàn chỉnh: Tiền xử lý (fit trên Train) -> DecisionTreeClassifier."""
    preprocessor = build_preprocessor(
        imputer_strategy=imputer_strategy,
        scaler_type=scaler_type,
    )
    classifier = DecisionTreeClassifier(random_state=random_state)
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def run_scaling_comparison_experiment(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    imputer_strategy: ImputerOption = "median",
    cv_folds: int = CV_FOLDS,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """
    Thực nghiệm học thuật trên tập Training (5-fold CV):
    So sánh DecisionTreeClassifier khi Không chuẩn hóa vs StandardScaler vs MinMaxScaler.
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    configs: list[tuple[str, ScalerOption]] = [
        ("Không chuẩn hóa (Raw + SimpleImputer)", "none"),
        ("StandardScaler (Z-score)", "standard"),
        ("MinMaxScaler ([0, 1])", "minmax"),
    ]

    rows = []
    for label, scaler_opt in configs:
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(imputer_strategy=imputer_strategy, scaler_type=scaler_opt)),
                ("classifier", DecisionTreeClassifier(max_depth=7, min_samples_leaf=5, random_state=random_state)),
            ]
        )
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        rows.append(
            {
                "Phương pháp tiền xử lý": label,
                "CV Accuracy": round(float(np.mean(scores["test_accuracy"])), 4),
                "CV Precision": round(float(np.mean(scores["test_precision"])), 4),
                "CV Recall": round(float(np.mean(scores["test_recall"])), 4),
                "CV F1-score": round(float(np.mean(scores["test_f1"])), 4),
                "CV ROC-AUC": round(float(np.mean(scores["test_roc_auc"])), 4),
            }
        )

    return pd.DataFrame(rows)


def run_imputation_comparison_experiment(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: int = CV_FOLDS,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """
    Thực nghiệm 1 trên tập Training (5-fold Stratified CV):
    So sánh Mean Imputation và Median Imputation trong Pipeline với cùng cấu hình DecisionTreeClassifier.
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
    }

    configs: list[tuple[str, ImputerOption]] = [
        ("Mean Imputation (SimpleImputer mean)", "mean"),
        ("Median Imputation (SimpleImputer median)", "median"),
    ]

    rows = []
    for label, strategy in configs:
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(imputer_strategy=strategy, scaler_type="none")),
                ("classifier", DecisionTreeClassifier(random_state=random_state)),
            ]
        )
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        rows.append(
            {
                "Phương pháp xử lý thiếu": label,
                "Strategy": strategy,
                "CV Accuracy": round(float(np.mean(scores["test_accuracy"])), 4),
                "Std Accuracy": round(float(np.std(scores["test_accuracy"])), 4),
                "CV Precision": round(float(np.mean(scores["test_precision"])), 4),
                "Std Precision": round(float(np.std(scores["test_precision"])), 4),
                "CV Recall": round(float(np.mean(scores["test_recall"])), 4),
                "Std Recall": round(float(np.std(scores["test_recall"])), 4),
                "CV F1-score": round(float(np.mean(scores["test_f1"])), 4),
                "Std F1-score": round(float(np.std(scores["test_f1"])), 4),
            }
        )

    return pd.DataFrame(rows)


def plot_imputation_comparison_figure(comparison_df: pd.DataFrame) -> plt.Figure:
    """Vẽ biểu đồ cột nhóm so sánh Accuracy, Precision, Recall và F1-score giữa Mean và Median."""
    metrics = ["CV Accuracy", "CV Precision", "CV Recall", "CV F1-score"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-score"]

    mean_row = comparison_df.loc[comparison_df["Strategy"] == "mean"].iloc[0]
    median_row = comparison_df.loc[comparison_df["Strategy"] == "median"].iloc[0]

    mean_vals = [float(mean_row[m]) for m in metrics]
    median_vals = [float(median_row[m]) for m in metrics]

    x = np.arange(len(metric_labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    bars_mean = ax.bar(x - width / 2, mean_vals, width, label="Mean Imputation", color="#627D98", edgecolor="#334E68")
    bars_med = ax.bar(x + width / 2, median_vals, width, label="Median Imputation", color="#0284C7", edgecolor="#0B4F8A")

    for bars in (bars_mean, bars_med):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.012,
                f"{h:.4f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#102A43",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10, fontweight="bold")
    ax.set_ylim(0, max(mean_vals + median_vals) * 1.22)
    ax.set_ylabel("Điểm 5-Fold Cross-Validation", fontsize=9.5)
    ax.set_title("So sánh hiệu năng Mean Imputation vs Median Imputation (Decision Tree)", fontsize=11, fontweight="bold", color="#0B4F8A")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def save_imputation_comparison(
    comparison_df: pd.DataFrame,
    output_path: Path = IMPUTATION_COMPARISON_PATH,
) -> Path:
    """Lưu bảng kết quả Thực nghiệm 1 (Mean vs Median) bằng Joblib."""
    ensure_directories()
    joblib.dump(comparison_df, output_path)
    return Path(output_path)


def load_imputation_comparison(
    input_path: Path = IMPUTATION_COMPARISON_PATH,
) -> pd.DataFrame:
    """Tải kết quả Thực nghiệm 1 (Mean vs Median) đã lưu."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp kết quả Thực nghiệm 1: {path}")
    return joblib.load(path)


def train_decision_tree_grid_search(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    imputer_strategy: ImputerOption = "median",
    scaler_type: ScalerOption = "none",
    param_grid: dict[str, list[Any]] | None = None,
    cv_folds: int = CV_FOLDS,
    refit_metric: str = "f1",
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """
    Huấn luyện và tối ưu siêu tham số DecisionTreeClassifier bằng GridSearchCV
    trên tập Training (tuyệt đối không sử dụng tập Test).
    """
    pipeline = build_model_pipeline(
        imputer_strategy=imputer_strategy,
        scaler_type=scaler_type,
        random_state=random_state,
    )
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    grid = param_grid if param_grid is not None else DEFAULT_PARAM_GRID

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=grid,
        scoring=scoring,
        refit=refit_metric,
        cv=cv,
        n_jobs=-1,
        return_train_score=True,
    )
    search.fit(X_train, y_train)

    best_pipeline: Pipeline = search.best_estimator_
    best_tree: DecisionTreeClassifier = best_pipeline.named_steps["classifier"]
    best_idx = int(search.best_index_)
    cv_res = search.cv_results_

    best_cv_metrics = {
        "cv_accuracy_mean": round(float(cv_res["mean_test_accuracy"][best_idx]), 4),
        "cv_accuracy_std": round(float(cv_res["std_test_accuracy"][best_idx]), 4),
        "cv_precision_mean": round(float(cv_res["mean_test_precision"][best_idx]), 4),
        "cv_precision_std": round(float(cv_res["std_test_precision"][best_idx]), 4),
        "cv_recall_mean": round(float(cv_res["mean_test_recall"][best_idx]), 4),
        "cv_recall_std": round(float(cv_res["std_test_recall"][best_idx]), 4),
        "cv_f1_mean": round(float(cv_res["mean_test_f1"][best_idx]), 4),
        "cv_f1_std": round(float(cv_res["std_test_f1"][best_idx]), 4),
        "cv_roc_auc_mean": round(float(cv_res["mean_test_roc_auc"][best_idx]), 4),
        "cv_roc_auc_std": round(float(cv_res["std_test_roc_auc"][best_idx]), 4),
    }

    # Tổng hợp bảng kết quả GridSearchCV
    results_df = pd.DataFrame(
        {
            "criterion": cv_res["param_classifier__criterion"],
            "max_depth": [str(v) for v in cv_res["param_classifier__max_depth"]],
            "min_samples_split": cv_res["param_classifier__min_samples_split"],
            "min_samples_leaf": cv_res["param_classifier__min_samples_leaf"],
            "class_weight": [str(v) for v in cv_res["param_classifier__class_weight"]],
            "CV_Accuracy": np.round(cv_res["mean_test_accuracy"], 4),
            "CV_Precision": np.round(cv_res["mean_test_precision"], 4),
            "CV_Recall": np.round(cv_res["mean_test_recall"], 4),
            "CV_F1": np.round(cv_res["mean_test_f1"], 4),
            "CV_ROC_AUC": np.round(cv_res["mean_test_roc_auc"], 4),
            "Train_F1": np.round(cv_res["mean_train_f1"], 4),
            "Rank": cv_res[f"rank_test_{refit_metric}"],
        }
    ).sort_values(by="Rank", ascending=True).reset_index(drop=True)

    # Độ quan trọng thuộc tính
    importances = best_tree.feature_importances_
    feature_importance_df = (
        pd.DataFrame(
            {
                "Thuộc tính": FEATURE_COLUMNS,
                "Độ quan trọng (Importance)": np.round(importances, 4),
                "Tỷ lệ (%)": np.round(importances * 100.0, 2),
            }
        )
        .sort_values(by="Độ quan trọng (Importance)", ascending=False)
        .reset_index(drop=True)
    )

    clean_best_params = {
        k.replace("classifier__", ""): v for k, v in search.best_params_.items()
    }

    tree_rules_text = export_text(
        best_tree,
        feature_names=FEATURE_COLUMNS,
        max_depth=3,
    )

    return {
        "best_pipeline": best_pipeline,
        "best_params": clean_best_params,
        "refit_metric": refit_metric,
        "cv_folds": cv_folds,
        "n_candidates": len(results_df),
        "best_cv_metrics": best_cv_metrics,
        "cv_results_df": results_df,
        "feature_importance_df": feature_importance_df,
        "tree_depth": int(best_tree.get_depth()),
        "tree_n_leaves": int(best_tree.get_n_leaves()),
        "tree_rules_preview": tree_rules_text,
        "imputer_strategy": imputer_strategy,
        "scaler_type": scaler_type,
    }


def plot_decision_tree_figure(
    pipeline: Pipeline,
    max_depth_display: int = 3,
) -> plt.Figure:
    """Trực quan hóa cấu trúc Decision Tree (giới hạn độ sâu hiển thị để dễ đọc)."""
    tree_model: DecisionTreeClassifier = pipeline.named_steps["classifier"]
    actual_depth = tree_model.get_depth()
    shown_depth = min(max_depth_display, actual_depth)

    fig_width = 20 if shown_depth >= 3 else 14
    fig_height = 10 if shown_depth >= 3 else 7
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    plot_tree(
        tree_model,
        max_depth=shown_depth,
        feature_names=FEATURE_COLUMNS,
        class_names=["Không uống được (0)", "Uống được (1)"],
        filled=True,
        rounded=True,
        impurity=True,
        proportion=False,
        fontsize=8,
        ax=ax,
    )
    ax.set_title(
        f"Trực quan hóa Decision Tree (Hiển thị tối đa {shown_depth} tầng / Tổng độ sâu cây = {actual_depth})",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    fig.tight_layout()
    return fig


def plot_feature_importance_figure(feature_importance_df: pd.DataFrame) -> plt.Figure:
    """Vẽ biểu đồ cột ngang mức độ quan trọng của từng thuộc tính."""
    df_sorted = feature_importance_df.sort_values(
        by="Độ quan trọng (Importance)", ascending=True
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(
        df_sorted["Thuộc tính"],
        df_sorted["Độ quan trọng (Importance)"],
        color="#2E6F95",
        edgecolor="#1D4E6B",
        height=0.6,
    )

    max_val = float(df_sorted["Độ quan trọng (Importance)"].max()) if len(df_sorted) else 1.0
    ax.set_xlim(0, max(max_val * 1.18, 0.05))
    for bar, val in zip(bars, df_sorted["Độ quan trọng (Importance)"]):
        ax.text(
            val + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_title("Độ quan trọng thuộc tính (Feature Importance) - Decision Tree", fontsize=12, fontweight="bold")
    ax.set_xlabel("Mức độ quan trọng (Impurity Decrease)")
    ax.set_ylabel("Thuộc tính")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    fig.tight_layout()
    return fig


def save_training_artifacts(
    best_pipeline: Pipeline,
    artifacts_dict: dict[str, Any],
    model_path: Path = MODEL_ARTIFACT_PATH,
    results_path: Path = TRAINING_RESULTS_PATH,
) -> tuple[Path, Path]:
    """Lưu Pipeline mô hình và toàn bộ kết quả huấn luyện/đánh giá bằng Joblib."""
    ensure_directories()
    joblib.dump(best_pipeline, model_path)
    joblib.dump(artifacts_dict, results_path)
    return Path(model_path), Path(results_path)


def load_model_pipeline(model_path: Path = MODEL_ARTIFACT_PATH) -> Pipeline:
    """Tải Pipeline mô hình đã huấn luyện từ ổ đĩa."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy tệp mô hình tại: {path}. Hãy chạy huấn luyện trước."
        )
    return joblib.load(path)


def load_training_artifacts(results_path: Path = TRAINING_RESULTS_PATH) -> dict[str, Any]:
    """Tải toàn bộ dữ liệu kết quả huấn luyện/đánh giá đã lưu."""
    path = Path(results_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy tệp kết quả huấn luyện tại: {path}. Hãy chạy huấn luyện trước."
        )
    return joblib.load(path)
