"""
Script chạy toàn bộ pipeline huấn luyện, tối ưu, đánh giá và lưu mô hình/biểu đồ/báo cáo CSV.
Chạy trực tiếp: python -m scripts.train_pipeline
"""

from pathlib import Path
import sys

# Bảo đảm import được package src khi chạy trực tiếp
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import CHARTS_DIR, EXPORTS_DIR, ensure_directories
from src.data_analysis import (
    plot_all_boxplots,
    plot_all_histograms,
    plot_correlation_heatmap,
    plot_potability_distribution,
)
from src.data_loader import load_cleaned_data, load_raw_data, save_dataframe_csv
from src.model_evaluation import (
    build_cv_vs_test_comparison,
    evaluate_model_on_test,
    plot_confusion_matrix_figure,
    plot_roc_curve_figure,
)
from src.model_training import (
    plot_decision_tree_figure,
    plot_feature_importance_figure,
    plot_imputation_comparison_figure,
    run_imputation_comparison_experiment,
    run_scaling_comparison_experiment,
    save_imputation_comparison,
    save_training_artifacts,
    train_decision_tree_grid_search,
)
from src.preprocessing import (
    compare_raw_and_cleaned,
    compute_iqr_outliers,
    inspect_train_imputation_values,
    split_train_test,
)


def run_full_pipeline() -> dict:
    """Thực thi toàn bộ quy trình khai phá dữ liệu từ đầu đến cuối."""
    ensure_directories()

    print("1. Đọc dữ liệu gốc và dữ liệu đã làm sạch ban đầu...")
    raw_df = load_raw_data()
    cleaned_df = load_cleaned_data()
    print(f"   - Raw: {raw_df.shape}, Cleaned: {cleaned_df.shape}")

    print("2. Chia dữ liệu Train/Test (80/20, stratify=y, random_state=42)...")
    X_train, X_test, y_train, y_test = split_train_test(cleaned_df)
    print(f"   - X_train: {X_train.shape}, X_test: {X_test.shape}")

    print("3. Kiểm tra giá trị SimpleImputer (median) chỉ fit trên X_train...")
    train_imputation_df = inspect_train_imputation_values(X_train, strategy="median")

    print("4. Thực nghiệm 1 — So sánh Mean Imputation vs Median Imputation (5-fold CV trên Train)...")
    imputation_comparison_df = run_imputation_comparison_experiment(X_train, y_train)
    print(imputation_comparison_df.to_string(index=False))
    save_imputation_comparison(imputation_comparison_df)

    print("5. Kiểm chứng chuẩn hóa — Không chuẩn hóa vs StandardScaler vs MinMaxScaler (5-fold CV trên Train)...")
    scaling_comparison_df = run_scaling_comparison_experiment(X_train, y_train)
    print(scaling_comparison_df.to_string(index=False))

    print("6. Chạy GridSearchCV tối ưu DecisionTreeClassifier trên tập Training...")
    train_results = train_decision_tree_grid_search(
        X_train=X_train,
        y_train=y_train,
        imputer_strategy="median",
        scaler_type="none",
        refit_metric="f1",
    )
    print(f"   - Tổng số cấu hình đã thử: {train_results['n_candidates']}")
    print(f"   - Tham số tốt nhất: {train_results['best_params']}")
    print(f"   - CV Metrics (best): {train_results['best_cv_metrics']}")

    print("6. Đánh giá mô hình tốt nhất trên tập Test độc lập...")
    best_pipeline = train_results["best_pipeline"]
    test_eval = evaluate_model_on_test(best_pipeline, X_test, y_test)
    cv_vs_test_df = build_cv_vs_test_comparison(train_results["best_cv_metrics"], test_eval)
    print(test_eval["metrics_table"].to_string(index=False))

    print("7. Lưu mô hình và kết quả bằng Joblib...")
    artifacts = {
        "best_params": train_results["best_params"],
        "refit_metric": train_results["refit_metric"],
        "cv_folds": train_results["cv_folds"],
        "n_candidates": train_results["n_candidates"],
        "best_cv_metrics": train_results["best_cv_metrics"],
        "cv_results_df": train_results["cv_results_df"],
        "feature_importance_df": train_results["feature_importance_df"],
        "tree_depth": train_results["tree_depth"],
        "tree_n_leaves": train_results["tree_n_leaves"],
        "tree_rules_preview": train_results["tree_rules_preview"],
        "imputer_strategy": train_results["imputer_strategy"],
        "scaler_type": train_results["scaler_type"],
        "scaling_comparison_df": scaling_comparison_df,
        "train_imputation_df": train_imputation_df,
        "train_shape": X_train.shape,
        "test_shape": X_test.shape,
        "train_target_counts": y_train.value_counts().sort_index().to_dict(),
        "test_target_counts": y_test.value_counts().sort_index().to_dict(),
        "test_evaluation": test_eval,
        "cv_vs_test_df": cv_vs_test_df,
    }
    model_path, results_path = save_training_artifacts(best_pipeline, artifacts)
    print(f"   - Đã lưu mô hình: {model_path}")
    print(f"   - Đã lưu kết quả: {results_path}")

    print("8. Xuất biểu đồ và các tệp CSV UTF-8...")
    charts = {
        "potability_distribution.png": plot_potability_distribution(cleaned_df),
        "histograms.png": plot_all_histograms(cleaned_df),
        "boxplots.png": plot_all_boxplots(cleaned_df),
        "correlation_heatmap.png": plot_correlation_heatmap(cleaned_df),
        "decision_tree.png": plot_decision_tree_figure(best_pipeline, max_depth_display=3),
        "feature_importance.png": plot_feature_importance_figure(train_results["feature_importance_df"]),
        "confusion_matrix.png": plot_confusion_matrix_figure(test_eval["confusion_matrix"]),
        "roc_curve.png": plot_roc_curve_figure(test_eval["fpr"], test_eval["tpr"], test_eval["roc_auc"]),
        "imputation_comparison.png": plot_imputation_comparison_figure(imputation_comparison_df),
    }
    for filename, fig in charts.items():
        fig.savefig(CHARTS_DIR / filename, dpi=150, bbox_inches="tight")
        plt.close(fig)

    save_dataframe_csv(cleaned_df, EXPORTS_DIR / "water_potability_cleaned_export.csv")
    save_dataframe_csv(test_eval["metrics_table"], EXPORTS_DIR / "model_evaluation_metrics.csv")
    save_dataframe_csv(cv_vs_test_df, EXPORTS_DIR / "cv_vs_test_comparison.csv")
    save_dataframe_csv(train_results["cv_results_df"], EXPORTS_DIR / "gridsearch_cv_results.csv")
    save_dataframe_csv(scaling_comparison_df, EXPORTS_DIR / "scaling_comparison.csv")
    save_dataframe_csv(imputation_comparison_df, EXPORTS_DIR / "imputation_comparison.csv")
    save_dataframe_csv(compare_raw_and_cleaned(raw_df, cleaned_df), EXPORTS_DIR / "raw_vs_cleaned_comparison.csv")
    save_dataframe_csv(compute_iqr_outliers(cleaned_df), EXPORTS_DIR / "iqr_outliers_report.csv")

    print("Hoàn tất toàn bộ pipeline!")
    return artifacts


if __name__ == "__main__":
    run_full_pipeline()
