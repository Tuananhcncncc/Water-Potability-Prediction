"""
Bộ kiểm thử tự động cho toàn bộ quy trình Water Potability Prediction.
Chạy: pytest -v
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CLEANED_DATA_PATH,
    FEATURE_COLUMNS,
    FEATURE_METADATA,
    IMPUTATION_COMPARISON_PATH,
    MODEL_ARTIFACT_PATH,
    RAW_DATA_PATH,
    TARGET_COLUMN,
    TRAINING_RESULTS_PATH,
)
from src.data_analysis import (
    compute_descriptive_stats,
    compute_target_comparison,
    extract_eda_insights,
    plot_all_boxplots,
    plot_all_histograms,
    plot_correlation_heatmap,
    plot_potability_distribution,
    plot_single_feature_by_potability,
)
from src.data_loader import (
    dataframe_to_csv_bytes,
    get_dataset_summary,
    load_cleaned_data,
    load_raw_data,
)
from src.model_evaluation import (
    evaluate_model_on_test,
    plot_confusion_matrix_figure,
    plot_roc_curve_figure,
    plot_test_metrics_bar_figure,
)
from src.model_training import (
    load_imputation_comparison,
    load_model_pipeline,
    load_training_artifacts,
    plot_decision_tree_figure,
    plot_feature_importance_figure,
    plot_imputation_comparison_figure,
    run_imputation_comparison_experiment,
    run_scaling_comparison_experiment,
    train_decision_tree_grid_search,
)
from src.prediction import (
    ACADEMIC_DISCLAIMER,
    build_prediction_export_df,
    predict_water_potability,
    validate_input_features,
)
from src.preprocessing import (
    build_model_ready_preview,
    build_preprocessor,
    check_domain_ranges,
    compare_raw_and_cleaned,
    compute_iqr_outliers,
    inspect_train_imputation_values,
    split_train_test,
)


def test_data_files_exist_and_schema():
    assert RAW_DATA_PATH.exists()
    assert CLEANED_DATA_PATH.exists()

    raw_df = load_raw_data()
    cleaned_df = load_cleaned_data()

    assert raw_df.shape == (3276, 10)
    assert cleaned_df.shape == (3276, 10)
    assert list(cleaned_df.columns) == FEATURE_COLUMNS + [TARGET_COLUMN]
    assert set(cleaned_df[TARGET_COLUMN].unique()) == {0, 1}


def test_dataset_summary_and_eda():
    df = load_cleaned_data()
    summary = get_dataset_summary(df)
    assert summary["n_rows"] == 3276
    assert summary["n_features"] == 9
    assert summary["duplicate_count"] == 0
    assert summary["total_missing"] > 0

    stats = compute_descriptive_stats(df)
    assert len(stats) == 9

    comp = compute_target_comparison(df)
    assert len(comp) == 9

    insights = extract_eda_insights(df)
    assert insights["n_0"] + insights["n_1"] == 3276


def test_train_test_split_stratified_and_no_leakage():
    df = load_cleaned_data()
    X_train, X_test, y_train, y_test = split_train_test(df)

    assert len(X_train) == 2620
    assert len(X_test) == 656
    assert set(X_train.index).isdisjoint(set(X_test.index))

    # Kiểm tra phân tầng giữ nguyên tỷ lệ lớp
    full_ratio = df[TARGET_COLUMN].mean()
    assert abs(y_train.mean() - full_ratio) < 0.01
    assert abs(y_test.mean() - full_ratio) < 0.01

    # Giá trị median của SimpleImputer phải khớp chính xác median của X_train
    imp_df = inspect_train_imputation_values(X_train, strategy="median")
    for idx, col in enumerate(FEATURE_COLUMNS):
        expected_med = round(float(X_train[col].median()), 4)
        assert imp_df.loc[idx, "Giá trị điền (median trên Train)"] == pytest.approx(expected_med, abs=1e-4)


@pytest.mark.parametrize("scaler_type", ["none", "standard", "minmax"])
def test_preprocessor_removes_missing(scaler_type):
    df = load_cleaned_data()
    X_train, X_test, _, _ = split_train_test(df)
    prep = build_preprocessor(imputer_strategy="median", scaler_type=scaler_type)
    X_train_tr = prep.fit_transform(X_train)
    X_test_tr = prep.transform(X_test)

    assert X_train_tr.shape == X_train.shape
    assert X_test_tr.shape == X_test.shape
    assert not np.isnan(X_train_tr).any()
    assert not np.isnan(X_test_tr).any()


def test_preprocessing_reports():
    raw_df = load_raw_data()
    cleaned_df = load_cleaned_data()

    comp = compare_raw_and_cleaned(raw_df, cleaned_df)
    assert len(comp) == 6

    domain_df = check_domain_ranges(cleaned_df)
    assert len(domain_df) == 9

    iqr_df = compute_iqr_outliers(cleaned_df)
    assert len(iqr_df) == 9
    assert (iqr_df["Số ngoại lệ"] >= 0).all()


def test_model_ready_preview_uses_train_imputer_only():
    cleaned_df = load_cleaned_data()
    pipeline = load_model_pipeline()
    X_train, _, _, _ = split_train_test(cleaned_df)

    bundle = build_model_ready_preview(pipeline, cleaned_df)
    mr_df = bundle["model_ready_df"]
    miss_comp = bundle["missing_comparison_df"]

    assert mr_df.shape == (3276, 10)
    assert int(mr_df.isna().sum().sum()) == 0
    # Đảm bảo dữ liệu gốc/cleaned đầu vào không bị ghi đè hay chỉnh sửa
    assert int(cleaned_df.isna().sum().sum()) == 1434

    # Giá trị điền phải khớp chính xác median của tập Training (không Data Leakage)
    for idx, col in enumerate(FEATURE_COLUMNS):
        expected_train_med = round(float(X_train[col].median()), 4)
        assert miss_comp.loc[idx, "Giá trị điền (Median từ Train)"] == pytest.approx(expected_train_med, abs=1e-4)


def test_scaling_comparison_experiment():
    df = load_cleaned_data()
    X_train, _, y_train, _ = split_train_test(df)
    res_df = run_scaling_comparison_experiment(X_train, y_train, cv_folds=3)
    assert len(res_df) == 3
    assert (res_df["CV Accuracy"] > 0.4).all()


def test_imputation_comparison_experiment_and_artifact():
    assert IMPUTATION_COMPARISON_PATH.exists()
    saved_df = load_imputation_comparison()
    assert len(saved_df) == 2
    assert set(saved_df["Strategy"]) == {"mean", "median"}

    df = load_cleaned_data()
    X_train, _, y_train, _ = split_train_test(df)
    res_df = run_imputation_comparison_experiment(X_train, y_train, cv_folds=5)
    assert len(res_df) == 2
    assert (res_df["CV Accuracy"] > 0.5).all()
    assert (res_df["CV F1-score"] > 0.4).all()


def test_saved_model_and_evaluation():
    assert MODEL_ARTIFACT_PATH.exists(), "Cần chạy scripts/train_pipeline.py trước khi test artifact"
    assert TRAINING_RESULTS_PATH.exists(), "Cần chạy scripts/train_pipeline.py trước khi test artifact"

    pipeline = load_model_pipeline()
    artifacts = load_training_artifacts()

    df = load_cleaned_data()
    _, X_test, _, y_test = split_train_test(df)

    eval_res = evaluate_model_on_test(pipeline, X_test, y_test)
    assert 0.0 <= eval_res["accuracy"] <= 1.0
    assert 0.0 <= eval_res["precision"] <= 1.0
    assert 0.0 <= eval_res["recall"] <= 1.0
    assert 0.0 <= eval_res["f1_score"] <= 1.0
    assert 0.0 <= eval_res["roc_auc"] <= 1.0
    assert eval_res["confusion_matrix"].shape == (2, 2)
    assert eval_res["confusion_matrix"].sum() == len(y_test)
    assert eval_res["accuracy"] == artifacts["test_evaluation"]["accuracy"]


def test_quick_grid_search_pipeline():
    df = load_cleaned_data()
    X_train, X_test, y_train, y_test = split_train_test(df)
    small_grid = {
        "classifier__criterion": ["gini", "entropy"],
        "classifier__max_depth": [3, 5],
        "classifier__min_samples_split": [5],
        "classifier__min_samples_leaf": [2],
        "classifier__class_weight": [None],
    }
    res = train_decision_tree_grid_search(
        X_train, y_train, param_grid=small_grid, cv_folds=3, refit_metric="f1"
    )
    assert res["n_candidates"] == 4
    eval_res = evaluate_model_on_test(res["best_pipeline"], X_test, y_test)
    assert eval_res["n_test_samples"] == 656


def test_prediction_validation_and_inference():
    pipeline = load_model_pipeline()
    valid_inputs = {col: FEATURE_METADATA[col]["default_input"] for col in FEATURE_COLUMNS}

    result = predict_water_potability(pipeline, valid_inputs)
    assert result["predicted_class"] in (0, 1)
    assert pytest.approx(result["prob_non_potable"] + result["prob_potable"], abs=1e-3) == 1.0
    assert len(result["decision_path"]) >= 2
    assert result["disclaimer"] == ACADEMIC_DISCLAIMER

    export_df = build_prediction_export_df(result)
    csv_bytes = dataframe_to_csv_bytes(export_df)
    assert csv_bytes.startswith(b"\xef\xbb\xbf")  # UTF-8 BOM hỗ trợ tiếng Việt Excel

    # Kiểm tra đầu vào sai miền
    bad_ph = dict(valid_inputs, ph=16.5)
    is_valid, errors, _, _ = validate_input_features(bad_ph)
    assert not is_valid
    assert len(errors) >= 1

    negative_solids = dict(valid_inputs, Solids=-10.0)
    with pytest.raises(ValueError):
        predict_water_potability(pipeline, negative_solids)


def test_visualizations_render_cleanly():
    df = load_cleaned_data()
    pipeline = load_model_pipeline()
    artifacts = load_training_artifacts()
    test_eval = artifacts["test_evaluation"]

    figs = [
        plot_potability_distribution(df),
        plot_all_histograms(df),
        plot_all_boxplots(df),
        plot_correlation_heatmap(df),
        plot_single_feature_by_potability(df, "ph"),
        plot_decision_tree_figure(pipeline, max_depth_display=2),
        plot_feature_importance_figure(artifacts["feature_importance_df"]),
        plot_confusion_matrix_figure(test_eval["confusion_matrix"]),
        plot_roc_curve_figure(test_eval["fpr"], test_eval["tpr"], test_eval["roc_auc"]),
        plot_test_metrics_bar_figure(test_eval),
        plot_imputation_comparison_figure(load_imputation_comparison()),
    ]
    for fig in figs:
        assert fig is not None
        plt.close(fig)
