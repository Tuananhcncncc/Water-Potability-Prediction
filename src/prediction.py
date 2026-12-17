"""
Module kiểm tra đầu vào và dự đoán khả năng uống được của nước (Prediction)
bằng Pipeline DecisionTreeClassifier đã huấn luyện.
"""

from datetime import datetime
import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import FEATURE_COLUMNS, FEATURE_METADATA, POTABILITY_LABELS


ACADEMIC_DISCLAIMER = (
    "Lưu ý quan trọng: Kết quả dự đoán chỉ mang tính tham khảo học thuật dựa trên "
    "mô hình Decision Tree huấn luyện từ bộ dữ liệu Kaggle Water Potability, "
    "KHÔNG thay thế xét nghiệm lý-hóa-vi sinh và KHÔNG phải là chứng nhận nước an toàn để uống."
)


def validate_input_features(
    raw_inputs: dict[str, Any],
) -> tuple[bool, list[str], list[str], dict[str, float]]:
    """
    Kiểm tra tính hợp lệ của 9 thông số đầu vào.
    Trả về: (is_valid, errors, warnings, cleaned_values).
    """
    errors: list[str] = []
    warnings: list[str] = []
    cleaned: dict[str, float] = {}

    for col in FEATURE_COLUMNS:
        if col not in raw_inputs or raw_inputs[col] is None:
            errors.append(f"Thiếu giá trị cho thuộc tính '{col}'.")
            continue

        try:
            val = float(raw_inputs[col])
        except (TypeError, ValueError):
            errors.append(f"Giá trị của '{col}' phải là số hợp lệ.")
            continue

        if math.isnan(val) or math.isinf(val):
            errors.append(f"Giá trị của '{col}' không được là NaN hoặc vô cực.")
            continue

        meta = FEATURE_METADATA[col]
        if col == "ph" and not (0.0 <= val <= 14.0):
            errors.append("Giá trị pH phải nằm trong thang đo hợp lệ từ 0 đến 14.")
            continue
        if val < 0.0:
            errors.append(f"Giá trị của '{col}' không được nhỏ hơn 0.")
            continue

        if val > meta["max_valid"]:
            warnings.append(
                f"'{col}' ({val:.2f} {meta['unit']}) vượt ngưỡng quan sát thông thường "
                f"(> {meta['max_valid']}); mô hình vẫn dự đoán nhưng độ tin cậy có thể giảm."
            )

        cleaned[col] = val

    return (len(errors) == 0), errors, warnings, cleaned


def extract_decision_path_steps(
    pipeline: Pipeline,
    input_df: pd.DataFrame,
) -> list[str]:
    """Trích xuất đường đi quyết định (decision path) của mẫu đầu vào trên cây."""
    preprocessor = pipeline.named_steps["preprocessor"]
    tree_clf = pipeline.named_steps["classifier"]
    tree_ = tree_clf.tree_

    transformed = preprocessor.transform(input_df[FEATURE_COLUMNS])
    node_indicator = tree_clf.decision_path(transformed)
    node_indices = node_indicator.indices[
        node_indicator.indptr[0] : node_indicator.indptr[1]
    ]

    steps: list[str] = []
    for node_id in node_indices:
        feature_idx = int(tree_.feature[node_id])
        if feature_idx < 0:
            # Nút lá
            values = tree_.value[node_id][0]
            total = float(np.sum(values))
            prob_1 = float(values[1] / total) if total > 0 else 0.0
            steps.append(
                f"Nút lá #{node_id}: tỷ lệ mẫu lớp 1 trong nút = {prob_1:.1%} "
                f"(số mẫu nút lá = {int(tree_.n_node_samples[node_id])})"
            )
            continue

        feat_name = FEATURE_COLUMNS[feature_idx]
        threshold = float(tree_.threshold[node_id])
        sample_val = float(transformed[0, feature_idx])
        if sample_val <= threshold:
            direction = "<="
        else:
            direction = ">"
        steps.append(
            f"Kiểm tra `{feat_name}`: giá trị {sample_val:.3f} {direction} ngưỡng {threshold:.3f}"
        )

    return steps


def predict_water_potability(
    pipeline: Pipeline,
    raw_inputs: dict[str, Any],
) -> dict[str, Any]:
    """
    Thực hiện kiểm tra dữ liệu và dự đoán khả năng uống được từ Pipeline đã huấn luyện.
    """
    is_valid, errors, warnings, cleaned_inputs = validate_input_features(raw_inputs)
    if not is_valid:
        raise ValueError("Dữ liệu đầu vào không hợp lệ: " + " | ".join(errors))

    input_df = pd.DataFrame([cleaned_inputs], columns=FEATURE_COLUMNS)
    predicted_class = int(pipeline.predict(input_df)[0])

    probabilities = None
    prob_0 = None
    prob_1 = None
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(input_df)[0]
        prob_0 = round(float(probs[0]), 4)
        prob_1 = round(float(probs[1]), 4)
        probabilities = {0: prob_0, 1: prob_1}

    decision_steps = extract_decision_path_steps(pipeline, input_df)

    if predicted_class == 1:
        summary_explanation = (
            f"Mô hình phân loại mẫu nước vào nhóm **Uống được theo nhãn dataset (1)** "
            f"với xác suất dự đoán lớp 1 là {prob_1:.1%}. "
            f"Quyết định đi qua {max(len(decision_steps) - 1, 1)} điều kiện phân nhánh của cây quyết định."
        )
    else:
        summary_explanation = (
            f"Mô hình phân loại mẫu nước vào nhóm **Không uống được theo nhãn dataset (0)** "
            f"với xác suất dự đoán lớp 0 là {prob_0:.1%}. "
            f"Quyết định đi qua {max(len(decision_steps) - 1, 1)} điều kiện phân nhánh của cây quyết định."
        )

    return {
        "predicted_class": predicted_class,
        "predicted_label": POTABILITY_LABELS[predicted_class],
        "probabilities": probabilities,
        "prob_non_potable": prob_0,
        "prob_potable": prob_1,
        "warnings": warnings,
        "decision_path": decision_steps,
        "explanation": summary_explanation,
        "disclaimer": ACADEMIC_DISCLAIMER,
        "inputs": cleaned_inputs,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def build_prediction_export_df(prediction_result: dict[str, Any]) -> pd.DataFrame:
    """Tạo DataFrame một dòng từ kết quả dự đoán để xuất CSV UTF-8."""
    row = dict(prediction_result["inputs"])
    row["Predicted_Potability"] = prediction_result["predicted_class"]
    row["Predicted_Label"] = prediction_result["predicted_label"]
    row["Prob_Non_Potable_0"] = prediction_result["prob_non_potable"]
    row["Prob_Potable_1"] = prediction_result["prob_potable"]
    row["Timestamp"] = prediction_result["timestamp"]
    row["Disclaimer"] = prediction_result["disclaimer"]
    return pd.DataFrame([row])
