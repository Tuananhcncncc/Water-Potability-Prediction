"""
Cấu hình trung tâm và hằng số cho dự án Water Potability Prediction.
"""

from pathlib import Path

# Đường dẫn thư mục gốc của dự án
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Đường dẫn dữ liệu
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "water_potability.csv"
CLEANED_DATA_PATH = DATA_DIR / "processed" / "water_potability_cleaned.csv"

# Đường dẫn mô hình và kết quả
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_ARTIFACT_PATH = MODELS_DIR / "decision_tree_pipeline.joblib"
TRAINING_RESULTS_PATH = MODELS_DIR / "training_results.joblib"
IMPUTATION_COMPARISON_PATH = MODELS_DIR / "imputation_comparison.joblib"

# Đường dẫn đầu ra
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CHARTS_DIR = OUTPUTS_DIR / "charts"
EXPORTS_DIR = OUTPUTS_DIR / "exports"

# Thuộc tính đầu vào và biến mục tiêu
FEATURE_COLUMNS = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]

TARGET_COLUMN = "Potability"

# Tham số chia tập dữ liệu & tái lập kết quả
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# Thông tin mô tả các thuộc tính (phục vụ hiển thị UI, kiểm tra hợp lệ và báo cáo)
FEATURE_METADATA = {
    "ph": {
        "label": "pH",
        "unit": "pH",
        "description": "Độ kiềm hoặc độ axit của nước (thang đo 0 - 14).",
        "min_valid": 0.0,
        "max_valid": 14.0,
        "default_input": 7.08,
        "reference_note": "WHO khuyến nghị nước uống thường trong khoảng 6.5 - 8.5.",
    },
    "Hardness": {
        "label": "Hardness (Độ cứng)",
        "unit": "mg/L",
        "description": "Hàm lượng muối Canxi và Magie hòa tan trong nước.",
        "min_valid": 0.0,
        "max_valid": 1000.0,
        "default_input": 196.37,
        "reference_note": "Phản ánh khả năng tạo kết tủa xà phòng của nước.",
    },
    "Solids": {
        "label": "Solids (Tổng chất rắn hòa tan - TDS)",
        "unit": "ppm (mg/L)",
        "description": "Tổng lượng chất rắn vô cơ và hữu cơ hòa tan trong nước.",
        "min_valid": 0.0,
        "max_valid": 100000.0,
        "default_input": 22014.09,
        "reference_note": "Ngưỡng vị giác chấp nhận theo WHO thường < 1000 mg/L (dataset có giá trị cao hơn nhiều).",
    },
    "Chloramines": {
        "label": "Chloramines",
        "unit": "ppm (mg/L)",
        "description": "Hàm lượng chất khử trùng gốc Clo kết hợp Amoniac.",
        "min_valid": 0.0,
        "max_valid": 50.0,
        "default_input": 7.12,
        "reference_note": "Mức khử trùng an toàn tham khảo theo WHO thường <= 4 ppm.",
    },
    "Sulfate": {
        "label": "Sulfate",
        "unit": "mg/L",
        "description": "Hàm lượng ion sunfat hòa tan tự nhiên trong nước.",
        "min_valid": 0.0,
        "max_valid": 2000.0,
        "default_input": 333.78,
        "reference_note": "Nồng độ quá cao có thể ảnh hưởng đến mùi vị.",
    },
    "Conductivity": {
        "label": "Conductivity (Độ dẫn điện)",
        "unit": "μS/cm",
        "description": "Khả năng dẫn dòng điện của nước, liên quan đến nồng độ ion.",
        "min_valid": 0.0,
        "max_valid": 5000.0,
        "default_input": 426.21,
        "reference_note": "Theo WHO, độ dẫn điện nước sinh hoạt thường < 400 μS/cm.",
    },
    "Organic_carbon": {
        "label": "Organic Carbon (TOC)",
        "unit": "ppm (mg/L)",
        "description": "Tổng lượng cacbon có trong các hợp chất hữu cơ của nước.",
        "min_valid": 0.0,
        "max_valid": 100.0,
        "default_input": 14.28,
        "reference_note": "Chỉ số đánh giá hàm lượng chất hữu cơ tự nhiên hoặc nhân tạo.",
    },
    "Trihalomethanes": {
        "label": "Trihalomethanes (THMs)",
        "unit": "μg/L",
        "description": "Sản phẩm phụ sinh ra khi Clo phản ứng với chất hữu cơ.",
        "min_valid": 0.0,
        "max_valid": 500.0,
        "default_input": 66.40,
        "reference_note": "Giới hạn tham khảo thường <= 80 μg/L (EPA) hoặc 100 μg/L (WHO).",
    },
    "Turbidity": {
        "label": "Turbidity (Độ đục)",
        "unit": "NTU",
        "description": "Mức độ tán xạ ánh sáng do các hạt lơ lửng trong nước.",
        "min_valid": 0.0,
        "max_valid": 50.0,
        "default_input": 3.97,
        "reference_note": "WHO khuyến nghị độ đục nước uống lý tưởng < 5 NTU.",
    },
}

POTABILITY_LABELS = {
    0: "Không uống được (Nhãn 0)",
    1: "Uống được (Nhãn 1)",
}


def ensure_directories() -> None:
    """Đảm bảo các thư mục lưu trữ mô hình và đầu ra tồn tại."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
