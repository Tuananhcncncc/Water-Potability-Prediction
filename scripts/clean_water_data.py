"""
File: clean_water_data.py
Mục đích: Kiểm tra và làm sạch dữ liệu Water Potability ở mức cơ bản.

Cách chạy:
    python clean_water_data.py
    python clean_water_data.py duong_dan/toi/water_potability.csv

Mặc định chương trình tìm file water_potability.csv trong cùng thư mục
với file Python. Kết quả được lưu thành water_potability_cleaned.csv
trong cùng thư mục với file CSV đầu vào.

Lưu ý:
- Không chỉnh sửa file CSV gốc.
- Không xóa các dòng có giá trị thiếu.
- Không điền giá trị thiếu.
- Không tự động xóa hoặc thay thế ngoại lệ.
- Không chuẩn hóa dữ liệu, chia train/test hoặc huấn luyện mô hình.
"""

from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd


# Các cột số dự kiến trong bộ dữ liệu Water Potability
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


def print_section(title):
    """In tiêu đề cho từng phần báo cáo."""
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def print_basic_information(data, title):
    """In số dòng, số cột, kiểu dữ liệu và thông tin giá trị thiếu."""
    print_section(title)

    rows, columns = data.shape
    print(f"Số dòng: {rows:,}")
    print(f"Số cột: {columns:,}")

    print("\nKiểu dữ liệu của các cột:")
    print(data.dtypes.to_string())

    missing_count = data.isna().sum()
    missing_percent = (missing_count / len(data) * 100) if len(data) else missing_count

    missing_report = pd.DataFrame({
        "So_luong_thieu": missing_count,
        "Ty_le_thieu_%": missing_percent
    })

    print("\nThống kê giá trị thiếu:")
    print(missing_report.to_string())

    total_missing = int(missing_count.sum())
    print(f"\nTổng số ô bị thiếu: {total_missing:,}")


def check_expected_columns(data):
    """Kiểm tra các cột dự kiến có tồn tại trong dữ liệu hay không."""
    expected_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [col for col in expected_columns if col not in data.columns]

    if missing_columns:
        print("\nCẢNH BÁO: Không tìm thấy các cột dự kiến sau:")
        for column in missing_columns:
            print(f"- {column}")
        print("Chương trình vẫn tiếp tục với những cột thực tế có trong file.")

    return [col for col in expected_columns if col in data.columns]


def check_and_handle_duplicates(data):
    """
    Phát hiện và loại bỏ các dòng trùng lặp hoàn toàn.
    Không xóa dòng chỉ vì dòng đó có giá trị thiếu.
    """
    duplicate_count = int(data.duplicated().sum())

    print_section("KIỂM TRA DỮ LIỆU TRÙNG LẶP")
    print(f"Số dòng trùng lặp hoàn toàn: {duplicate_count:,}")

    cleaned_data = data.drop_duplicates().copy()

    print(f"Số dòng đã loại bỏ: {len(data) - len(cleaned_data):,}")
    print(f"Số dòng còn lại: {len(cleaned_data):,}")

    return cleaned_data, duplicate_count


def check_data_types_and_invalid_values(data):
    """
    Kiểm tra khả năng chuyển đổi các cột dự kiến sang kiểu số.

    Nếu toàn bộ giá trị không thiếu của một cột chuyển đổi được,
    cột đó sẽ được chuyển sang kiểu số. Nếu có giá trị không chuyển
    đổi được, chương trình giữ nguyên cột và chỉ báo cáo lỗi.

    Các giá trị không hợp lệ theo miền giá trị cũng chỉ được báo cáo,
    không tự động xóa hoặc thay thế.
    """
    print_section("KIỂM TRA KIỂU DỮ LIỆU VÀ GIÁ TRỊ KHÔNG HỢP LỆ")

    result = data.copy()
    numeric_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    numeric_values = {}

    for column in numeric_columns:
        if column not in result.columns:
            continue

        converted = pd.to_numeric(result[column], errors="coerce")
        invalid_type_mask = result[column].notna() & converted.isna()
        invalid_type_count = int(invalid_type_mask.sum())

        print(f"\nCột: {column}")
        print(f"  Kiểu dữ liệu hiện tại: {result[column].dtype}")
        print(f"  Giá trị không chuyển được sang số: {invalid_type_count}")

        if invalid_type_count:
            examples = result.loc[invalid_type_mask, column].head(5).tolist()
            print(f"  Một số giá trị cần kiểm tra: {examples}")
            print("  Giữ nguyên cột để tránh tự ý biến dữ liệu lỗi thành giá trị thiếu.")
        else:
            # Chỉ chuyển kiểu khi tất cả giá trị không thiếu đều chuyển đổi an toàn.
            result[column] = converted
            print(f"  Kiểu dữ liệu sau kiểm tra: {result[column].dtype}")

        # Dùng bản chuyển đổi tạm thời để kiểm tra miền giá trị và IQR.
        numeric_values[column] = converted

    print("\nKiểm tra miền giá trị:")

    # Các thuộc tính đo lường được kỳ vọng không âm.
    for column in FEATURE_COLUMNS:
        if column not in numeric_values:
            continue

        values = numeric_values[column]
        negative_mask = values.notna() & (values < 0)
        negative_count = int(negative_mask.sum())

        if negative_count:
            print(f"- {column}: có {negative_count} giá trị âm (cần kiểm tra).")
        else:
            print(f"- {column}: không phát hiện giá trị âm.")

    # pH thường được biểu diễn trong khoảng 0 đến 14.
    if "ph" in numeric_values:
        ph_values = numeric_values["ph"]
        invalid_ph = ph_values.notna() & ((ph_values < 0) | (ph_values > 14))
        print(f"- ph: có {int(invalid_ph.sum())} giá trị nằm ngoài khoảng 0–14.")

    # Potability là biến mục tiêu nhị phân, chỉ nhận 0 hoặc 1.
    if TARGET_COLUMN in numeric_values:
        target_values = numeric_values[TARGET_COLUMN]
        invalid_target = (
            target_values.notna()
            & ~target_values.isin([0, 1])
        )
        invalid_target_count = int(invalid_target.sum())

        print(
            f"- Potability: có {invalid_target_count} giá trị khác 0 hoặc 1."
        )

        if invalid_target_count:
            print(
                "  Một số giá trị cần kiểm tra:",
                target_values[invalid_target].head(5).tolist()
            )

    return result, numeric_values


def detect_outliers_iqr(numeric_values):
    """
    Phát hiện ngoại lệ bằng phương pháp IQR.
    Chỉ thống kê, không xóa hoặc thay thế ngoại lệ.
    Không tính cột Potability vì đây là biến mục tiêu phân loại 0/1.
    """
    print_section("PHÁT HIỆN NGOẠI LỆ BẰNG PHƯƠNG PHÁP IQR")

    found_numeric_feature = False

    for column in FEATURE_COLUMNS:
        if column not in numeric_values:
            continue

        values = numeric_values[column].dropna()

        if values.empty:
            print(f"\n{column}: không có dữ liệu số để tính IQR.")
            continue

        found_numeric_feature = True

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outlier_mask = (values < lower_bound) | (values > upper_bound)
        outlier_count = int(outlier_mask.sum())
        outlier_percent = outlier_count / len(values) * 100

        print(f"\nThuộc tính: {column}")
        print(f"  Q1: {q1:.4f}")
        print(f"  Q3: {q3:.4f}")
        print(f"  IQR: {iqr:.4f}")
        print(f"  Giới hạn dưới: {lower_bound:.4f}")
        print(f"  Giới hạn trên: {upper_bound:.4f}")
        print(f"  Số ngoại lệ: {outlier_count:,}")
        print(f"  Tỷ lệ ngoại lệ: {outlier_percent:.2f}%")

        if outlier_count:
            examples = values[outlier_mask].head(5).tolist()
            print(f"  Một số giá trị ngoại lệ: {examples}")

    if not found_numeric_feature:
        print("Không có thuộc tính số phù hợp để tính IQR.")

    print("\nLưu ý: Các ngoại lệ được giữ nguyên trong dữ liệu đầu ra.")


def print_comparison(original_data, cleaned_data, duplicate_count):
    """In báo cáo so sánh dữ liệu trước và sau khi làm sạch."""
    print_section("BÁO CÁO SO SÁNH TRƯỚC VÀ SAU KHI LÀM SẠCH")

    comparison = pd.DataFrame({
        "Truoc_lam_sach": [
            original_data.shape[0],
            original_data.shape[1],
            int(original_data.isna().sum().sum()),
            int(original_data.duplicated().sum()),
        ],
        "Sau_lam_sach": [
            cleaned_data.shape[0],
            cleaned_data.shape[1],
            int(cleaned_data.isna().sum().sum()),
            int(cleaned_data.duplicated().sum()),
        ]
    }, index=[
        "So_dong",
        "So_cot",
        "Tong_gia_tri_thieu",
        "So_dong_trung_lap"
    ])

    print(comparison.to_string())
    print(f"\nSố dòng trùng lặp đã loại bỏ: {duplicate_count:,}")
    print(
        "Số dòng bị loại bỏ do thiếu dữ liệu: 0 "
        "(chương trình không xóa dòng thiếu dữ liệu)."
    )
    print(
        "Giá trị thiếu được giữ nguyên: "
        f"{int(cleaned_data.isna().sum().sum()):,} ô."
    )


def main():
    """Hàm chính điều phối toàn bộ quy trình."""
    parser = argparse.ArgumentParser(
        description="Kiểm tra và làm sạch dữ liệu Water Potability."
    )
    parser.add_argument(
        "input_csv",
        nargs="?",
        default="water_potability.csv",
        help="Đường dẫn file CSV gốc (mặc định: water_potability.csv)."
    )
    args = parser.parse_args()

    input_path = Path(args.input_csv).expanduser()

    # Nếu người dùng không truyền đường dẫn tuyệt đối,
    # ưu tiên tìm file trong thư mục chứa script.
    if not input_path.is_absolute() and not input_path.exists():
        script_directory = Path(__file__).resolve().parent
        candidate = script_directory / input_path
        if candidate.exists():
            input_path = candidate

    if not input_path.exists():
        print(f"LỖI: Không tìm thấy file CSV: {input_path}")
        print(
            "Hãy đặt water_potability.csv cùng thư mục với file Python "
            "hoặc truyền đường dẫn chính xác khi chạy chương trình."
        )
        sys.exit(1)

    if input_path.suffix.lower() != ".csv":
        print("LỖI: File đầu vào phải có định dạng .csv.")
        sys.exit(1)

    output_path = input_path.parent / "water_potability_cleaned.csv"

    # Tránh ghi đè lên file gốc nếu người dùng đặt tên đầu vào trùng đầu ra.
    if input_path.resolve() == output_path.resolve():
        print(
            "LỖI: File đầu vào đang có tên water_potability_cleaned.csv. "
            "Hãy đổi tên file gốc trước khi chạy."
        )
        sys.exit(1)

    try:
        print_section("ĐỌC DỮ LIỆU GỐC")
        print(f"File đầu vào: {input_path}")

        # Đọc file, không chỉnh sửa file CSV gốc.
        original_data = pd.read_csv(input_path, low_memory=False)
        print("Đọc dữ liệu thành công.")

        if original_data.empty:
            print("LỖI: File CSV không có dữ liệu.")
            sys.exit(1)

        print_basic_information(
            original_data,
            "THÔNG TIN DỮ LIỆU TRƯỚC KHI LÀM SẠCH"
        )

        check_expected_columns(original_data)

        # Bước 1: Loại bỏ dòng trùng lặp hoàn toàn.
        cleaned_data, duplicate_count = check_and_handle_duplicates(
            original_data
        )

        # Bước 2: Kiểm tra kiểu dữ liệu và miền giá trị.
        cleaned_data, numeric_values = check_data_types_and_invalid_values(
            cleaned_data
        )

        # Bước 3: Phát hiện ngoại lệ, không tự động xóa.
        detect_outliers_iqr(numeric_values)

        # Bước 4: Xuất dữ liệu sau làm sạch.
        cleaned_data.to_csv(
            output_path,
            index=False,
            encoding="utf-8-sig"
        )

        print_comparison(
            original_data,
            cleaned_data,
            duplicate_count
        )

        print_section("HOÀN THÀNH")
        print("Đã lưu dữ liệu sau làm sạch thành công.")
        print(f"File kết quả: {output_path}")
        print("File CSV gốc được giữ nguyên.")
        print("Không điền giá trị thiếu và không xóa ngoại lệ.")

    except pd.errors.EmptyDataError:
        print("LỖI: File CSV rỗng hoặc không có nội dung hợp lệ.")
        sys.exit(1)
    except pd.errors.ParserError as error:
        print(f"LỖI: Không thể phân tích cấu trúc file CSV: {error}")
        sys.exit(1)
    except PermissionError:
        print("LỖI: Không có quyền đọc hoặc ghi file. Hãy kiểm tra quyền truy cập.")
        sys.exit(1)
    except (OSError, UnicodeError) as error:
        print(f"LỖI khi đọc hoặc ghi file: {error}")
        sys.exit(1)
    except Exception as error:
        print(f"Đã xảy ra lỗi không mong muốn: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
