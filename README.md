# ML-Nhom-5

## Đặc trưng v2 và mô hình cộng tính (Minh)

Bài toán dự đoán xác suất gian lận cho từng giao dịch, đo bằng ROC-AUC. Train có 699.960 dòng và 11.689 giao dịch gian lận (1,67%). Hai tập train và test có 24 đặc trưng gốc, gồm 13 cột số, 6 cờ và 5 cột phân loại. Trên tập train, tỷ lệ gian lận là 16,50% khi `ip_country_mismatch=1` và 1,43% khi cờ bằng 0.

Pipeline tách 36 khóa chữ số từ 6 cột float. Mỗi dòng outer-train nhận TE từ các inner fold khác. Validation và test nhận TE từ toàn bộ outer-train. Khóa chưa gặp nhận tỷ lệ gian lận của tập dùng để ước lượng. Với khóa chữ số, giá trị thiếu nhận bucket `-1` và giá trị âm dùng chữ số của trị tuyệt đối.

Chạy các lệnh từ thư mục gốc của repo với Python 3.10 trở lên. Đặt `train.csv` và `test.csv` trong `data/` hoặc truyền `--data-dir`.

```sh
python -m pip install numpy pandas scipy "scikit-learn>=1.6" lightgbm interpret-core
python -m src.ablation
python -m src.models_additive --n-splits 5
```

Để tái lập nhóm `orig_te` trong ablation, đặt `credit_card_fraud_2026.csv` trong thư mục dữ liệu hoặc truyền `--original-data`. [Dữ liệu gốc công khai trên Kaggle](https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026)

[Báo cáo ablation Fold 1](feature_ablation_v2.txt) ghi ROC-AUC, số cột, số vòng và thời gian chạy. `V2_CONFIG` trong [src/features.py](src/features.py) là cấu hình dùng chung sau ablation.

Tường và Tùng có thể dùng chung pipeline như sau.

```python
from src.features import add_fold_features, get_folds, load_data

X, y, X_test = load_data()
for tr_idx, val_idx in get_folds(y, n_splits=5):
    X_tr, X_val, X_te = add_fold_features(X.iloc[tr_idx], y.iloc[tr_idx], X.iloc[val_idx], X_test)
```

Pipeline giữ thứ tự dòng CSV. Lệnh mô hình cộng tính hỗ trợ `--n-splits 10` khi cả nhóm chuyển sang 10 fold. Nó so sánh `interactions=0` và `interactions=10` rồi xuất cấu hình có OOF ROC-AUC cao hơn vào `outputs/oof_ebm.npy` và `outputs/test_ebm.npy`. Spline-LR kết hợp B-spline bậc 3 cho sáu cột float, one-hot cho cột phân loại và số nguyên, cùng logit-TE trong hồi quy logistic L2. Dự đoán của mô hình nằm ở `outputs/oof_spline_lr.npy` và `outputs/test_spline_lr.npy`. Dự đoán test được lấy trung bình qua fold trong không gian logit.

Để kiểm tra pipeline với pytest, cài `pytest` rồi chạy `python -m pytest -p no:debugging -q`. Tùy chọn này tránh xung đột giữa `code.py` của repo và module `code` mà debugger của Python nạp.

## GBDT, Wide & Deep và stacking v2

```sh
python -m pip install catboost xgboost matplotlib
python -m src.models_gbdt --tune-cat --device cuda --rounds 3500
python -m src.models_gbdt --models lgb_l2 lgb_l3 lgb_et xgb_d2 xgb_lg --device cuda
python -m src.models_gbdt --models cat_shallow --device cuda --rounds 3500
python -m src.models_dl --device cuda
python -m src.stacking
```

Lệnh DL cần PyTorch. Với NVIDIA, chọn bản CUDA tương ứng với driver. Có thể truyền `--device cpu` cho GBDT và DL để chạy trên CPU. `--device cuda` chạy CatBoost và XGBoost trên CUDA, còn LightGBM dùng CPU mặc định. [Cài đặt PyTorch](https://pytorch.org/get-started/locally/)

GBDT chạy ba bộ chia 5 fold theo seed `42`, `2024`, `2026`. DL giữ bộ chia seed `42` của Minh và dùng ba seed khởi tạo trong mỗi fold. Cả hai nhánh lấy trung bình logit khi gộp dự đoán test. `--models` cho phép chạy riêng một nhóm GBDT và lưu các cặp `.npy` tương ứng vào `outputs/`.

Stacking tự đọc các cặp `oof_*.npy` và `test_*.npy` trong `outputs/`. Lệnh xuất `submission.csv` theo thứ tự ID từ `sample_submission.csv`. `outputs/stacking/metrics.json` ghi điểm theo mô hình, trọng số và ngưỡng vận hành. Các biểu đồ tương quan, calibration, precision–recall và Recall tại FPR 0,5% nằm cùng thư mục.
