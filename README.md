# ML-Nhom-5 — Credit Card Fraud Detection (Kaggle S6E11)

## 1. Quy tắc

- **Pipeline chuẩn 5 bước:**
  1. **Lựa chọn đặc trưng:** `python -m src.feature_selection` (Unsupervised + Filter + Wrapper theo Lecture 07; bộ 106 đặc trưng v2 trong `src/features.py`).
  2. **Huấn luyện mô hình:** Mỗi mô hình là 1 file độc lập trong `src/models/<model_name>.py`, xuất `outputs/oof_<model_name>.npy` và `outputs/test_<model_name>.npy` (xác suất `float64` trong `(0, 1)`, giữ đúng thứ tự CSV, gộp fold trong không gian logit).
  3. **Đánh giá:** `python -m src.evaluate --model <model_name>` (hoặc `--all`) theo benchmark ROC-AUC của [Kaggle S6E11](https://www.kaggle.com/competitions/playground-series-s6e11) trên cùng 5-fold StratifiedKFold (`seed=42`).
  4. **Ghi nhật ký tối ưu:** Mỗi lần cải tiến lưu tại `optimize/<model_name>/v<n>.json` với đủ 5 trường: `member`, `last-score`, `current-score`, `issue`, `description`, sau đó **commit và push lên GitHub**.
  5. **Kiểm thử trước khi nộp:** Chạy `python -m pytest test -q` để kiểm tra bug tiềm ẩn (rò rỉ dữ liệu, schema log, hợp đồng `.npy` và `submission.csv`).

- **Các file KHÔNG ĐƯỢC SỬA trong suốt quá trình tối ưu mô hình:**
  - `src/config.py`, `src/features.py`, `src/feature_selection.py`, `src/cv_runner.py`, `src/evaluate.py`, `src/optimize_log.py`
  - Toàn bộ thư mục `test/`

- **Chỉ được sửa khi tối ưu:** File mô hình của mình trong `src/models/<model_name>.py` và thêm file log mới `optimize/<model_name>/v<n>.json`.
- **Cài đặt & Ensemble cuối:** `pip install -r requirements.txt` $\rightarrow$ sau khi đủ 6 mô hình chạy `python -m src.stacking` để xuất `submission.csv`.

## 2. Phân công

| Thành viên | Mô hình đảm nhận | File mã nguồn | Thư mục log tối ưu |
| :--- | :--- | :--- | :--- |
| **Minh** | EBM (Explainable Boosting Machine) | `src/models/ebm.py` | `optimize/ebm/` |
| **Minh** | Spline Logistic Regression | `src/models/spline_lr.py` | `optimize/spline_lr/` |
| **Tường** | LightGBM Extra Trees (3 lá) | `src/models/lgb_et.py` | `optimize/lgb_et/` |
| **Tường** | XGBoost Depth-wise (`max_depth=2`) | `src/models/xgb_d2.py` | `optimize/xgb_d2/` |
| **Tường** | CatBoost Shallow (Lossguide 3 lá) | `src/models/cat_shallow.py` | `optimize/cat_shallow/` |
| **Tùng** | Wide & Deep (PyTorch) | `src/models/nn_v2.py` | `optimize/nn_v2/` |
| **Tùng** | Meta-Stacking & nộp Kaggle | `src/stacking.py` | `outputs/stacking/` |
