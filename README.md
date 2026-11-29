# ML-Nhom-5: GBDT cho phát hiện giao dịch gian lận

## Project layout

- `data/`: train/test data, sample submission, and original reference data.
- `src/`: feature engineering and model definitions.
- `scripts/`: training and prediction entry points.
- `tools/`: notebook generation and result validation utilities.
- `notebooks/`: Kaggle, experiment, and historical notebooks.
- `outputs/`: OOF/test predictions, manifests, and fold checkpoints.
- `submission/`: probability CSV and submission metadata.
- `docs/`: architecture, the deep learning design, project tasks, and improvement history.
- `reports/`: model results and feature ablation reports.
- `legacy/`: archived baseline code for reference.

Đầu ra là **xác suất `is_fraud` trong (0, 1)**, không phải nhãn lớp 0/1.
`submission/submission.csv` có đúng hai cột `id,is_fraud`, giữ thứ tự của `test.csv`.

## Nguyên tắc dữ liệu

- Lệnh `tune-catboost` và `train` chỉ đọc `data/train.csv`.
- Validation, early stopping, chọn CatBoost và cross-fitted target encoding đều lấy từ các fold của train.
- Lệnh `predict` mới đọc `data/test.csv`; chỉ gọi `transform`/`predict_proba`, không fit.
- `data/credit_card_fraud_2026.csv` là dữ liệu gốc tham khảo, **không tự động ghép vào train hoặc dùng tính target encoding**.
- Danh mục categorical, giá trị trung bình nhãn và các bảng encoding đều được học từ training fold, không lấy từ test.

## Cài đặt

Yêu cầu Python 3.12. Tạo virtual environment rồi chạy:

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

`requirements-lock.txt` ghi phiên bản chính xác của môi trường đã kiểm thử.

Nếu dùng môi trường `.venv` đã chuẩn bị trong thư mục dự án trên Windows, có thể gọi trực tiếp `.\.venv\Scripts\python.exe` thay cho `python`, không phụ thuộc alias Python của Windows. Ví dụ:

```powershell
.\.venv\Scripts\python.exe scripts/predict_gbdt.py
```

## 1. CatBoost Fold-1 ablation trên 60 cột v1

```powershell
python scripts/run_gbdt.py tune-catboost --device cuda
```

Chạy đối chứng `depth=4, max_ctr_complexity=4`; bốn cấu hình SymmetricTree (`depth=2,3` × `max_ctr_complexity=1,2`); bốn cấu hình Lossguide (`max_leaves=3,4` × `max_ctr_complexity=1,2`). Các điều kiện còn lại giữ chung. Chọn cấu hình nông tốt nhất theo ROC-AUC Fold 1; đối chiếu XGB_D2 và LGB_L3 trên đúng fold và cùng 60 cột. Không hứa trước CatBoost sẽ vượt hai mô hình tham chiếu.

Kết quả: `outputs/tuning/catboost_search.csv`, `catboost_search.json`, `catboost_best.json`, `fold1_references.json`. Điểm Fold 1 dùng để lựa chọn cấu hình, không phải điểm kiểm định độc lập.

## 2. Huấn luyện bộ sáu GBDT

| Tên | Cấu hình khác biệt |
| --- | --- |
| `lgb_l2` | `num_leaves=2` |
| `lgb_l3` | `num_leaves=3` |
| `lgb_et` | `num_leaves=4, extra_trees=True`; có thể chọn 3 lá |
| `xgb_d2` | `grow_policy=depthwise, max_depth=2` |
| `xgb_lg` | `grow_policy=lossguide, max_leaves=3, max_depth=0` |
| `cat_shallow` | Cấu hình thắng trong bước CatBoost ablation |

Chạy 10-fold, seed 42:

```powershell
python scripts/run_gbdt.py train --device cuda --folds 10 --seeds 42
```

Hoặc 5-fold × 3 seed:

```powershell
python scripts/run_gbdt.py train --device cuda --folds 5 --seeds 42 2024 2026 --output-dir outputs_5fold_3seed --cat-params outputs/tuning/catboost_best.json
```

OOF nhiều seed được trung bình xác suất theo từng dòng; mỗi dòng được dự đoán đúng một lần/seed. Lưu `outputs/oof_{lgb_l2,lgb_l3,lgb_et,xgb_d2,xgb_lg,cat_shallow}.npy` dạng float64, shape `(n_train,)`, cùng `train_ids.npy`, `fold_metrics.csv`, `oof_metrics.json`, manifest và checkpoint từng fold.

Lệnh chạy lại tự tiếp tục các checkpoint hoàn thành. Nếu dữ liệu, mã nguồn, phiên bản thư viện hoặc cấu hình thay đổi, dùng một `--output-dir` mới; pipeline chặn việc trộn kết quả của hai thí nghiệm.

### Tích hợp features v2 của Minh

Repo ban đầu chưa có features v2. Mặc định dùng `src.features:create_v1_features`: 24 cột gốc + 36 Digit TE = **60 cột**, smoothing 20, inner 5-fold. Không gọi bộ này là v2.

Minh cung cấp factory, ví dụ `src.features_v2:create_features(seed=123)`, trả về một đối tượng có:

```python
X_train_encoded = encoder.fit_transform(X_train, y_train)
X_valid_encoded = encoder.transform(X_valid)
X_test_encoded = encoder.transform(X_test)
```

Đối tượng phải lưu được bằng joblib, giữ cùng thứ tự cột giữa các lần transform, và trả biến phân loại bằng pandas category. Khi có v2, chạy thí nghiệm mới:

```powershell
python scripts/run_gbdt.py train --device cuda --folds 10 --seeds 42 --feature-factory src.features_v2:create_features --output-dir outputs_v2 --cat-params outputs/tuning/catboost_best.json
```

Không tồn tại module v2 thì lệnh báo lỗi, không âm thầm chuyển về v1. V2 cũng phải chỉ fit từ training fold; không nhận dữ liệu test hay dữ liệu gốc vào bước fit.

## 3. Dự đoán test và xuất submission

File kiểm thử/dự đoán riêng là `scripts/predict_gbdt.py`; file này chỉ gọi bước inference, không gọi train.

```powershell
python scripts/predict_gbdt.py
```

Hoặc dùng checkpoint v2:

```powershell
python scripts/predict_gbdt.py --output-dir outputs_v2
```

Với mỗi mô hình, dự đoán từ tất cả fold/seed được gộp bằng:

```python
test_probability = expit(mean(logit(clip(fold_probability, 1e-6, 1 - 1e-6))))
```

Lưu đủ `outputs/test_<model>.npy` và `test_ids.npy`. Sau đó blend sáu mô hình bằng trọng số đều ở không gian logit, xuất **`submission/submission.csv`** và `submission_metadata.json`. Không chọn trọng số bằng dữ liệu test. Có thể truyền `--weights` cố định theo thứ tự model trong training manifest; bộ trọng số tối ưu hơn cần được kiểm định riêng trên train.

## Kaggle GPU và chạy nhanh

Notebook `notebooks/kaggle_gbdt.ipynb` được tạo bằng `python tools/build_kaggle_notebook.py`, mang theo mã nguồn cần thiết. Bật GPU trong Kaggle, chọn đúng thư mục dataset trong notebook, rồi chạy các cell theo thứ tự: cài dependencies → CatBoost Fold 1 → full CV → inference/submission. Notebook chưa chứa features v2 chưa được bàn giao; sau khi có v2 cần tạo lại notebook.

`--device cuda` bật GPU cho XGBoost/CatBoost. LightGBM mặc định dùng CPU vì wheel/môi trường Kaggle không phải lúc nào cũng hỗ trợ GPU. Chỉ thêm `--lgb-device gpu` hoặc `cuda` khi bản LightGBM được cài có backend tương ứng. Pipeline không âm thầm đổi backend khi lỗi.

Thử nhanh luồng trên dữ liệu train đầy đủ với số vòng nhỏ, trong thư mục riêng:

```powershell
python scripts/run_gbdt.py tune-catboost --device cuda --iterations 50 --early-stopping 10 --output-dir outputs_smoke
python scripts/run_gbdt.py train --device cuda --iterations 50 --early-stopping 10 --folds 2 --output-dir outputs_smoke
python scripts/run_gbdt.py predict --output-dir outputs_smoke --submission-dir submission_smoke
```

Các file trong `outputs_smoke` chỉ để kiểm tra pipeline, không coi là kết quả full-training.

## Kiểm tra đầu ra và tạo bảng kết quả

Sau khi full-training và predict hoàn tất:

```powershell
python tools/summarize_gbdt.py
```

Lệnh này kiểm tra đủ sáu cặp OOF/test, dtype/shape/miền xác suất, đúng thứ tự ID, và công thức blend của CSV. Sau đó tạo `reports/GBDT_RESULTS.md` từ kết quả chạy thực tế. Không tạo báo cáo thành công khi checkpoint hoặc submission chưa hoàn tất.
