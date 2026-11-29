# Kiến trúc mạng neural cho phát hiện gian lận thẻ tín dụng

Tài liệu mô tả mạng neural đang có trong notebook và thiết kế **Wide & Deep kết hợp Residual Network** để nâng cấp nhánh deep learning của dự án. Đầu ra của mạng là xác suất một giao dịch có `is_fraud = 1`.

**Trạng thái:** `TabularResNet` đã có trong [notebook lịch sử](../notebooks/historical_ensemble.ipynb). Wide & Deep bên dưới là thiết kế đề xuất theo [kế hoạch dự án](TASKS.md), chưa được triển khai thành `src/models_dl.py` và chưa được huấn luyện. Điểm Kaggle `0.95030` người dùng báo trước đó không phải kết quả đánh giá mạng đề xuất này.

Các sơ đồ dùng Mermaid, có thể xem trực tiếp trên GitHub hoặc trình đọc Markdown hỗ trợ Mermaid. Ký hiệu `B` là số giao dịch trong một batch; các kích thước trong phần thiết kế mới là cấu hình khởi đầu để thử nghiệm.

## 1. Bài toán và dữ liệu đầu vào

| Thành phần | Quy mô / vai trò |
| --- | --- |
| `data/train.csv` | 699.960 giao dịch, dùng để huấn luyện và chia validation |
| Nhãn `is_fraud` | 11.689 giao dịch dương tính, khoảng 1,67% tập train |
| `data/test.csv` | 299.984 giao dịch, chỉ dùng dự đoán sau khi huấn luyện |
| `id` | Giữ để khớp kết quả với mẫu nộp; không đưa vào mạng |
| Dữ liệu gốc | Không dùng để fit theo yêu cầu hiện tại |
| Đầu ra | Một xác suất `p` cho mỗi giao dịch, không áp ngưỡng thành nhãn 0/1 |

24 đặc trưng gốc gồm 13 biến số, 6 cờ Boolean và 5 biến phân loại. [Bộ đặc trưng v1](../src/features.py) bổ sung 36 cột target encoding, tạo thành 60 cột. Các phép fit, target encoding và lựa chọn cấu hình đều chỉ sử dụng các fold thuộc train.

## 2. Sơ đồ chính: Wide & Deep đề xuất

Mạng gồm hai nhánh cùng nhận thông tin của giao dịch. **Wide** cộng các đóng góp tuyến tính và đóng góp riêng của từng danh mục. **Deep** học biểu diễn embedding và các quan hệ phi tuyến bằng hai khối residual. Hai nhánh cộng ở không gian logit rồi mới qua sigmoid.

```mermaid
flowchart TB
    INPUT["Một batch giao dịch<br/>24 đặc trưng gốc; bỏ id"]

    subgraph PREP["Tiền xử lý theo từng training fold"]
        NUM["13 biến số gốc + 13 biến dẫn xuất<br/>Median imputer + StandardScaler<br/>B x 26"]
        TE["36 target encoding cross-fit<br/>Clip rồi logit rồi StandardScaler<br/>B x 36"]
        FLAGS["6 cờ Boolean<br/>Giữ 0/1; thiếu dùng -1<br/>B x 6"]
        CATS["5 biến phân loại<br/>Mã danh mục học từ training fold<br/>B x 5"]
        DIGITS["30 khóa chữ số hữu hạn<br/>Tách từ 6 biến số thực<br/>B x 30"]
    end

    INPUT --> NUM
    INPUT --> TE
    INPUT --> FLAGS
    INPUT --> CATS
    INPUT --> DIGITS

    NUM --> CONT["Ghép các biến số<br/>26 + 36 + 6 = 68<br/>B x 68"]
    TE --> CONT
    FLAGS --> CONT

    subgraph WIDE["Nhánh Wide: đóng góp trực tiếp"]
        WNUM["Linear 68 → 1"]
        WCAT["5 bảng tra vô hướng<br/>Embedding mỗi danh mục → 1; cộng"]
        WDIG["30 bảng tra vô hướng<br/>Embedding mỗi khóa → 1; cộng"]
        WSUM["Cộng các đóng góp<br/>z_wide: B x 1"]
        WNUM --> WSUM
        WCAT --> WSUM
        WDIG --> WSUM
    end

    subgraph DEEP["Nhánh Deep: embedding và residual"]
        EC["5 categorical embeddings<br/>8 chiều mỗi biến → B x 40"]
        EK["30 digit embeddings<br/>4 chiều mỗi khóa → B x 120"]
        CONCAT["Concatenate<br/>68 + 40 + 120 = 228<br/>B x 228"]
        PROJ["Linear 228 → 256"]
        RB1["Residual Block 1<br/>256 → 256; dropout 0.2"]
        RB2["Residual Block 2<br/>256 → 256; dropout 0.2"]
        HEAD["LayerNorm → SiLU → Linear 256 → 1<br/>z_deep: B x 1"]
        EC --> CONCAT
        EK --> CONCAT
        CONCAT --> PROJ --> RB1 --> RB2 --> HEAD
    end

    CONT --> WNUM
    CATS --> WCAT
    DIGITS --> WDIG
    CONT --> CONCAT
    CATS --> EC
    DIGITS --> EK

    WSUM --> ADD["Cộng hai logit<br/>z = z_wide + z_deep"]
    HEAD --> ADD
    ADD --> PROB["Sigmoid<br/>p = P(is_fraud = 1 | giao dịch)"]
    ADD --> LOSS["Khi train: BCEWithLogitsLoss với nhãn y"]
    PROB --> OUT["Mỗi giao dịch có một xác suất<br/>Ví dụ p = 0.027 nghĩa là 2.7%"]
```

Nhánh Wide tuyến tính theo **đặc trưng đã biến đổi** và cộng theo từng danh mục/khóa. Vì một số biến dẫn xuất là tỷ lệ hoặc tổng nhiều biến, không gọi toàn bộ nhánh này là mô hình thuần cộng tính trên các biến gốc. Các bảng tra vô hướng của Wide được học riêng với embedding nhiều chiều của Deep.

### 2.1. Cách chuẩn bị các nhóm đầu vào

| Nhóm | Thiết kế tiền xử lý | Kích thước khởi đầu |
| --- | --- | ---: |
| Biến số | 13 biến gốc + 13 biến dẫn xuất; đổi vô cực thành thiếu, điền median và chuẩn hóa trên training fold | 26 |
| Target encoding | Inner 5-fold trên outer training fold; clip về `[1e-6, 1-1e-6]`, chuyển logit, rồi chuẩn hóa | 36 |
| Boolean | Giữ 0/1, dùng -1 cho thiếu; không chuẩn hóa | 6 |
| Categorical | `merchant_category`, `card_type`, `auth_method`, `channel`, `device_type`; mỗi biến có embedding 8 chiều | 5 × 8 = 40 |
| Digit keys | 30 khóa hữu hạn, mỗi khóa có embedding 4 chiều | 30 × 4 = 120 |

13 biến dẫn xuất kế thừa hàm `add_nn_extra_features` trong notebook: `amount_to_balance_ratio`, `balance_diff`, `txn_intensity`, `travel_speed_kmh`, `risk_flag_count`, `cvv_plus_disputes`, `log_amount`, `log_distance`, `log_balance`, `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`. Khi triển khai, giữ cách chặn mẫu số và xử lý giá trị không hợp lệ như trong hàm gốc.

30 khóa đưa trực tiếp vào embedding được chọn từ hàm `build_digit_keys`:

- Với 4 cột có hai chữ số thập phân: lấy `__ones`, `__tens`, `__cents`, `__tenths`, `__hundredths`, `__lead` → 24 khóa.
- Với 2 cột có một chữ số thập phân: lấy `__ones`, `__tens`, `__tenths` → 6 khóa.
- 6 khóa `__int` có thể có nhiều giá trị nên chưa đưa trực tiếp vào embedding ở cấu hình đầu tiên. Chúng vẫn đóng góp qua 36 cột target encoding.

Categorical dùng mã riêng cho thiếu và chưa biết; từ điển chỉ học từ training fold. Digit keys có miền giá trị xác định theo phép tách chữ số, với bucket riêng cho thiếu, âm và chưa biết. Không lấy danh mục từ test để mở rộng từ điển.

Đối với target encoding:

$$
t_j = \operatorname{clip}(TE_j, 10^{-6}, 1-10^{-6}),
\qquad u_j = \log\frac{t_j}{1-t_j}.
$$

Scaler được fit trên các giá trị `u_j` cross-fit của training fold. Validation/test chỉ dùng bảng encoding và scaler đã lưu. Khóa chưa thấy được điền bằng prior của training fold. Không đưa nhóm `te_*` qua QuantileTransformer trong thiết kế mới.

### 2.2. Kích thước từng tầng Deep

| Thứ tự | Tầng | Đầu ra |
| ---: | --- | --- |
| 1 | Ghép 26 biến số, 36 logit-TE và 6 cờ Boolean | `(B, 68)` |
| 2 | Ghép 5 categorical embeddings | `(B, 40)` |
| 3 | Ghép 30 digit embeddings | `(B, 120)` |
| 4 | Concatenate ba nhóm | `(B, 228)` |
| 5 | Linear `228 → 256` | `(B, 256)` |
| 6 | Residual Block 1 | `(B, 256)` |
| 7 | Residual Block 2 | `(B, 256)` |
| 8 | LayerNorm → SiLU → Linear `256 → 1` | `(B, 1)` |
| 9 | Cộng logit Wide và Deep | `(B, 1)` |
| 10 | Sigmoid khi dự đoán | `(B,)` sau khi bỏ chiều cuối |

Kích thước 228 áp dụng cho cấu hình tương thích v1 vừa mô tả. Khi Minh bàn giao features v2, số biến số và số TE được lấy từ schema thực tế; tính lại kích thước đầu vào thay vì cố định mạng vào 60 hoặc 73 cột. Không tự gọi bộ đặc trưng mở rộng này là features v2 đã được chốt.

## 3. Bên trong một Residual Block

Khối bên dưới giữ cấu trúc `ResBlock` đang có trong notebook: hai lớp Linear, hai LayerNorm và một Dropout. Đường tắt giữ nguyên vector đầu vào để cộng với phần biến đổi mà mạng học được.

```mermaid
flowchart LR
    H["h<br/>B x 256"] --> LN1["LayerNorm 256"]
    LN1 --> A1["SiLU"]
    A1 --> L1["Linear 256 → 256"]
    L1 --> LN2["LayerNorm 256"]
    LN2 --> A2["SiLU"]
    A2 --> DROP["Dropout 0.2"]
    DROP --> L2["Linear 256 → 256"]
    L2 --> SUM["Cộng"]
    H -->|"Skip connection"| SUM
    SUM --> HNEXT["h mới = h + F(h)<br/>B x 256"]
```

Đây là cấu trúc pre-norm: LayerNorm đứng trước phép biến đổi Linear của từng nhánh con. Hai block đều giữ chiều 256 nên đường tắt không cần lớp đổi kích thước.

Với `x` là vector 68 biến số/cờ, `c_j` là mã categorical và `k_r` là digit key, logit tổng có dạng:

$$
z_{wide} = b + w^T x + \sum_{j=1}^{5} a_j(c_j) + \sum_{r=1}^{30} b_r(k_r),
\qquad z = z_{wide} + z_{deep}.
$$

Ở đây `a_j` và `b_r` là bảng tra một chiều có tham số học được; `z_deep` là đầu ra của hai residual block và prediction head.

## 4. Mạng đang có: TabularResNet trong notebook

Phần này mô tả đúng các lớp `TabularResNet`, `ResBlock` và hàm `train_predict_nn` trong [historical_ensemble.ipynb](../notebooks/historical_ensemble.ipynb), làm mốc so sánh với thiết kế mới.

```mermaid
flowchart TB
    V1["60 cột v1<br/>24 cột gốc + 36 target encoding"]
    V1 --> EXTRA["Thêm 13 biến dẫn xuất<br/>Tổng 73 cột"]
    EXTRA --> NUM["62 biến liên tục<br/>13 số gốc + 36 TE + 13 dẫn xuất"]
    EXTRA --> BOOL["6 cờ Boolean"]
    EXTRA --> CAT["5 biến categorical"]
    NUM --> IMP["Median imputer"]
    IMP --> QT["QuantileTransformer<br/>Phân phối normal; tối đa 2000 quantile"]
    CAT --> EMB["5 embedding<br/>Tổng số chiều là E_cat"]
    QT --> JOIN["Concatenate<br/>62 + 6 + E_cat"]
    BOOL --> JOIN
    EMB --> JOIN
    JOIN --> PROJ["Linear → 256"]
    PROJ --> R1["Residual Block 1: 256 → 256"]
    R1 --> R2["Residual Block 2: 256 → 256"]
    R2 --> HEAD["LayerNorm → SiLU → Linear 256 → 1"]
    HEAD --> LOGIT["Một logit cho mỗi giao dịch"]
    LOGIT --> LOSS["Train: BCEWithLogitsLoss"]
    LOGIT --> SIG["Dự đoán: Sigmoid → xác suất"]
```

Trong mã cũ, `card` là số hàng của từng bảng embedding và `embedding_dim = min(16, max(4, (card + 1) // 2))`; `E_cat` là tổng các chiều embedding. Mạng dùng width 256, dropout 0,2, batch size 2.048, AdamW với learning rate `1.5e-3`, weight decay `1e-4`, CosineAnnealingLR và tối đa 25 epoch; lưu trọng số epoch có ROC-AUC validation tốt nhất.

Thiết kế mới bổ sung nhánh Wide và embedding cho digit keys, đồng thời tách tiền xử lý target encoding khỏi các biến liên tục khác. Đây là những thay đổi cần kiểm tra bằng ablation, chưa phải cam kết cải thiện ROC-AUC.

## 5. Huấn luyện và kiểm định theo fold

```mermaid
flowchart TB
    TRAIN["Chỉ data/train.csv<br/>X: bỏ id và is_fraud; y: is_fraud"]
    TRAIN --> SPLIT["StratifiedKFold<br/>10 fold; seed 42"]
    SPLIT --> T["Outer training fold T"]
    SPLIT --> V["Outer validation fold V"]
    T --> INNER["Inner 5-fold trong T<br/>Tạo target encoding cross-fit cho T"]
    T --> FIT["Fit bảng TE toàn T và từ điển categorical<br/>Fit imputer/scaler trên đặc trưng train"]
    INNER --> TENSOR["Tạo tensor train"]
    FIT --> TENSOR
    V --> TRANS["Chỉ transform V bằng bộ xử lý của T"]
    FIT --> TRANS
    TENSOR --> MODEL["Huấn luyện Wide & Deep<br/>BCEWithLogitsLoss + AdamW"]
    TRANS --> VAL["Đánh giá ROC-AUC validation<br/>Chọn checkpoint và early stopping"]
    MODEL --> VAL
    VAL --> SAVE["Lưu trọng số + toàn bộ tiền xử lý của fold"]
    SAVE --> OOF["Dự đoán V bằng checkpoint tốt nhất<br/>Ghi về đúng vị trí OOF"]
    OOF --> DONE["Lặp đủ fold<br/>Mỗi dòng train có một dự đoán OOF mỗi seed"]
```

**Quy tắc chống leakage:** một dòng train không được dùng nhãn của chính nó để tạo target encoding đầu vào cho nó. Nhãn validation chỉ được dùng để đánh giá và chọn checkpoint; không đưa vào bảng TE hay fit imputer/scaler. `test.csv` và dữ liệu gốc không tham gia luồng huấn luyện này.

Cấu hình thử nghiệm đầu tiên cho Wide & Deep:

| Thành phần | Giá trị đề xuất |
| --- | --- |
| Cross-validation | 10-fold, seed 42; hoặc 5-fold × seeds 42, 2024, 2026 |
| Hidden width / số residual block | 256 / 2 |
| Embedding categorical / digit | 8 / 4 chiều mỗi biến hoặc khóa |
| Dropout | 0,2 |
| Batch size | 2.048, điều chỉnh theo bộ nhớ GPU |
| Optimizer | AdamW, learning rate `1.5e-3`, weight decay `1e-4` |
| Scheduler | CosineAnnealingLR theo ngân sách epoch đã chọn |
| Ngân sách epoch | Tối đa 50; early stopping sau 5 epoch không tăng validation ROC-AUC |
| Loss | BCEWithLogitsLoss, đầu vào là logit thô |
| Theo dõi | ROC-AUC chính; thêm average precision, log loss và Brier score |

Khi train, không áp sigmoid trước `BCEWithLogitsLoss`; hàm loss đã xử lý phép biến đổi tương ứng một cách ổn định số học. Cấu hình khởi đầu dùng loss không gán trọng số lớp và batch theo phân bố tự nhiên. Nếu thử `pos_weight` hoặc oversampling, cần đánh giá lại hiệu chỉnh xác suất bằng dự đoán ngoài fold.

Do tỷ lệ gian lận thấp, accuracy không phải tiêu chí chọn mạng. Chất lượng được kiểm tra bằng OOF; các lựa chọn đã tối ưu trên OOF không được mô tả là kết quả kiểm định độc lập. Nếu thêm neural vào ensemble GBDT, chọn trọng số bằng dữ liệu train/OOF với đánh giá meta-CV phù hợp, không dùng test hoặc điểm leaderboard để fit trọng số.

## 6. Inference và xuất xác suất đúng mẫu nộp

```mermaid
flowchart LR
    TEST["data/test.csv<br/>Giữ riêng id; bỏ id khỏi input"]
    TEST --> PREP["Với từng fold/seed<br/>Nạp tiền xử lý đã lưu; chỉ transform"]
    PREP --> NN["Nạp checkpoint Wide & Deep<br/>eval mode; tắt dropout; không gradient"]
    NN --> Z["Logit dự đoán của từng fold/seed"]
    Z --> MEAN["Lấy trung bình logit theo từng giao dịch"]
    MEAN --> SIG["Sigmoid → xác suất test"]
    SIG --> NPY["outputs/test_nn_v2.npy<br/>float64; shape 299984"]
    SIG --> CSV["Ghép id theo sample_submission.csv<br/>Ghi CSV có cột id,is_fraud"]
```

Với `M` checkpoint từ các fold và seed, mạng trả logit `z_m(x)` thì xác suất cuối là:

$$
\hat p(x) = \sigma\left(\frac{1}{M}\sum_{m=1}^{M} z_m(x)\right).
$$

Nếu chỉ lưu xác suất từng fold, áp dụng `logit(clip(p_m))`, lấy trung bình rồi sigmoid. Không lấy trung bình xác suất trước khi chuyển logit. Với nhiều seed, dự đoán OOF của một dòng chỉ tổng hợp từ những checkpoint không huấn luyện trên dòng đó.

Các đầu ra dự kiến sau khi thực sự triển khai và huấn luyện thiết kế mới:

| Tệp | Nội dung |
| --- | --- |
| `outputs/oof_nn_v2.npy` | Xác suất ngoài fold, `float64`, shape `(699960,)`, khớp thứ tự train |
| `outputs/test_nn_v2.npy` | Xác suất test gộp trong không gian logit, `float64`, shape `(299984,)` |
| `outputs/dl/folds/seed_42/fold_01/` | Trọng số mạng, schema đầu vào, từ điển, imputer/scaler và bảng TE của một fold; lặp tương tự cho các fold khác |
| `submission/neural/submission.csv` | Bản nộp riêng của mạng neural để so sánh, cùng cấu trúc với file mẫu |

Tên `nn_v2` ở đây là hợp đồng đầu ra dự kiến trong kế hoạch, không hàm ý các tệp này đã có. Chỉ đưa kết quả mới vào `submission/submission.csv` sau khi đã lựa chọn bản nộp; giữ bản GBDT hiện tại khi thực nghiệm mạng riêng.

CSV phải có đúng header `id,is_fraud`, đủ 299.984 dòng và khớp ID/thứ tự của `data/sample_submission.csv`. Cột `is_fraud` chứa xác suất thập phân trong `(0, 1)`, không nhân 100, không ghi ký hiệu phần trăm và không áp ngưỡng 0,5. Ví dụ xác suất `0.027` được ghi là `0.027`.

## 7. Lộ trình kiểm chứng thiết kế

1. Tái lập TabularResNet trên cùng một bộ chia fold và cách fit tiền xử lý chỉ từ train.
2. Thử lần lượt logit-TE, nhánh Wide và digit embeddings; giữ chung fold/ngân sách huấn luyện để đo tác động từng thay đổi.
3. Chốt cấu hình theo kết quả train/validation rồi chạy full CV, xuất OOF và test cùng metadata.
4. Đánh giá cả mạng đơn lẻ và mức đóng góp vào ensemble GBDT; chỉ giữ thay đổi có bằng chứng cải thiện.

PLR numerical embeddings hoặc TabM trong kế hoạch là hướng thử nghiệm sau, chưa nằm trong sơ đồ triển khai đầu tiên này.

## 8. Mã nguồn và tài liệu đối chiếu

- [Notebook lịch sử: TabularResNet, ResBlock, train_predict_nn và add_nn_extra_features](../notebooks/historical_ensemble.ipynb).
- [Feature pipeline: nhóm cột, 36 digit keys và cross-fitted target encoding](../src/features.py).
- [Kiến trúc tổng thể của dự án](ARCHITECTURE.md).
- [Kế hoạch nâng cấp Deep Learning và tích hợp ensemble](TASKS.md).
- [Kết quả bộ GBDT hiện có](../reports/GBDT_RESULTS.md).
