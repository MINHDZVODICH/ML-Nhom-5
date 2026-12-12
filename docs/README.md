# Báo cáo Bài tập lớn (LaTeX — Mẫu FJCAI 2027 / IEEEtran)

Thư mục `docs/` chứa khung báo cáo LaTeX chuẩn hóa theo mẫu **FJCAI 2027 (`IEEEtran.cls`)** có hỗ trợ tiếng Việt UTF-8, được tách thành từng phần nhỏ để các thành viên trong nhóm dễ dàng chỉnh sửa qua Git mà không bị xung đột (merge conflict).

## Cấu trúc thư mục

```text
docs/
├── IEEEtran.cls                 # Class định dạng của hội nghị (KHÔNG SỬA)
├── main.tex                     # File chính (tiêu đề, tác giả, tóm tắt, tài liệu tham khảo)
├── figures/                     # Hình ảnh/biểu đồ (.png) phục vụ báo cáo
│   ├── minh_additive_analysis.png
│   ├── tuong_gbdt_analysis.png
│   ├── stacking_correlation.png
│   └── stacking_calibration_pr.png
└── sections/
    ├── 01_gioi_thieu.tex        # Phần 1: Mở đầu
    ├── 02_du_lieu_dac_trung.tex # Phần 2: Dữ liệu & Kỹ thuật đặc trưng
    ├── 03_phuong_phap.tex       # Phần 3: Phương pháp & Kiến trúc 6 mô hình + Stacking
    ├── 04_thuc_nghiem.tex       # Phần 4: Thực nghiệm, bảng kết quả & phân tích
    └── 05_ket_luan.tex          # Phần 5: Kết luận & Hướng phát triển
```

## Cách biên dịch (Overleaf)

1. Nén toàn bộ thư mục `docs/` thành `.zip` (hoặc đồng bộ trực tiếp repo GitHub với Overleaf).
2. Trong Overleaf, chọn **Menu → Compiler → pdfLaTeX** và đặt **Main document** là `main.tex`.
3. Nhấn **Recompile** để xuất file PDF.

## Tiến độ hoàn thiện báo cáo

- **`main.tex`**: *(Đã cập nhật họ tên, mã sinh viên của 3 thành viên — Đoàn Anh Minh `24021565`, Nguyễn Xuân Tường `24021669`, Hoàng Lâm Tùng `24021661` — và giảng viên hướng dẫn `TS. Lê Đức Trọng`. Có thể bổ sung thêm tên Khoa/Trường cụ thể nếu cần).*
- **Minh**: *(Đã hoàn thành chi tiết phần dữ liệu/đặc trưng `v2`, mô hình `ebm` (`v0→v3`), `spline_lr` (`v0→v4`) và biểu đồ `docs/figures/minh_additive_analysis.png`).*
- **Tường**: *(Đã hoàn thành chi tiết phần GBDT nông và biểu đồ `docs/figures/tuong_gbdt_analysis.png`).*
- **Tùng**: *(Đã hoàn thành kiến trúc & kết quả `nn_v2` (`v0→v1`), chạy đánh giá 6 mô hình và `Meta-Stacking` (`Nested-CV ROC-AUC = 0.950930`, `SLSQP OOF = 0.950989`, `LogLoss = 0.044124`, `PR-AUC = 0.53279`), cập nhật trọng số vào `sections/03_phuong_phap.tex`, Bảng 1 & Mục 4.7 trong `sections/04_thuc_nghiem.tex`, biểu đồ `docs/figures/stacking_correlation.png`, `docs/figures/stacking_calibration_pr.png` và kết luận tại `sections/05_ket_luan.tex`).*
- **Ghi chú nộp Kaggle**: *(Đã xuất `submission.csv` từ tổ hợp 6 mô hình; nếu nộp lên Kaggle có thể bổ sung thêm điểm Kaggle Leaderboard công khai vào `sections/05_ket_luan.tex`).*
