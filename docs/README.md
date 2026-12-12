# Báo cáo Bài tập lớn (LaTeX — Mẫu FJCAI 2027 / IEEEtran)

Thư mục `docs/` chứa khung báo cáo LaTeX chuẩn hóa theo mẫu **FJCAI 2027 (`IEEEtran.cls`)** có hỗ trợ tiếng Việt UTF-8, được tách thành từng phần nhỏ để các thành viên trong nhóm dễ dàng chỉnh sửa qua Git mà không bị xung đột (merge conflict).

## Cấu trúc thư mục

```text
docs/
├── IEEEtran.cls                 # Class định dạng của hội nghị (KHÔNG SỬA)
├── main.tex                     # File chính (tiêu đề, tác giả, tóm tắt, tài liệu tham khảo)
├── figures/                     # Đặt các hình ảnh/biểu đồ (.png, .pdf, .jpg) tại đây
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

## Các mục cần nhóm bổ sung (`[TODO]`)

- **`main.tex`**: Cập nhật họ tên đầy đủ, khoa/trường, email của 3 thành viên và tên giảng viên hướng dẫn.
- **Minh**: *(Đã hoàn thành chi tiết phần dữ liệu/đặc trưng `v2`, mô hình `ebm` (`v0→v3`), `spline_lr` (`v0→v4`) và biểu đồ `docs/figures/minh_additive_analysis.png`)*.
- **Tường**: *(Đã hoàn thành chi tiết phần GBDT nông và biểu đồ `docs/figures/tuong_gbdt_analysis.png`)*.
- **Tùng**: Cập nhật kiến trúc `nn_v2`, kết quả `nn_v2` và kết quả `Meta-Stacking` cuối cùng vào Bảng 1 (`sections/04_thuc_nghiem.tex`) và `sections/05_ket_luan.tex`.
