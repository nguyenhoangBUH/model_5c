# Ứng Dụng Dự Báo Rủi Ro Bằng Thuật Toán Logistic Regression

Ứng dụng web này được chuyển đổi tự động từ quy trình huấn luyện Machine Learning trong tệp notebook `model_5c.ipynb`. Hệ thống sử dụng mô hình hồi quy Logistic (Logistic Regression) để phân loại và dự báo xác suất xảy ra rủi ro dựa trên bộ 24 chỉ tiêu đầu vào.

## Tính Năng Chính
- **Cấu hình động:** Cho phép tùy chỉnh các siêu tham số của mô hình Logistic Regression (C, Penalty, Solver) ngay trên giao diện Sidebar.
- **Quản lý dữ liệu:** Xem trước dữ liệu thô, kiểm tra số liệu thống kê mô tả của các biến tính năng.
- **Trực quan hóa:** Biểu đồ phân phối biến mục tiêu (Rủi ro / Không rủi ro) và các chỉ tiêu liên quan trực quan bằng Plotly.
- **Đánh giá mô hình:** Tái hiện Ma trận nhầm lẫn (Confusion Matrix) và cung cấp các chỉ số đo lường (Accuracy, Precision, Recall, F1-score).
- **Trình dự báo kép:** Hỗ trợ nhập liệu thủ công từng biến hoặc tải tệp CSV hàng loạt để tính toán xác suất rủi ro.

## Hướng Dẫn Cài Đặt & Chạy Ứng Dụng

1. **Cài đặt thư viện phụ thuộc:**
   ```bash
   pip install -r requirements.txt
