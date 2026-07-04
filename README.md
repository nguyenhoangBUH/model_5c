🏦 Chấm điểm Rủi ro Tín dụng theo mô hình 5C

Ứng dụng Streamlit chuyển thể từ notebook model_5c.ipynb. Ứng dụng huấn luyện một
mô hình Logistic Regression (scikit-learn) để dự báo xác suất vỡ nợ (biến mục
tiêu PD) dựa trên khảo sát tín dụng theo khung 5C:

Nhóm biếnÝ nghĩaCác cộtTCTư cách người vay (Character)TC1–TC5NLNăng lực trả nợ (Capacity)NL1–NL4DKĐiều kiện (Conditions)DK1–DK5TRONGVốn (Capital)V1–V6TSTài sản đảm bảo (Collateral)TS1–TS4

Biến mục tiêu: PD (0 = không rủi ro, 1 = có rủi ro vỡ nợ).


Ghi chú: cột NN và cột thời gian trong file dữ liệu gốc không được notebook
đưa vào tập biến huấn luyện, nên ứng dụng cũng không sử dụng hai cột này.



Cài đặt

đậppip install -r requirements.txt

Chạy ứng dụng

đậpstreamlit run app.py


Khuyến nghị dùng Streamlit bản mới (>= 1.38) để có đầy đủ các tính năng layout
(container động, st.metric, st.form...). Một số tính năng mới hơn như
st.container(horizontal=True) hoặc st.space có thể yêu cầu bản Streamlit
mới nhất nếu bạn muốn tùy biến thêm bố cục.



Cấu trúc file dữ liệu đầu vào

File CSV cần có (giống 5c.csv), khuyến khích encoding latin-1:


24 cột biến đầu vào: TC1..TC5, NL1..NL4, DK1..DK5, V1..V6, TS1..TS4 (giá trị số,
thang điểm khảo sát, ví dụ 1–5).
1 cột mục tiêu: PD (0/1).
Các cột khác (ví dụ cột thời gian, NN) có thể tồn tại nhưng sẽ bị bỏ qua.


Mô tả các tab


⚙️ Sidebar — Cấu hình & Tải dữ liệu: tải file CSV, chọn tỷ lệ test/train,
random state, và các tham số nâng cao của Logistic Regression (C, max_iter,
solver, random_state). Nút "🚀 Huấn luyện mô hình" là nơi duy nhất kích hoạt
huấn luyện.
📊 Tổng quan dữ liệu: kích thước dữ liệu, xem nhanh dữ liệu thô, thống kê mô
tả cho các biến X và PD.
📈 Trực quan hóa dữ liệu: biểu đồ phân phối biến mục tiêu PD và các biến đầu
vào (chọn qua multiselect vì có tới 24 biến).
🧪 Kết quả huấn luyện & kiểm định mô hình: Accuracy, Precision, Recall,
F1-score, ROC-AUC, ma trận nhầm lẫn, đường cong ROC và classification report chi
tiết — tái hiện đúng bước kiểm định trong notebook.
🔮 Sử dụng mô hình: dự báo cho một hồ sơ mới (nhập tay từng biến) hoặc dự báo
hàng loạt bằng cách tải lên file CSV có đúng cấu trúc 24 biến đầu vào, sau đó
xuất kết quả ra CSV.


Ghi chú kỹ thuật


Notebook gốc không sử dụng scaler/encoder nào (dữ liệu đầu vào đã ở dạng số thang
điểm), nên ứng dụng cũng không áp dụng bước tiền xử lý dữ liệu nào ngoài việc chọn
đúng tập biến X.
Notebook không đặt random_state cố định cho mô hình Logistic Regression; ứng
dụng thêm tham số này (mặc định 42) để đảm bảo kết quả có thể tái lập giữa các
lần huấn luyện.
Mô hình và kết quả huấn luyện được lưu trong st.session_state để không phải
huấn luyện lại khi chuyển qua các tab khác.
