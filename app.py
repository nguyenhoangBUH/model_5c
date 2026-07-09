import io

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

# =============================================================================
# CẤU HÌNH TRANG (phải là lệnh Streamlit đầu tiên)
# =============================================================================
st.set_page_config(
    layout="wide",
    page_title="Chấm điểm rủi ro tín dụng 5C  -   siuuuuuuu",
    page_icon="🏦",
)

# =============================================================================
# HẰNG SỐ NGHIỆP VỤ — suy ra từ notebook (model_5c.ipynb)
# =============================================================================
FEATURE_COLUMNS = [
    "TC1", "TC2", "TC3", "TC4", "TC5",
    "NL1", "NL2", "NL3", "NL4",
    "DK1", "DK2", "DK3", "DK4", "DK5",
    "V1", "V2", "V3", "V4", "V5", "V6",
    "TS1", "TS2", "TS3", "TS4",
]
TARGET_COLUMN = "PD"
REQUIRED_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]

# Nhóm biến 5C (Tư Cách, Năng Lực, Điều Kiện, Vốn, Tài Sản) — chỉ để chú giải giao diện
FEATURE_GROUPS = {
    "TC": "Tư cách người vay (Character)",
    "NL": "Năng lực trả nợ (Capacity)",
    "DK": "Điều kiện (Conditions)",
    "V": "Vốn (Capital)",
    "TS": "Tài sản đảm bảo (Collateral)",
}


def _group_of(col: str) -> str:
    for prefix in ("TC", "NL", "DK", "TS"):
        if col.startswith(prefix):
            return prefix
    if col.startswith("V"):
        return "V"
    return col


# =============================================================================
# HÀM NẠP DỮ LIỆU DÙNG CHUNG (cache theo bytes để hashable)
# =============================================================================
@st.cache_data(show_spinner="Đang nạp dữ liệu...")
def load_data(file_bytes: bytes) -> pd.DataFrame:
    """Nạp dữ liệu CSV giống notebook (encoding latin-1) và trả về DataFrame."""
    df = pd.read_csv(io.BytesIO(file_bytes), encoding="latin-1")
    df.columns = [c.strip() for c in df.columns]
    return df


def validate_columns(df: pd.DataFrame):
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    return missing


# =============================================================================
# THÀNH PHẦN 1: SIDEBAR — VÙNG CẤU HÌNH
# =============================================================================
with st.sidebar:
    st.header("⚙️ Cấu hình & Tải dữ liệu")

    uploaded_file = st.file_uploader(
        "Tải lên dữ liệu khảo sát (CSV)",
        type=["csv"],
        help="File CSV chứa các biến khảo sát 5C (TC1-5, NL1-4, DK1-5, V1-6, TS1-4) và cột mục tiêu PD, giống cấu trúc file 5c.csv.",
    )

    # Chỉ có 1 thuật toán duy nhất trong notebook (Logistic Regression) -> không cần selectbox chọn mô hình

    st.subheader("Tham số mô hình AI")

    test_size = st.slider(
        "Tỷ lệ dữ liệu kiểm tra (test size)",
        min_value=0.1,
        max_value=0.5,
        value=0.2,
        step=0.05,
        help="Tỷ lệ dữ liệu dùng để kiểm định mô hình (giống train_test_split trong notebook, mặc định 0.2).",
    )

    split_random_state = st.number_input(
        "Random state (chia dữ liệu)",
        min_value=0,
        max_value=9999,
        value=32,
        step=1,
        help="Seed để chia tập train/test, giống notebook (random_state=32) để tái lập kết quả.",
    )

    with st.expander("Tham số nâng cao của Logistic Regression"):
        C_value = st.number_input(
            "C (độ điều chuẩn nghịch - Inverse of regularization strength)",
            min_value=0.01,
            max_value=100.0,
            value=1.0,
            step=0.1,
            help="Giá trị C nhỏ hơn -> điều chuẩn mạnh hơn. Notebook dùng giá trị mặc định của scikit-learn (C=1.0).",
        )
        max_iter = st.number_input(
            "max_iter (số vòng lặp tối đa)",
            min_value=50,
            max_value=2000,
            value=100,
            step=50,
            help="Số vòng lặp tối đa để thuật toán hội tụ. Mặc định scikit-learn là 100.",
        )
        solver = st.selectbox(
            "solver",
            options=["lbfgs", "liblinear", "newton-cg", "sag", "saga"],
            index=0,
            help="Thuật toán tối ưu cho Logistic Regression. Notebook dùng mặc định của scikit-learn (lbfgs).",
        )
        model_random_state = st.number_input(
            "Random state (mô hình)",
            min_value=0,
            max_value=9999,
            value=42,
            step=1,
            help="Seed cho mô hình để đảm bảo tái lập được kết quả (notebook không đặt seed cho mô hình).",
        )

    st.divider()
    train_clicked = st.button(
        "🚀 Huấn luyện mô hình",
        type="primary",
        use_container_width=True,
    )

# =============================================================================
# THÀNH PHẦN 2: HEADER — VÙNG ĐỊNH HƯỚNG
# =============================================================================
st.title("🏦 Chấm điểm Rủi ro Tín dụng theo mô hình 5C")
st.caption(
    "Ứng dụng huấn luyện và sử dụng mô hình **Logistic Regression** để dự báo xác suất "
    "vỡ nợ (PD) dựa trên khảo sát 5C: Tư cách (TC), Năng lực (NL), Điều kiện (DK), "
    "Vốn (V) và Tài sản đảm bảo (TS). Hãy tải lên file CSV dữ liệu khảo sát ở thanh bên."
)

if uploaded_file is None:
    st.info("👈 Vui lòng tải lên file dữ liệu CSV ở thanh bên để bắt đầu.")
    st.stop()

file_bytes = uploaded_file.getvalue()

try:
    df = load_data(file_bytes)
except Exception as e:
    st.error(f"Không thể đọc file dữ liệu. Vui lòng kiểm tra định dạng CSV. Chi tiết lỗi: {e}")
    st.stop()

if df.empty:
    st.error("File dữ liệu rỗng. Vui lòng tải lên file khác.")
    st.stop()

missing_cols = validate_columns(df)
if missing_cols:
    st.error(
        "File dữ liệu thiếu các cột bắt buộc: " + ", ".join(missing_cols) +
        ". Vui lòng tải lên file đúng cấu trúc (giống 5c.csv)."
    )
    st.stop()

st.caption(f"📁 Đang dùng tệp: **{uploaded_file.name}**")
st.caption(
    f"Số dòng: **{df.shape[0]}** · Số cột: **{df.shape[1]}** · "
    f"Số biến đầu vào: **{len(FEATURE_COLUMNS)}** · Phân phối PD: "
    f"{df[TARGET_COLUMN].value_counts().to_dict()}"
)
st.divider()

# =============================================================================
# KHỐI HUẤN LUYỆN — chạy khi bấm nút, lưu kết quả vào session_state
# =============================================================================
if train_clicked:
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=int(split_random_state)
    )

    model = LogisticRegression(
        C=C_value,
        max_iter=int(max_iter),
        solver=solver,
        random_state=int(model_random_state),
    )
    model.fit(X_train, y_train)

    yhat_test = model.predict(X_test)
    yproba_test = (
        model.predict_proba(X_test)[:, 1]
        if hasattr(model, "predict_proba")
        else None
    )

    st.session_state["model"] = model
    st.session_state["preprocessor"] = None  # Notebook không dùng scaler/encoder
    st.session_state["feature_columns"] = FEATURE_COLUMNS
    st.session_state["results"] = {
        "X_test": X_test,
        "y_test": y_test,
        "yhat_test": yhat_test,
        "yproba_test": yproba_test,
    }
    st.success("✅ Huấn luyện mô hình thành công! Xem kết quả ở tab 'Kết quả huấn luyện & kiểm định'.")

# =============================================================================
# VÙNG CHÍNH — TABS
# =============================================================================
tab_overview, tab_viz, tab_results, tab_usage = st.tabs(
    ["📊 Tổng quan dữ liệu", "📈 Trực quan hóa dữ liệu", "🧪 Kết quả huấn luyện & kiểm định", "🔮 Sử dụng mô hình"]
)

# -----------------------------------------------------------------------
# THÀNH PHẦN 3: TAB TỔNG QUAN DỮ LIỆU
# -----------------------------------------------------------------------
with tab_overview:
    st.subheader("Tổng quan dữ liệu")

    file_size_mb = len(file_bytes) / (1024 * 1024)
    c1, c2, c3 = st.columns(3)
    c1.metric("Số dòng", f"{df.shape[0]}")
    c2.metric("Số cột", f"{df.shape[1]}")
    c3.metric("Dung lượng tệp", f"{file_size_mb:.3f} MB")

    st.markdown("**Xem dữ liệu thô**")
    with st.container(height=300):
        st.dataframe(df.head(20), use_container_width=True)

    st.markdown("**Thống kê mô tả các biến của mô hình (X và PD)**")
    st.dataframe(df[REQUIRED_COLUMNS].describe(), use_container_width=True)

# -----------------------------------------------------------------------
# THÀNH PHẦN 4: TAB TRỰC QUAN HÓA DỮ LIỆU
# -----------------------------------------------------------------------
with tab_viz:
    st.subheader("Trực quan hóa dữ liệu")

    other_features = FEATURE_COLUMNS  # 24 biến -> quá nhiều, cần multiselect
    default_features = other_features[:3]  # 3 biến ưu tiên + biến mục tiêu = 4 biểu đồ

    selected_features = st.multiselect(
        "Chọn biến đầu vào để trực quan hóa cùng biến mục tiêu (PD)",
        options=other_features,
        default=default_features,
        help="Biến mục tiêu (PD) luôn được hiển thị trước. Chọn tối đa các biến bạn muốn xem thêm.",
    )

    plot_vars = [TARGET_COLUMN] + selected_features

    def render_bar(col: str):
        counts = df[col].value_counts().sort_index().reset_index()
        counts.columns = [col, "Số lượng"]
        title = "Phân phối lớp mục tiêu (PD)" if col == TARGET_COLUMN else f"Phân phối biến {col}"
        fig = px.bar(counts, x=col, y="Số lượng", title=title)
        fig.update_layout(height=320)
        st.plotly_chart(fig, use_container_width=True)

    if not plot_vars:
        st.info("Vui lòng chọn ít nhất một biến để trực quan hóa.")
    else:
        for i in range(0, len(plot_vars), 2):
            row_vars = plot_vars[i:i + 2]
            cols = st.columns(2)
            for col_widget, var in zip(cols, row_vars):
                with col_widget:
                    render_bar(var)

# -----------------------------------------------------------------------
# THÀNH PHẦN 5: TAB KẾT QUẢ HUẤN LUYỆN & KIỂM ĐỊNH
# -----------------------------------------------------------------------
with tab_results:
    st.subheader("Kết quả huấn luyện & kiểm định mô hình")

    if "results" not in st.session_state:
        st.info("👈 Vui lòng bấm nút 'Huấn luyện mô hình' ở thanh bên để xem kết quả.")
    else:
        res = st.session_state["results"]
        y_test = res["y_test"]
        yhat_test = res["yhat_test"]
        yproba_test = res["yproba_test"]

        acc = accuracy_score(y_test, yhat_test)
        prec = precision_score(y_test, yhat_test, zero_division=0)
        rec = recall_score(y_test, yhat_test, zero_division=0)
        f1 = f1_score(y_test, yhat_test, zero_division=0)
        auc = roc_auc_score(y_test, yproba_test) if yproba_test is not None else None

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Accuracy", f"{acc:.2%}")
        m2.metric("Precision", f"{prec:.2%}")
        m3.metric("Recall", f"{rec:.2%}")
        m4.metric("F1-score", f"{f1:.2%}")
        m5.metric("ROC-AUC", f"{auc:.2%}" if auc is not None else "N/A")

        col_cm, col_roc = st.columns(2)
        with col_cm:
            cm = confusion_matrix(y_test, yhat_test)
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                x=["Dự báo: 0", "Dự báo: 1"],
                y=["Thực tế: 0", "Thực tế: 1"],
                color_continuous_scale="Blues",
                title="Ma trận nhầm lẫn (Confusion Matrix)",
            )
            fig_cm.update_layout(height=360)
            st.plotly_chart(fig_cm, use_container_width=True)

        with col_roc:
            if yproba_test is not None:
                fpr, tpr, _ = roc_curve(y_test, yproba_test)
                fig_roc = go.Figure()
                fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name="ROC"))
                fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Ngẫu nhiên", line=dict(dash="dash")))
                fig_roc.update_layout(title="Đường cong ROC", xaxis_title="FPR", yaxis_title="TPR", height=360)
                st.plotly_chart(fig_roc, use_container_width=True)
            else:
                st.info("Mô hình không hỗ trợ predict_proba nên không thể vẽ ROC.")

        st.markdown("**Báo cáo phân loại chi tiết (Classification report)**")
        report_dict = classification_report(y_test, yhat_test, output_dict=True, zero_division=0)
        report_df = pd.DataFrame(report_dict).transpose()
        st.dataframe(report_df, use_container_width=True)

# -----------------------------------------------------------------------
# THÀNH PHẦN 6: TAB SỬ DỤNG MÔ HÌNH
# -----------------------------------------------------------------------
with tab_usage:
    st.subheader("Sử dụng mô hình để dự báo")

    if "model" not in st.session_state:
        st.info("👈 Vui lòng bấm nút 'Huấn luyện mô hình' ở thanh bên trước khi dự báo.")
    else:
        model = st.session_state["model"]
        feature_columns = st.session_state["feature_columns"]

        mode = st.radio(
            "Chọn cách nhập dữ liệu",
            options=["Nhập trực tiếp", "Tải file dữ liệu mới"],
            horizontal=True,
        )

        if mode == "Nhập trực tiếp":
            with st.form("manual_predict_form"):
                st.caption("Nhập điểm khảo sát cho từng biến (thang điểm theo dữ liệu gốc).")
                input_values = {}
                cols_cycle = st.columns(4)
                for i, feat in enumerate(feature_columns):
                    col_min = int(df[feat].min())
                    col_max = int(df[feat].max())
                    col_median = int(df[feat].median())
                    with cols_cycle[i % 4]:
                        input_values[feat] = st.number_input(
                            feat,
                            min_value=col_min,
                            max_value=col_max,
                            value=col_median,
                            step=1,
                            help=f"Nhóm: {FEATURE_GROUPS.get(_group_of(feat), feat)}. Khoảng giá trị dữ liệu: [{col_min}, {col_max}].",
                        )
                submitted = st.form_submit_button("Dự báo", type="primary", use_container_width=True)

            if submitted:
                X_new = pd.DataFrame([input_values])[feature_columns]
                pred = model.predict(X_new)[0]
                if pred == 1:
                    st.error("⚠️ Kết quả dự báo: **CÓ RỦI RO vỡ nợ (PD = 1)**")
                else:
                    st.success("✅ Kết quả dự báo: **KHÔNG có rủi ro vỡ nợ (PD = 0)**")

                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(X_new)[0]
                    p1, p2 = st.columns(2)
                    p1.metric("Xác suất không rủi ro (PD=0)", f"{proba[0]*100:.2f}%")
                    p2.metric("Xác suất có rủi ro (PD=1)", f"{proba[1]*100:.2f}%")

        else:
            new_file = st.file_uploader(
                "Tải lên file CSV chứa các biến đầu vào (đúng cấu trúc X_test)",
                type=["csv"],
                key="batch_predict_uploader",
                help="File cần có đầy đủ các cột: " + ", ".join(feature_columns),
            )
            if new_file is not None:
                try:
                    new_df = pd.read_csv(io.BytesIO(new_file.getvalue()), encoding="latin-1")
                    new_df.columns = [c.strip() for c in new_df.columns]
                except Exception as e:
                    st.error(f"Không thể đọc file. Chi tiết lỗi: {e}")
                    new_df = None

                if new_df is not None:
                    missing_batch = [c for c in feature_columns if c not in new_df.columns]
                    if missing_batch:
                        st.error("File thiếu các cột bắt buộc: " + ", ".join(missing_batch))
                    else:
                        X_batch = new_df[feature_columns]
                        preds = model.predict(X_batch)
                        result_df = new_df.copy()
                        result_df["Dự_báo_PD"] = preds
                        if hasattr(model, "predict_proba"):
                            proba_batch = model.predict_proba(X_batch)
                            result_df["Xác_suất_rủi_ro"] = proba_batch[:, 1]

                        st.markdown("**Kết quả dự báo hàng loạt**")
                        with st.container(height=350):
                            st.dataframe(result_df, use_container_width=True)

                        csv_bytes = result_df.to_csv(index=False).encode("utf-8-sig")
                        st.download_button(
                            "⬇️ Tải kết quả (CSV)",
                            data=csv_bytes,
                            file_name="ket_qua_du_bao_pd.csv",
                            mime="text/csv",
                            use_container_width=True,
                        )
