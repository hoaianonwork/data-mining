"""
Ứng dụng web Streamlit (1 trang) dự báo rủi ro rời bỏ dịch vụ của khách hàng viễn thông.
Môn: Khai phá Dữ liệu (CO3029) — Đề tài 01: Customer Churn Prediction
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Đường dẫn tới thư mục chứa mô hình & dữ liệu mẫu
MODEL_DIR = Path(__file__).resolve().parent / "model"
PIPELINE_PATH = MODEL_DIR / "pipeline.pkl"
METRICS_PATH = MODEL_DIR / "metrics.json"
SAMPLE_PATH = MODEL_DIR / "sample_customers.csv"

st.set_page_config(
    page_title="Dự báo Rủi ro Rời bỏ Khách hàng Viễn thông",
    page_icon="📡",
    layout="wide",
)


@st.cache_resource
def load_pipeline():
    return joblib.load(PIPELINE_PATH)


@st.cache_data
def load_metrics():
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_samples():
    return pd.read_csv(SAMPLE_PATH)


def get_retention_recommendations(row: dict, prob: float) -> list[str]:
    """Đề xuất hành động giữ chân khách hàng dựa trên hồ sơ và mức rủi ro."""
    tips = []
    if row["Contract"] == "Month-to-month":
        tips.append(
            "Đề xuất ưu đãi giảm 10–15% cước khi chuyển từ hợp đồng **theo tháng** sang hợp đồng **1 năm hoặc 2 năm**."
        )
    if row["InternetService"] == "Fiber optic" and (
        row["TechSupport"] == "No" or row["OnlineSecurity"] == "No"
    ):
        tips.append(
            "Tặng miễn phí 3 tháng gói **Hỗ trợ kỹ thuật (TechSupport)** hoặc **Bảo mật trực tuyến (OnlineSecurity)** cho khách hàng cáp quang."
        )
    if row["PaymentMethod"] == "Electronic check":
        tips.append(
            "Khuyến khích chuyển sang thanh toán tự động (thẻ tín dụng/chuyển khoản ngân hàng) kèm ưu đãi chiết khấu hóa đơn."
        )
    if row["tenure"] < 12:
        tips.append(
            "Khách hàng mới (< 12 tháng): chủ động gọi điện chăm sóc (onboarding call) và tặng điểm thưởng gắn kết."
        )
    if row["MonthlyCharges"] >= 70:
        tips.append(
            "Cước hàng tháng cao (≥ $70): rà soát lại gói cước và đề xuất gói combo tiết kiệm hơn phù hợp nhu cầu thực tế."
        )
    if not tips:
        if prob >= 0.5:
            tips.append("Liên hệ bộ phận CSKH để khảo sát mức độ hài lòng và tặng gói ưu đãi gia hạn.")
        else:
            tips.append("Khách hàng ổn định — duy trì chăm sóc định kỳ và chương trình tích điểm thành viên.")
    return tips


def main():
    if not PIPELINE_PATH.exists():
        st.error(
            "Chưa tìm thấy file `pipeline.pkl`. Vui lòng chạy `python app/model/train.py` trước khi khởi động ứng dụng."
        )
        st.stop()

    pipeline = load_pipeline()
    metrics_data = load_metrics()
    samples_df = load_samples()

    best_model = metrics_data["best_model"]
    best_auc = metrics_data["models"][best_model]["roc_auc"]

    # --- Header ---
    st.title("📡 Dự báo Rủi ro Rời bỏ Khách hàng Viễn thông (Customer Churn)")
    st.caption(
        f"Bài tập lớn môn Khai phá Dữ liệu (CO3029) — Mô hình đang sử dụng: **{best_model}** "
        f"(Test ROC-AUC = **{best_auc:.4f}**)"
    )

    # --- Chọn khách hàng mẫu hoặc nhập thủ công ---
    st.markdown("### 1. Chọn nhanh khách hàng mẫu (từ tập Test) hoặc tự nhập thông tin")
    sample_options = ["— Tự nhập thông tin khách hàng mới —"] + [
        f"{row['customerID']} | {row['Contract']} | {int(row['tenure'])} tháng | ${row['MonthlyCharges']:.1f}/tháng"
        for _, row in samples_df.iterrows()
    ]
    selected_label = st.selectbox("Chọn hồ sơ mẫu để điền nhanh:", sample_options)

    # Giá trị mặc định
    defaults = {
        "gender": "Female",
        "SeniorCitizen": "No",
        "Partner": "No",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 75.0,
        "TotalCharges": 900.0,
    }
    actual_churn = None
    selected_cid = None

    if selected_label != sample_options[0]:
        idx = sample_options.index(selected_label) - 1
        row = samples_df.iloc[idx]
        selected_cid = row["customerID"]
        actual_churn = row["Churn"]
        for k in defaults:
            defaults[k] = row[k]

    # --- Form nhập liệu 3 cột ---
    st.markdown("### 2. Thông tin hồ sơ khách hàng")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("👤 Nhân khẩu học")
        gender = st.selectbox("Giới tính (gender)", ["Female", "Male"], index=["Female", "Male"].index(str(defaults["gender"])))
        senior = st.selectbox("Người cao tuổi (SeniorCitizen)", ["No", "Yes"], index=["No", "Yes"].index(str(defaults["SeniorCitizen"])))
        partner = st.selectbox("Có bạn đời/vợ chồng (Partner)", ["No", "Yes"], index=["No", "Yes"].index(str(defaults["Partner"])))
        dependents = st.selectbox("Có người phụ thuộc (Dependents)", ["No", "Yes"], index=["No", "Yes"].index(str(defaults["Dependents"])))
        tenure = st.slider("Số tháng sử dụng (tenure)", min_value=0, max_value=72, value=int(defaults["tenure"]))

    with col2:
        st.subheader("📶 Dịch vụ đăng ký")
        phone = st.selectbox("Dịch vụ điện thoại (PhoneService)", ["Yes", "No"], index=["Yes", "No"].index(str(defaults["PhoneService"])))
        multi_opts = ["No", "Yes", "No phone service"]
        multi = st.selectbox("Nhiều đường dây (MultipleLines)", multi_opts, index=multi_opts.index(str(defaults["MultipleLines"])))
        inet_opts = ["DSL", "Fiber optic", "No"]
        internet = st.selectbox("Dịch vụ Internet (InternetService)", inet_opts, index=inet_opts.index(str(defaults["InternetService"])))
        yn_inet = ["No", "Yes", "No internet service"]
        sec = st.selectbox("Bảo mật trực tuyến (OnlineSecurity)", yn_inet, index=yn_inet.index(str(defaults["OnlineSecurity"])))
        backup = st.selectbox("Sao lưu trực tuyến (OnlineBackup)", yn_inet, index=yn_inet.index(str(defaults["OnlineBackup"])))
        dev = st.selectbox("Bảo vệ thiết bị (DeviceProtection)", yn_inet, index=yn_inet.index(str(defaults["DeviceProtection"])))
        tech = st.selectbox("Hỗ trợ kỹ thuật (TechSupport)", yn_inet, index=yn_inet.index(str(defaults["TechSupport"])))
        tv = st.selectbox("Truyền hình (StreamingTV)", yn_inet, index=yn_inet.index(str(defaults["StreamingTV"])))
        movies = st.selectbox("Xem phim (StreamingMovies)", yn_inet, index=yn_inet.index(str(defaults["StreamingMovies"])))

    with col3:
        st.subheader("📄 Hợp đồng & Thanh toán")
        contract_opts = ["Month-to-month", "One year", "Two year"]
        contract = st.selectbox("Loại hợp đồng (Contract)", contract_opts, index=contract_opts.index(str(defaults["Contract"])))
        paperless = st.selectbox("Hóa đơn điện tử (PaperlessBilling)", ["Yes", "No"], index=["Yes", "No"].index(str(defaults["PaperlessBilling"])))
        pay_opts = [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ]
        payment = st.selectbox("Phương thức thanh toán (PaymentMethod)", pay_opts, index=pay_opts.index(str(defaults["PaymentMethod"])))
        monthly = st.number_input(
            "Cước hàng tháng — MonthlyCharges ($)",
            min_value=0.0,
            max_value=200.0,
            value=float(defaults["MonthlyCharges"]),
            step=1.0,
        )
        total = st.number_input(
            "Tổng cước tích lũy — TotalCharges ($)",
            min_value=0.0,
            max_value=15000.0,
            value=float(defaults["TotalCharges"]),
            step=10.0,
        )

    # --- Dự báo ---
    input_dict = {
        "tenure": tenure,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "PhoneService": phone,
        "MultipleLines": multi,
        "InternetService": internet,
        "OnlineSecurity": sec,
        "OnlineBackup": backup,
        "DeviceProtection": dev,
        "TechSupport": tech,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
    }
    input_df = pd.DataFrame([input_dict])
    prob = float(pipeline.predict_proba(input_df)[0, 1])
    pred = int(prob >= 0.5)

    st.divider()
    st.markdown("### 3. Kết quả dự báo & Khuyến nghị giữ chân")

    if prob >= 0.65:
        risk_level = "🔴 RỦI RO CAO"
    elif prob >= 0.35:
        risk_level = "🟠 RỦI RO TRUNG BÌNH"
    else:
        risk_level = "🟢 RỦI RO THẤP"

    m1, m2, m3 = st.columns(3)
    m1.metric("Xác suất rời bỏ (Churn Probability)", f"{prob * 100:.1f}%")
    m2.metric("Mức độ rủi ro", risk_level)
    m3.metric("Kết luận dự báo", "Có nguy cơ rời bỏ (Yes)" if pred == 1 else "Có khả năng ở lại (No)")

    st.progress(min(max(prob, 0.0), 1.0))

    if selected_cid is not None:
        actual_text = "Rời bỏ (Yes)" if actual_churn == "Yes" else "Ở lại (No)"
        is_match = (actual_churn == "Yes" and pred == 1) or (actual_churn == "No" and pred == 0)
        status_note = "✅ Dự báo khớp nhãn thực tế" if is_match else "⚠️ Dự báo lệch nhãn thực tế"
        st.info(f"Khách hàng mẫu **{selected_cid}** — Nhãn thực tế trong tập Test: **{actual_text}** ({status_note})")

    st.markdown("**💡 Đề xuất hành động chăm sóc khách hàng:**")
    for tip in get_retention_recommendations(input_dict, prob):
        st.markdown(f"- {tip}")

    # --- Bảng so sánh 4 mô hình ---
    with st.expander("📊 Xem bảng so sánh hiệu năng 4 mô hình (từ metrics.json)"):
        rows = []
        for model_name, m in metrics_data["models"].items():
            rows.append(
                {
                    "Mô hình": f"⭐ {model_name}" if model_name == best_model else model_name,
                    "Accuracy": m["accuracy"],
                    "Precision": m["precision"],
                    "Recall": m["recall"],
                    "F1-Score": m["f1_score"],
                    "Test ROC-AUC": m["roc_auc"],
                    "5-Fold CV ROC-AUC": f"{m['cv_roc_auc_mean']:.4f} ± {m['cv_roc_auc_std']:.4f}",
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
