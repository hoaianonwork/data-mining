# Bài Tập Lớn Khai Phá Dữ Liệu (CO3029) — Đề tài 01
## Dự báo Rủi ro Rời bỏ Dịch vụ của Khách hàng Viễn thông (Customer Churn Prediction)

Dự án xây dựng hoàn chỉnh quy trình Khai phá Dữ liệu (EDA → Tiền xử lý → So sánh 4 mô hình phân lớp → Đóng gói Pipeline → Triển khai ứng dụng web Streamlit) trên bộ dữ liệu **IBM Telco Customer Churn** (7.043 khách hàng, 21 thuộc tính).

---

## 1. Cấu trúc thư mục

```text
telco-churn-btl/
├── BTL_Data_Mining.ipynb  
├── README.md                    # Hướng dẫn cài đặt, chạy train và chạy web
├── requirements.txt             # Các thư viện cần thiết
├── figures/                   
│   ├── 01_churn_distribution.png
│   ├── 02_churn_by_categorical.png
│   ├── 03_numerical_distributions.png
│   ├── 04_correlation_heatmap.png
│   ├── 05_model_comparison_roc.png
│   └── 06_best_model_evaluation.png
└── app/
    ├── app.py       
    └── model/
        ├── train.py             # Script tải dữ liệu, huấn luyện, lưu pipeline và metrics
        ├── pipeline.pkl         # Pipeline (preprocessing + best model)
        ├── metrics.json   
        └── sample_customers.csv #  mẫu (kèm customerID)
```

---

## 2. Hướng dẫn cài đặt

Yêu cầu Python 3.10+.

```bash
# Tạo và kích hoạt môi trường ảo (khuyến nghị)
python -m venv .venv
source .venv/bin/activate        # Trên Windows: .venv\Scripts\activate

# Cài đặt thư viện
pip install -r requirements.txt
```

---

## 3. Hướng dẫn chạy

### Bước 1: Huấn luyện mô hình (tạo lại `pipeline.pkl`, `metrics.json`, `sample_customers.csv`)
```bash
python app/model/train.py
```

### Bước 2: Chạy ứng dụng Web Demo (Streamlit)

```bash
streamlit run app/app.py
```

### Bước 3: Mở Notebook phân tích & xuất biểu đồ

```bash
jupyter notebook BTL_Data_Mining.ipynb
```

---

## 4. Kết quả so sánh 4 mô hình (Tập Test 20%, N = 1.409)

| Mô hình | Accuracy | Precision | Recall | F1-Score | Test ROC-AUC | 5-Fold CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting (Best)** | **0.8055** | **0.6761** | 0.5134 | 0.5836 | **0.8455** | **0.8493** |
| Random Forest | 0.7537 | 0.5245 | 0.7727 | **0.6249** | 0.8427 | 0.8467 |
| Logistic Regression | 0.7374 | 0.5034 | 0.7834 | 0.6130 | 0.8414 | 0.8460 |
| Decision Tree | 0.7402 | 0.5068 | **0.7941** | 0.6188 | 0.8343 | 0.8250 |
