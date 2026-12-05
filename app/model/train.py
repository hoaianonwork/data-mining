"""
Script tải dữ liệu IBM Telco Customer Churn, tiền xử lý, huấn luyện & so sánh 4 mô hình,
lưu Pipeline tốt nhất (pipeline.pkl), bảng điểm (metrics.json) và 20 khách hàng mẫu (sample_customers.csv).
"""

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Các nguồn tải dữ liệu IBM Telco Customer Churn (dự phòng nhiều link)
DATA_URLS = [
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
    "https://raw.githubusercontent.com/blastchar/telco-customer-churn/master/WA_Fn-UseC_-Telco-Customer-Churn.csv",
]

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_data() -> pd.DataFrame:
    """Tải bộ dữ liệu Telco Customer Churn từ URL công khai."""
    last_error = None
    for url in DATA_URLS:
        try:
            print(f"Đang tải dữ liệu từ: {url}")
            df = pd.read_csv(url)
            print(f"Tải thành công! Kích thước: {df.shape}")
            return df
        except Exception as exc:
            last_error = exc
            print(f"Không tải được từ {url}: {exc}")
    raise RuntimeError(f"Không thể tải dữ liệu từ tất cả các nguồn: {last_error}")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Làm sạch cơ bản: chuẩn hóa TotalCharges, SeniorCitizen và nhãn Churn."""
    df = df.copy()
    # TotalCharges có 11 dòng chứa khoảng trắng (" ") khi tenure == 0
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # Chuẩn hóa SeniorCitizen thành chuỗi Yes/No cho đồng nhất với các biến phân loại khác
    if df["SeniorCitizen"].dtype != object:
        df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    return df


def build_preprocessor() -> ColumnTransformer:
    """Tạo bước tiền xử lý dữ liệu bằng ColumnTransformer (tránh rò rỉ dữ liệu)."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def get_models() -> dict:
    """Định nghĩa 4 mô hình phân lớp phổ biến trong môn Khai phá Dữ liệu."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=20, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=3, random_state=42
        ),
    }


def main() -> None:
    output_dir = Path(__file__).resolve().parent
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Tải và làm sạch dữ liệu
    raw_df = load_data()
    df = clean_data(raw_df)

    X = df[FEATURE_COLUMNS]
    y = (df["Churn"] == "Yes").astype(int)
    customer_ids = df["customerID"]

    # 2. Chia tập Train / Test (80/20, phân tầng theo Churn)
    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X, y, customer_ids, test_size=0.2, stratify=y, random_state=42
    )
    print(f"Tập train: {X_train.shape[0]} dòng | Tập test: {X_test.shape[0]} dòng")
    print(f"Tỷ lệ Churn: Train={y_train.mean():.2%}, Test={y_test.mean():.2%}\n")

    # 3. Huấn luyện & đánh giá 4 mô hình
    models = get_models()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    trained_pipelines = {}

    for name, model in models.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", model),
            ]
        )
        # 5-fold CV ROC-AUC trên tập train
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)

        # Huấn luyện trên toàn bộ tập train & đánh giá trên tập test
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        cm = confusion_matrix(y_test, y_pred)
        metrics = {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred)), 4),
            "recall": round(float(recall_score(y_test, y_pred)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "cv_roc_auc_mean": round(float(cv_auc.mean()), 4),
            "cv_roc_auc_std": round(float(cv_auc.std()), 4),
            "confusion_matrix": cm.tolist(),
        }
        results[name] = metrics
        trained_pipelines[name] = pipe

        print(
            f"[{name:<20}] "
            f"Acc={metrics['accuracy']:.4f} | "
            f"Prec={metrics['precision']:.4f} | "
            f"Rec={metrics['recall']:.4f} | "
            f"F1={metrics['f1_score']:.4f} | "
            f"ROC-AUC={metrics['roc_auc']:.4f} (CV={metrics['cv_roc_auc_mean']:.4f})"
        )

    # 4. Chọn mô hình tốt nhất theo ROC-AUC trên tập test
    best_model_name = max(results, key=lambda m: results[m]["roc_auc"])
    best_pipeline = trained_pipelines[best_model_name]
    print(f"\n==> Mô hình tốt nhất (theo ROC-AUC): {best_model_name} ({results[best_model_name]['roc_auc']:.4f})")

    # 5. Lưu pipeline.pkl
    pipeline_path = output_dir / "pipeline.pkl"
    joblib.dump(best_pipeline, pipeline_path)
    print(f"Đã lưu pipeline tại: {pipeline_path}")

    # 6. Lưu metrics.json
    metrics_payload = {
        "dataset": {
            "name": "IBM Telco Customer Churn",
            "total_samples": int(len(df)),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "churn_rate": round(float(y.mean()), 4),
            "num_features": len(FEATURE_COLUMNS),
        },
        "best_model": best_model_name,
        "models": results,
    }
    metrics_path = output_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)
    print(f"Đã lưu bảng điểm tại: {metrics_path}")

    # 7. Lưu 20 khách hàng mẫu từ tập test (10 Churn=Yes, 10 Churn=No) kèm customerID
    test_df = X_test.copy()
    test_df.insert(0, "customerID", id_test.values)
    test_df["Churn"] = np.where(y_test.values == 1, "Yes", "No")
    # Điền TotalCharges nếu bị NaN ở mẫu test để hiển thị sạch trên web
    test_df["TotalCharges"] = test_df["TotalCharges"].fillna(test_df["TotalCharges"].median())

    churn_samples = test_df[test_df["Churn"] == "Yes"].sample(n=10, random_state=42)
    stay_samples = test_df[test_df["Churn"] == "No"].sample(n=10, random_state=42)
    sample_df = pd.concat([churn_samples, stay_samples], ignore_index=True)

    sample_path = output_dir / "sample_customers.csv"
    sample_df.to_csv(sample_path, index=False)
    print(f"Đã lưu 20 khách hàng mẫu tại: {sample_path}")


if __name__ == "__main__":
    main()
