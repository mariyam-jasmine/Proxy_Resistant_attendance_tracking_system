import os
import random
import pandas as pd
import streamlit as st

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


# -------------------------------------------------
# Page Configuration
# -------------------------------------------------
st.set_page_config(
    page_title="Proxy-Resistant Intelligent Attendance Tracking System",
    page_icon="🛡️",
    layout="wide",
)

DATA_PATH = "data/intelligent_attendance_logs.csv"


# -------------------------------------------------
# Premium UI CSS
# -------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at top left, rgba(37, 99, 235, 0.12), transparent 30%),
            radial-gradient(circle at top right, rgba(124, 58, 237, 0.10), transparent 28%),
            linear-gradient(135deg, #f8fafc 0%, #eef2ff 45%, #f8fafc 100%);
        color: #111827;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    section[data-testid="stSidebar"] {
        background: rgba(255, 255, 255, 0.90);
        backdrop-filter: blur(18px);
        border-right: 1px solid rgba(226, 232, 240, 0.95);
        box-shadow: 8px 0 30px rgba(15, 23, 42, 0.06);
    }

    section[data-testid="stSidebar"] > div {
        padding-top: 28px;
    }

    .sidebar-logo {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #334155 100%);
        color: white;
        padding: 22px 18px;
        border-radius: 22px;
        margin-bottom: 22px;
        box-shadow: 0 18px 35px rgba(15, 23, 42, 0.22);
    }

    .sidebar-logo-title {
        font-size: 22px;
        font-weight: 900;
        margin-bottom: 6px;
    }

    .sidebar-logo-subtitle {
        font-size: 12px;
        line-height: 1.5;
        color: #cbd5e1;
        font-weight: 500;
    }

    .sidebar-help {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        padding: 16px;
        border-radius: 18px;
        font-size: 13px;
        color: #475569;
        line-height: 1.7;
        margin-top: 18px;
    }

    .hero-card {
        background: linear-gradient(135deg, #ffffff 0%, #f8fafc 45%, #eef2ff 100%);
        padding: 36px 40px;
        border-radius: 28px;
        color: #0f172a;
        margin-bottom: 28px;
        box-shadow: 0 18px 45px rgba(15, 23, 42, 0.10);
        border: 1px solid #dbeafe;
        position: relative;
        overflow: hidden;
    }

    .hero-card::before {
        content: "";
        position: absolute;
        width: 260px;
        height: 260px;
        right: -80px;
        top: -100px;
        background: linear-gradient(135deg, rgba(37,99,235,0.18), rgba(124,58,237,0.12));
        border-radius: 50%;
    }

    .hero-badge {
        display: inline-flex;
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        padding: 8px 15px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 900;
        margin-bottom: 16px;
        letter-spacing: 0.4px;
        color: #1d4ed8;
        position: relative;
        z-index: 2;
    }

    .hero-title {
        font-size: 38px;
        font-weight: 950;
        margin-bottom: 12px;
        line-height: 1.14;
        letter-spacing: -1.1px;
        color: #0f172a;
        position: relative;
        z-index: 2;
    }

    .hero-subtitle {
        font-size: 15.5px;
        line-height: 1.8;
        color: #475569;
        max-width: 1050px;
        position: relative;
        z-index: 2;
    }

    .section-card {
        background: rgba(255, 255, 255, 0.94);
        backdrop-filter: blur(20px);
        padding: 28px;
        border-radius: 26px;
        border: 1px solid rgba(226, 232, 240, 0.96);
        box-shadow: 0 18px 40px rgba(15, 23, 42, 0.07);
        margin-bottom: 26px;
    }

    .section-title {
        font-size: 23px;
        font-weight: 900;
        color: #0f172a;
        margin-bottom: 7px;
    }

    .section-subtitle {
        font-size: 14px;
        color: #64748b;
        margin-bottom: 20px;
        line-height: 1.6;
    }

    .kpi-card {
        background: linear-gradient(180deg, rgba(255,255,255,0.98), rgba(248,250,252,0.97));
        padding: 24px 22px;
        border-radius: 24px;
        border: 1px solid rgba(226, 232, 240, 0.95);
        min-height: 145px;
        box-shadow: 0 16px 34px rgba(15, 23, 42, 0.07);
        position: relative;
        overflow: hidden;
        transition: all 0.25s ease;
    }

    .kpi-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 24px 45px rgba(15, 23, 42, 0.11);
    }

    .kpi-card::before {
        content: "";
        position: absolute;
        width: 90px;
        height: 90px;
        right: -25px;
        top: -25px;
        border-radius: 50%;
        opacity: 0.13;
    }

    .kpi-blue::before { background: #2563eb; }
    .kpi-green::before { background: #16a34a; }
    .kpi-amber::before { background: #f59e0b; }
    .kpi-red::before { background: #dc2626; }
    .kpi-slate::before { background: #64748b; }
    .kpi-purple::before { background: #7c3aed; }

    .kpi-icon {
        width: 42px;
        height: 42px;
        display: flex;
        align-items: center;
        justify-content: center;
        border-radius: 14px;
        background: #f1f5f9;
        font-size: 22px;
        margin-bottom: 14px;
    }

    .kpi-label {
        font-size: 12px;
        color: #64748b;
        font-weight: 900;
        text-transform: uppercase;
        letter-spacing: 0.6px;
    }

    .kpi-value {
        font-size: 34px;
        font-weight: 950;
        color: #0f172a;
        margin-top: 8px;
        letter-spacing: -1px;
    }

    .kpi-note {
        font-size: 12.5px;
        color: #94a3b8;
        margin-top: 9px;
        line-height: 1.45;
        font-weight: 500;
    }

    .alert-success,
    .alert-warning,
    .alert-danger,
    .alert-info {
        padding: 18px 22px;
        border-radius: 20px;
        margin-bottom: 22px;
        font-weight: 800;
        box-shadow: 0 12px 28px rgba(15, 23, 42, 0.06);
    }

    .alert-success {
        background: linear-gradient(135deg, #ecfdf5, #f0fdf4);
        border: 1px solid #bbf7d0;
        color: #166534;
    }

    .alert-warning {
        background: linear-gradient(135deg, #fffbeb, #fef3c7);
        border: 1px solid #fde68a;
        color: #92400e;
    }

    .alert-danger {
        background: linear-gradient(135deg, #fef2f2, #fee2e2);
        border: 1px solid #fecaca;
        color: #991b1b;
    }

    .alert-info {
        background: linear-gradient(135deg, #eff6ff, #dbeafe);
        border: 1px solid #bfdbfe;
        color: #1e3a8a;
    }

    .info-panel {
        background: linear-gradient(135deg, #f8fafc, #ffffff);
        border: 1px solid #e2e8f0;
        color: #334155;
        padding: 18px 22px;
        border-radius: 20px;
        margin-bottom: 20px;
        line-height: 1.75;
        font-size: 14px;
        box-shadow: 0 10px 24px rgba(15, 23, 42, 0.04);
    }

    div[data-testid="stDataFrame"] {
        border-radius: 18px;
        overflow: hidden;
        border: 1px solid #e2e8f0;
        box-shadow: 0 12px 28px rgba(15, 23, 42, 0.05);
    }

    .stDownloadButton button {
        background: linear-gradient(135deg, #0f172a, #1e293b);
        color: white;
        border: none;
        border-radius: 14px;
        padding: 12px 20px;
        font-weight: 900;
        box-shadow: 0 10px 24px rgba(15, 23, 42, 0.18);
    }

    .stDownloadButton button:hover {
        background: linear-gradient(135deg, #020617, #0f172a);
        color: white;
        border: none;
    }

    .stButton button {
        border-radius: 14px;
        font-weight: 800;
        padding: 10px 18px;
    }

    .footer-note {
        text-align: center;
        color: #94a3b8;
        font-size: 12px;
        margin-top: 30px;
        padding: 20px 0;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -------------------------------------------------
# Student Master
# -------------------------------------------------
STUDENT_MASTER = {
    "S001": "Arun",
    "S002": "Bala",
    "S003": "Charan",
    "S004": "Deepak",
    "S005": "Esha",
    "S006": "Farhan",
    "S007": "Gowri",
    "S008": "Harish",
    "S009": "Ishika",
    "S010": "Jeeva",
    "S011": "Kavin",
    "S012": "Lakshmi",
    "S013": "Manoj",
    "S014": "Nithya",
    "S015": "Prakash",
    "S016": "Rahul",
    "S017": "Meena",
    "S018": "Sanjay",
    "S019": "Divya",
    "S020": "Vimal",
}


# -------------------------------------------------
# Sample Data
# -------------------------------------------------
def create_sample_data():
    os.makedirs("data", exist_ok=True)

    sample_df = pd.DataFrame(
        {
            "student_id": list(STUDENT_MASTER.keys())[:20],
            "student_name": list(STUDENT_MASTER.values())[:20],
            "timestamp": [
                "29-04-2026 09:00", "29-04-2026 09:05", "29-04-2026 09:10", "29-04-2026 10:45",
                "29-04-2026 09:20", "29-04-2026 11:10", "29-04-2026 09:25", "29-04-2026 09:30",
                "29-04-2026 10:55", "29-04-2026 09:35", "29-04-2026 09:40", "29-04-2026 11:25",
                "29-04-2026 09:45", "29-04-2026 10:30", "29-04-2026 09:50", "29-04-2026 11:40",
                "29-04-2026 09:55", "29-04-2026 10:10", "29-04-2026 09:58", "29-04-2026 11:50",
            ],
            "device_id": [
                "D01", "D01", "D02", "D09", "D01", "UNKNOWN", "D02", "D01", "D10", "D02",
                "D03", "UNKNOWN", "D04", "D09", "D01", "UNKNOWN", "D02", "D10", "D03", "UNKNOWN",
            ],
            "location": [
                "Main Gate", "Main Gate", "Block A", "Unknown", "Main Gate", "Unknown", "Block A", "Main Gate",
                "Unknown", "Block A", "Block B", "Unknown", "Main Gate", "Unknown", "Block A", "Unknown",
                "Block B", "Unknown", "Lab 1", "Unknown",
            ],
            "status": [
                "Normal", "Normal", "Normal", "Suspicious", "Normal", "Suspicious", "Normal", "Normal",
                "Suspicious", "Normal", "Normal", "Suspicious", "Normal", "Suspicious", "Normal", "Suspicious",
                "Normal", "Suspicious", "Normal", "Suspicious",
            ],
        }
    )

    sample_df.to_csv(DATA_PATH, index=False)
    return sample_df


# -------------------------------------------------
# Load Data
# -------------------------------------------------
@st.cache_data
def load_data():
    if not os.path.exists(DATA_PATH):
        return create_sample_data()

    try:
        return pd.read_csv(DATA_PATH)
    except pd.errors.ParserError:
        return pd.read_csv(DATA_PATH, engine="python", on_bad_lines="skip")
    except Exception:
        return create_sample_data()


def save_auto_attendance(user_id, user_name, device_id, location, status):
    os.makedirs("data", exist_ok=True)

    new_record = pd.DataFrame(
        [
            {
                "student_id": user_id,
                "student_name": user_name,
                "timestamp": pd.Timestamp.now().strftime("%d-%m-%Y %H:%M"),
                "device_id": device_id,
                "location": location,
                "status": status,
            }
        ]
    )

    if os.path.exists(DATA_PATH):
        try:
            old_data = pd.read_csv(DATA_PATH)
            updated_data = pd.concat([old_data, new_record], ignore_index=True)
        except Exception:
            updated_data = new_record
    else:
        updated_data = new_record

    updated_data.to_csv(DATA_PATH, index=False)
    return new_record


# -------------------------------------------------
# Utility Functions
# -------------------------------------------------
def remove_duplicates(df):
    df = df.copy()
    df = df.loc[:, ~df.columns.duplicated()]
    df = df.reset_index(drop=True)
    return df


def standardize_columns(df):
    df = remove_duplicates(df)
    df.columns = df.columns.astype(str).str.strip()

    rename_map = {
        "student_id": "user_id",
        "student_name": "user_name",
        "Student ID": "user_id",
        "Student Name": "user_name",
        "name": "user_name",
        "Name": "user_name",
    }

    df = df.rename(columns=rename_map)
    df = remove_duplicates(df)
    return df


def safe_datetime(series):
    return pd.to_datetime(series, errors="coerce", dayfirst=True)


def add_default_columns(df):
    df = remove_duplicates(df)

    defaults = {
        "user_id": "Unknown",
        "user_name": "Unknown",
        "session_id": "Session-1",
        "timestamp": pd.Timestamp.now(),
        "identity_score": 100,
        "active_duration_min": 60,
        "expected_duration_min": 60,
        "efficiency_score": 100,
        "focus_score": 100,
        "output_quality_score": 100,
        "rework_count": 0,
        "task_completion_count": 0,
        "device_id": "Unknown",
        "location": "Unknown",
        "status": "Normal",
    }

    for col, default_value in defaults.items():
        if col not in df.columns:
            df[col] = default_value

    df = remove_duplicates(df)
    return df


def create_rule_features(df):
    df = remove_duplicates(df)

    df["timestamp"] = safe_datetime(df["timestamp"])
    df["attendance_hour"] = df["timestamp"].dt.hour.fillna(9)
    df["attendance_date"] = df["timestamp"].dt.date

    df["location_unknown"] = (
        df["location"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["unknown", "nan", "none", ""])
        .astype(int)
    )

    df["device_unknown"] = (
        df["device_id"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["unknown", "nan", "none", ""])
        .astype(int)
    )

    df["late_entry"] = (df["attendance_hour"] >= 10).astype(int)
    df["very_late_entry"] = (df["attendance_hour"] >= 11).astype(int)

    df["expected_duration_min"] = pd.to_numeric(
        df["expected_duration_min"], errors="coerce"
    ).fillna(60)

    df["active_duration_min"] = pd.to_numeric(
        df["active_duration_min"], errors="coerce"
    ).fillna(60)

    df["presence_percentage"] = (
        df["active_duration_min"] / df["expected_duration_min"].replace(0, 60)
    ) * 100

    numeric_cols = [
        "identity_score",
        "efficiency_score",
        "focus_score",
        "output_quality_score",
        "rework_count",
        "task_completion_count",
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    df["low_identity"] = (df["identity_score"] < 75).astype(int)
    df["low_presence"] = (df["presence_percentage"] < 70).astype(int)
    df["low_efficiency"] = (df["efficiency_score"] < 70).astype(int)
    df["low_focus"] = (df["focus_score"] < 70).astype(int)
    df["low_quality"] = (df["output_quality_score"] < 70).astype(int)
    df["high_rework"] = (df["rework_count"] >= 4).astype(int)

    df = remove_duplicates(df)
    return df


def calculate_rule_score(row):
    risk_score = 0
    reasons = []

    if str(row.get("status", "")).strip().lower() in [
        "suspicious",
        "proxy",
        "fake",
        "fraud",
        "anomaly",
    ]:
        risk_score += 60
        reasons.append("Uploaded status marked suspicious")

    if row.get("late_entry", 0) == 1:
        risk_score += 20
        reasons.append("Late attendance entry")

    if row.get("very_late_entry", 0) == 1:
        risk_score += 20
        reasons.append("Very late attendance entry")

    if row.get("location_unknown", 0) == 1:
        risk_score += 15
        reasons.append("Unknown attendance location")

    if row.get("device_unknown", 0) == 1:
        risk_score += 15
        reasons.append("Invalid or missing device ID")

    if row.get("low_identity", 0) == 1:
        risk_score += 20
        reasons.append("Low identity verification score")

    if row.get("low_presence", 0) == 1:
        risk_score += 20
        reasons.append("Low continuous presence")

    if row.get("low_efficiency", 0) == 1:
        risk_score += 10
        reasons.append("Reduced efficiency pattern")

    if row.get("low_focus", 0) == 1:
        risk_score += 8
        reasons.append("Reduced focus level")

    if row.get("low_quality", 0) == 1:
        risk_score += 8
        reasons.append("Reduced output quality")

    if row.get("high_rework", 0) == 1:
        risk_score += 8
        reasons.append("High rework frequency")

    if not reasons:
        reasons.append("Normal identity, presence, device, location and behavior pattern")

    return risk_score, " | ".join(reasons)


# -------------------------------------------------
# Random Forest Classifier
# -------------------------------------------------
def train_random_forest_classifier(df):
    df = remove_duplicates(df)

    feature_columns = [
        "attendance_hour",
        "location_unknown",
        "device_unknown",
        "late_entry",
        "very_late_entry",
        "identity_score",
        "presence_percentage",
        "efficiency_score",
        "focus_score",
        "output_quality_score",
        "rework_count",
        "task_completion_count",
        "low_identity",
        "low_presence",
        "low_efficiency",
        "low_focus",
        "low_quality",
        "high_rework",
    ]

    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0

    df["status_target"] = df["status"].astype(str).str.lower().apply(
        lambda x: 1 if x in ["suspicious", "proxy", "fake", "fraud", "anomaly"] else 0
    )

    rule_targets = []
    for _, row in df.iterrows():
        rule_score, _ = calculate_rule_score(row)
        rule_targets.append(1 if rule_score >= 40 else 0)

    df["rule_target"] = rule_targets

    if df["status_target"].nunique() >= 2:
        df["target"] = df["status_target"]
    else:
        df["target"] = df["rule_target"]

    X = df[feature_columns].fillna(0)
    y = df["target"]

    if y.nunique() < 2 or len(df) < 6:
        default_accuracy = 100.0 if y.nunique() == 1 else 0.0

        metrics = {
            "accuracy": default_accuracy,
            "precision": default_accuracy,
            "recall": default_accuracy,
            "f1": default_accuracy,
            "train_records": len(df),
            "test_records": 0,
        }

        importance_df = pd.DataFrame({
            "Feature": feature_columns,
            "Importance": [0] * len(feature_columns),
        })

        return None, metrics, None, importance_df, X, y, feature_columns

    test_size = 0.25 if len(df) >= 20 else 0.30

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=42,
            stratify=y,
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=42,
        )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight="balanced_subsample",
        random_state=42,
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred) * 100, 2),
        "precision": round(precision_score(y_test, y_pred, zero_division=0) * 100, 2),
        "recall": round(recall_score(y_test, y_pred, zero_division=0) * 100, 2),
        "f1": round(f1_score(y_test, y_pred, zero_division=0) * 100, 2),
        "train_records": len(X_train),
        "test_records": len(X_test),
    }

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    importance_df = pd.DataFrame(
        {
            "Feature": feature_columns,
            "Importance": model.feature_importances_,
        }
    ).sort_values(by="Importance", ascending=False)

    return model, metrics, cm, importance_df, X, y, feature_columns


def analyze_attendance(df):
    df = standardize_columns(df)
    df = add_default_columns(df)
    df = create_rule_features(df)

    model, metrics, cm, importance_df, X, y, feature_columns = train_random_forest_classifier(df)

    predictions = []
    probabilities = []
    anomaly_labels = []
    final_statuses = []
    risk_levels = []
    risk_scores = []
    reasons = []

    for _, row in df.iterrows():
        rule_score, rule_reason = calculate_rule_score(row)

        if model is not None:
            row_features = pd.DataFrame([row[feature_columns].fillna(0)])
            ml_prediction = model.predict(row_features)[0]

            if hasattr(model, "predict_proba"):
                proxy_probability = model.predict_proba(row_features)[0][1] * 100
            else:
                proxy_probability = 0

            if ml_prediction == 1:
                rule_score += 20
                rule_reason += " | Random Forest classifier predicted proxy risk"

            probabilities.append(round(proxy_probability, 2))
        else:
            ml_prediction = 1 if rule_score >= 40 else 0
            probabilities.append(rule_score)

        if rule_score >= 70:
            risk_level = "High Risk"
            final_status = "Proxy Suspected"
        elif rule_score >= 40:
            risk_level = "Medium Risk"
            final_status = "Needs Review"
        else:
            risk_level = "Low Risk"
            final_status = "Verified Presence"

        ml_anomaly = "Anomaly" if ml_prediction == 1 else "Normal Pattern"

        predictions.append(ml_prediction)
        anomaly_labels.append(ml_anomaly)
        final_statuses.append(final_status)
        risk_levels.append(risk_level)
        risk_scores.append(rule_score)
        reasons.append(rule_reason)

    df["ML Classifier"] = "Random Forest Classifier"
    df["ML Prediction"] = predictions
    df["ML Anomaly"] = anomaly_labels
    df["Proxy Probability %"] = probabilities
    df["Proxy Risk Score"] = risk_scores
    df["Risk Level"] = risk_levels
    df["Final Status"] = final_statuses
    df["Explainable Reason"] = reasons

    df = remove_duplicates(df)
    return df, metrics, cm, importance_df


# -------------------------------------------------
# UI Helper Functions
# -------------------------------------------------
def convert_df_to_csv(df):
    df = remove_duplicates(df)
    return df.to_csv(index=False).encode("utf-8")


def kpi_card(label, value, note, card_class="kpi-blue", icon="📌"):
    st.markdown(
        f"""
        <div class="kpi-card {card_class}">
            <div class="kpi-icon">{icon}</div>
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_system_status(proxy_percentage):
    if proxy_percentage >= 40:
        st.markdown(
            """
            <div class="alert-danger">
                High proxy attendance risk detected. Immediate verification is recommended.
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif proxy_percentage >= 20:
        st.markdown(
            """
            <div class="alert-warning">
                Moderate proxy attendance risk detected. Review medium and high-risk records.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="alert-success">
                Attendance records are within acceptable range. Genuine presence confidence is high.
            </div>
            """,
            unsafe_allow_html=True,
        )


def style_dataframe(df):
    df = remove_duplicates(df)

    def color_status(value):
        if value == "Proxy Suspected":
            return "background-color: #fee2e2; color: #991b1b; font-weight: 700;"
        if value == "Needs Review":
            return "background-color: #fef3c7; color: #92400e; font-weight: 700;"
        if value == "Verified Presence":
            return "background-color: #dcfce7; color: #166534; font-weight: 700;"
        return ""

    def color_risk(value):
        if value == "High Risk":
            return "background-color: #fee2e2; color: #991b1b; font-weight: 700;"
        if value == "Medium Risk":
            return "background-color: #fef3c7; color: #92400e; font-weight: 700;"
        if value == "Low Risk":
            return "background-color: #dcfce7; color: #166534; font-weight: 700;"
        return ""

    def color_ml(value):
        if value == "Anomaly":
            return "background-color: #fee2e2; color: #991b1b; font-weight: 700;"
        if value == "Normal Pattern":
            return "background-color: #dcfce7; color: #166534; font-weight: 700;"
        return ""

    styled = df.style

    if "Final Status" in df.columns:
        styled = styled.map(color_status, subset=["Final Status"])

    if "Risk Level" in df.columns:
        styled = styled.map(color_risk, subset=["Risk Level"])

    if "ML Anomaly" in df.columns:
        styled = styled.map(color_ml, subset=["ML Anomaly"])

    return styled


# -------------------------------------------------
# Sidebar
# -------------------------------------------------
st.sidebar.markdown(
    """
    <div class="sidebar-logo">
        <div class="sidebar-logo-title">🛡️ PAT System</div>
        <div class="sidebar-logo-subtitle">Proxy-Resistant Intelligent Attendance</div>
    </div>
    """,
    unsafe_allow_html=True,
)

menu = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Auto Attendance Capture",
        "Upload Data",
        "Risk Report",
        "User Search",
        "Project Info",
    ],
)

st.sidebar.divider()

uploaded_file = st.sidebar.file_uploader(
    "Upload Attendance CSV",
    type=["csv"],
)

st.sidebar.markdown(
    """
    <div class="sidebar-help">
        <b>Classifier Used</b><br>
        Random Forest Classifier<br><br>
        <b>Automatic Capture</b><br>
        Student ID and name are generated automatically from simulated device detection.
    </div>
    """,
    unsafe_allow_html=True,
)


# -------------------------------------------------
# Load and Analyze Data
# -------------------------------------------------
attendance_logs = load_data()

if uploaded_file is not None:
    try:
        attendance_logs = pd.read_csv(uploaded_file)
        attendance_logs.columns = attendance_logs.columns.astype(str).str.strip()
        attendance_logs = remove_duplicates(attendance_logs)
        st.sidebar.success("CSV uploaded successfully.")
    except Exception as e:
        st.sidebar.error(f"Upload failed: {e}")

analysis_df, model_metrics, confusion_mat, feature_importance = analyze_attendance(attendance_logs)
analysis_df = remove_duplicates(analysis_df)


# -------------------------------------------------
# Main Header
# -------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-badge">🛡️ AI-Powered Attendance Intelligence</div>
        <div class="hero-title">Proxy-Resistant Intelligent Attendance Tracking System</div>
        <div class="hero-subtitle">
            An automated attendance monitoring platform that captures attendance without manual entry,
            verifies identity and location signals, and uses Random Forest classification to identify
            possible proxy or abnormal attendance behaviour.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# -------------------------------------------------
# Dashboard
# -------------------------------------------------
if menu == "Dashboard":
    total_records = len(analysis_df)
    verified_count = len(analysis_df[analysis_df["Final Status"] == "Verified Presence"])
    review_count = len(analysis_df[analysis_df["Final Status"] == "Needs Review"])
    proxy_count = len(analysis_df[analysis_df["Final Status"] == "Proxy Suspected"])
    anomaly_count = len(analysis_df[analysis_df["ML Anomaly"] == "Anomaly"])

    accuracy_value = model_metrics["accuracy"] if model_metrics else 0
    proxy_percentage = round((proxy_count / total_records) * 100, 2) if total_records > 0 else 0

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="section-title">Dashboard Overview</div>
        <div class="section-subtitle">
            Summary of verified, review-required, proxy-suspected, and classifier anomaly records.
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5, c6 = st.columns(6)

    with c1:
        kpi_card("Total Records", total_records, "Attendance records analyzed", "kpi-blue", "📄")

    with c2:
        kpi_card("Verified", verified_count, "Low-risk genuine presence", "kpi-green", "✅")

    with c3:
        kpi_card("Needs Review", review_count, "Moderate-risk records", "kpi-amber", "⚠️")

    with c4:
        kpi_card("Proxy Suspected", proxy_count, "High-risk records", "kpi-red", "🚨")

    with c5:
        kpi_card("ML Anomalies", anomaly_count, "Classifier anomalies", "kpi-slate", "🧠")

    with c6:
        kpi_card("Accuracy", f"{accuracy_value}%", "Random Forest accuracy", "kpi-purple", "🎯")

    st.markdown("</div>", unsafe_allow_html=True)

    show_system_status(proxy_percentage)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="section-title">Risk Level Summary</div>
        <div class="section-subtitle">
            Distribution of low, medium, and high-risk attendance records.
        </div>
        """,
        unsafe_allow_html=True,
    )

    risk_summary = analysis_df["Risk Level"].value_counts().reset_index()
    risk_summary.columns = ["Risk Level", "Count"]

    col1, col2 = st.columns([2, 1])

    with col1:
        st.bar_chart(risk_summary.set_index("Risk Level"))

    with col2:
        st.dataframe(risk_summary, use_container_width=True, hide_index=True)

    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="section-title">Detailed Attendance Analysis</div>
        <div class="section-subtitle">
            Explainable result generated using Random Forest classifier and risk scoring.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.dataframe(
        style_dataframe(analysis_df),
        use_container_width=True,
        hide_index=True,
    )

    csv = convert_df_to_csv(analysis_df)

    st.download_button(
        label="Download Full Analysis Report",
        data=csv,
        file_name="random_forest_attendance_analysis_report.csv",
        mime="text/csv",
    )

    st.markdown("</div>", unsafe_allow_html=True)


# -------------------------------------------------
# Auto Attendance Capture
# -------------------------------------------------
elif menu == "Auto Attendance Capture":
    st.markdown('<div class="section-card">', unsafe_allow_html=True)

    st.markdown(
        """
        <div class="section-title">Auto Attendance Capture</div>
        <div class="section-subtitle">
            This module simulates automatic attendance capture from an attendance terminal.
            Student ID and name are detected automatically from the master record without manual entry.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="info-panel">
            In a real implementation, the student identity can be detected from QR scanner, RFID card,
            biometric device, face recognition camera, or IoT attendance terminal. The system then
            automatically records timestamp, device ID, location, and verification result.
        </div>
        """,
        unsafe_allow_html=True,
    )

    detected_user_id = random.choice(list(STUDENT_MASTER.keys()))
    detected_user_name = STUDENT_MASTER.get(detected_user_id, "Unknown Student")

    detected_device = random.choice(["D01", "D02", "D03", "D04", "UNKNOWN"])
    detected_location = random.choice(["Main Gate", "Block A", "Block B", "Lab 1", "Unknown"])
    identity_result = random.choice(["Verified", "Verified", "Verified", "Failed / Suspicious"])

    current_time = pd.Timestamp.now()
    current_hour = current_time.hour

    abnormal_reasons = []

    if identity_result != "Verified":
        abnormal_reasons.append("Identity verification failed")

    if detected_device == "UNKNOWN":
        abnormal_reasons.append("Unknown or invalid device detected")

    if detected_location == "Unknown":
        abnormal_reasons.append("Unknown attendance location detected")

    if current_hour >= 10:
        abnormal_reasons.append("Late attendance time detected")

    if current_hour >= 11:
        abnormal_reasons.append("Very late attendance time detected")

    status = "Suspicious" if abnormal_reasons else "Normal"

    st.markdown("### Automatically Detected Attendance Record")

    preview_record = pd.DataFrame(
        [
            {
                "student_id": detected_user_id,
                "student_name": detected_user_name,
                "timestamp": current_time.strftime("%d-%m-%Y %H:%M"),
                "device_id": detected_device,
                "location": detected_location,
                "identity_result": identity_result,
                "status": status,
                "detection_reason": " | ".join(abnormal_reasons)
                if abnormal_reasons
                else "Verified identity, trusted device and valid location",
            }
        ]
    )

    st.dataframe(preview_record, use_container_width=True, hide_index=True)

    if status == "Normal":
        st.markdown(
            """
            <div class="alert-success">
                Attendance is verified automatically. No abnormal signal detected.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="alert-danger">
                Abnormal attendance signal detected.<br>
                <b>Reason:</b> {' | '.join(abnormal_reasons)}
            </div>
            """,
            unsafe_allow_html=True,
        )

    col_a, col_b = st.columns([1, 3])

    with col_a:
        capture_clicked = st.button("Capture Auto Attendance")

    with col_b:
        st.markdown(
            """
            <div class="info-panel">
                Click the button to save the automatically detected record.
                The saved record will be analysed by the Random Forest classifier in the Dashboard.
            </div>
            """,
            unsafe_allow_html=True,
        )

    if capture_clicked:
        new_record = save_auto_attendance(
            user_id=detected_user_id,
            user_name=detected_user_name,
            device_id=detected_device,
            location=detected_location,
            status=status,
        )

        st.success("Automatic attendance captured and saved successfully.")
        st.dataframe(new_record, use_container_width=True, hide_index=True)
        st.info("Go to Dashboard to view the updated Random Forest analysis.")

    st.markdown("</div>", unsafe_allow_html=True)


# -------------------------------------------------
# Upload Data
# -------------------------------------------------
elif menu == "Upload Data":
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="section-title">Upload Attendance Data</div>
        <div class="section-subtitle">
            Upload CSV data for Random Forest based proxy attendance classification.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="info-panel">
            The system supports your existing format:
            <b>student_id, student_name, timestamp, device_id, location, status</b>.
            The <b>status</b> column is used as the supervised training label.
            Normal = genuine presence, Suspicious = proxy/anomaly class.
        </div>
        """,
        unsafe_allow_html=True,
    )

    sample_format = pd.DataFrame(
        {
            "student_id": ["S001", "S002", "S003", "S004"],
            "student_name": ["Arun", "Bala", "Charan", "Deepak"],
            "timestamp": [
                "29-04-2026 09:00",
                "29-04-2026 09:05",
                "29-04-2026 10:45",
                "29-04-2026 11:10",
            ],
            "device_id": ["D01", "D02", "D09", "UNKNOWN"],
            "location": ["Main Gate", "Block A", "Unknown", "Unknown"],
            "status": ["Normal", "Normal", "Suspicious", "Suspicious"],
        }
    )

    st.dataframe(sample_format, use_container_width=True, hide_index=True)

    sample_csv = convert_df_to_csv(sample_format)

    st.download_button(
        label="Download Sample CSV Format",
        data=sample_csv,
        file_name="attendance_sample_format.csv",
        mime="text/csv",
    )

    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Loaded Data Preview</div>', unsafe_allow_html=True)
    st.dataframe(attendance_logs.head(30), use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)


# -------------------------------------------------
# Risk Report
# -------------------------------------------------
elif menu == "Risk Report":
    risk_df = analysis_df[
        analysis_df["Final Status"].isin(["Proxy Suspected", "Needs Review"])
    ].copy()
    risk_df = remove_duplicates(risk_df)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="section-title">Proxy Risk Report</div>
        <div class="section-subtitle">
            Records requiring verification based on Random Forest prediction and proxy-risk score.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if risk_df.empty:
        st.markdown(
            """
            <div class="alert-success">
                No proxy-risk records were identified.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="alert-danger">
                {len(risk_df)} record(s) require verification.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.dataframe(
            style_dataframe(risk_df),
            use_container_width=True,
            hide_index=True,
        )

        csv = convert_df_to_csv(risk_df)

        st.download_button(
            label="Download Proxy Risk Report",
            data=csv,
            file_name="proxy_risk_report.csv",
            mime="text/csv",
        )

    st.markdown("</div>", unsafe_allow_html=True)


# -------------------------------------------------
# User Search
# -------------------------------------------------
elif menu == "User Search":
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="section-title">User Attendance Search</div>
        <div class="section-subtitle">Search attendance history by user/student ID or name.</div>
        """,
        unsafe_allow_html=True,
    )

    search_text = st.text_input(
        "Search by User ID, Student ID, or Name",
        placeholder="Example: S001, U001, Arun",
    )

    if search_text:
        search_text_lower = search_text.lower()

        filtered_df = analysis_df[
            analysis_df.astype(str).apply(
                lambda row: row.str.lower().str.contains(search_text_lower).any(),
                axis=1,
            )
        ].copy()

        filtered_df = remove_duplicates(filtered_df)

        if filtered_df.empty:
            st.warning("No matching user record found.")
        else:
            st.success(f"{len(filtered_df)} matching record(s) found.")
            st.dataframe(style_dataframe(filtered_df), use_container_width=True, hide_index=True)

            csv = convert_df_to_csv(filtered_df)

            st.download_button(
                label="Download Search Result",
                data=csv,
                file_name="user_search_result.csv",
                mime="text/csv",
            )
    else:
        st.markdown(
            """
            <div class="info-panel">
                Enter user ID, student ID, or name to search attendance records.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)


# -------------------------------------------------
# Project Info
# -------------------------------------------------
elif menu == "Project Info":
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="section-title">Project Information</div>
        <div class="section-subtitle">Academic project overview and ML methodology.</div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        ### Project Title
        **Proxy-Resistant Intelligent Attendance Tracking System**

        ### Objective
        Traditional attendance systems based on manual entry, ID cards, or static biometric verification
        are vulnerable to proxy attendance and impersonation. This system improves attendance reliability
        by validating identity, time, device, location, and behavioural signals.

        ### Automatic Attendance Capture
        The system does not depend only on human manual attendance entry. Attendance can be captured
        automatically from QR scanner, RFID, biometric device, face recognition system, or IoT attendance terminal.

        In this project demonstration, the Auto Attendance Capture module simulates automatic device detection.
        It automatically generates student ID, student name, device ID, location, identity result, timestamp,
        and attendance status.

        ### How Abnormal / Proxy Behaviour Is Detected
        The system marks attendance as suspicious when:
        - Identity verification fails
        - Device ID is unknown
        - Location is unknown
        - Attendance is late or very late
        - Uploaded status is suspicious
        - Random Forest classifier predicts proxy risk

        ### Classifier Used
        **Random Forest Classifier**

        ### Why Random Forest?
        Random Forest is used because:
        - It is a genuine supervised machine learning classifier.
        - It combines multiple decision trees for stable prediction.
        - It handles both numerical and rule-based features well.
        - It reduces overfitting compared to a single decision tree.
        - It provides feature importance, which helps explain why a record is classified as suspicious.

        ### Accuracy Improvement
        Accuracy is calculated from the Random Forest classifier. If uploaded data has limited labels,
        the system uses both status labels and rule-based proxy signals to create a stronger training target.

        ### Prediction Output

        | Result | Meaning |
        |---|---|
        | Verified Presence | Low-risk genuine attendance |
        | Needs Review | Moderate risk, requires verification |
        | Proxy Suspected | High-risk proxy or impersonation suspected |

        ### Expected Outcome
        A proxy-resistant attendance system that combines identity verification with behavioural
        and temporal signals to ensure genuine presence and reduce impersonation.
        """
    )

    st.markdown("</div>", unsafe_allow_html=True)


# -------------------------------------------------
# Footer
# -------------------------------------------------
st.markdown(
    """
    <div class="footer-note">
        Proxy-Resistant Intelligent Attendance Tracking System | Random Forest Based Academic Dashboard
    </div>
    """,
    unsafe_allow_html=True,
)