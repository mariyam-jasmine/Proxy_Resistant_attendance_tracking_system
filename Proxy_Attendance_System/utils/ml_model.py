import os
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder


MODEL_PATH = "models/proxy_attendance_model.pkl"


def find_column(df, possible_names):
    normalized_columns = {
        str(col).lower().replace(" ", "").replace("_", ""): col
        for col in df.columns
    }

    for name in possible_names:
        key = name.lower().replace(" ", "").replace("_", "")
        if key in normalized_columns:
            return normalized_columns[key]

    return None


def prepare_training_data(attendance_logs):
    if attendance_logs is None or attendance_logs.empty:
        return None, None, None, None

    df = attendance_logs.copy()
    df.columns = df.columns.astype(str).str.strip()

    student_col = find_column(
        df,
        [
            "student_id",
            "student id",
            "studentid",
            "student",
            "id",
            "roll_no",
            "roll no",
            "rollnumber",
            "roll number",
            "register_no",
            "register no",
            "reg_no",
            "reg no",
            "admission_no",
            "admission no",
            "name",
            "student_name",
            "student name",
            "username",
            "user name",
        ],
    )

    timestamp_col = find_column(
        df,
        [
            "timestamp",
            "time",
            "date",
            "date_time",
            "datetime",
            "date time",
            "attendance_time",
            "attendance time",
            "created_at",
            "created at",
            "marked_time",
            "marked time",
            "entry_time",
            "entry time",
            "login_time",
            "login time",
        ],
    )

    status_col = find_column(
        df,
        [
            "status",
            "attendance_status",
            "attendance status",
            "result",
            "label",
            "proxy",
            "is_proxy",
            "is proxy",
            "anomaly",
            "remarks",
            "attendance",
            "type",
        ],
    )

    if student_col is None:
        student_col = df.columns[0]

    if timestamp_col is None:
        df["timestamp"] = pd.Timestamp.now()
        timestamp_col = "timestamp"

    if status_col is None:
        df["status"] = "Normal"
        status_col = "status"

    df[timestamp_col] = pd.to_datetime(df[timestamp_col], errors="coerce")

    if df[timestamp_col].isna().all():
        df[timestamp_col] = pd.Timestamp.now()

    df = df.dropna(subset=[timestamp_col])

    if df.empty:
        return None, None, None, None

    df["hour"] = df[timestamp_col].dt.hour
    df["day"] = df[timestamp_col].dt.dayofweek

    student_encoder = LabelEncoder()
    df["student_id_encoded"] = student_encoder.fit_transform(
        df[student_col].astype(str)
    )

    status_encoder = LabelEncoder()
    y = status_encoder.fit_transform(df[status_col].astype(str))

    X = df[["student_id_encoded", "hour", "day"]]

    return X, y, student_encoder, status_encoder


def train_model(attendance_logs):
    X, y, student_encoder, status_encoder = prepare_training_data(attendance_logs)

    if X is None or y is None or len(X) == 0:
        return None

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X, y)

    model_data = {
        "model": model,
        "student_encoder": student_encoder,
        "status_encoder": status_encoder,
    }

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model_data, MODEL_PATH)

    return model_data


def load_or_train_model(attendance_logs):
    if os.path.exists(MODEL_PATH):
        try:
            if os.path.getsize(MODEL_PATH) == 0:
                raise EOFError("Model file is empty")

            model_data = joblib.load(MODEL_PATH)

            if not isinstance(model_data, dict) or "model" not in model_data:
                raise ValueError("Invalid model format")

            return model_data

        except Exception:
            try:
                os.remove(MODEL_PATH)
            except Exception:
                pass

    return train_model(attendance_logs)


def predict_anomaly(model_data=None, student_id=None, timestamp=None, model=None, **kwargs):
    if model_data is None and model is not None:
        model_data = model

    if student_id is None:
        student_id = (
            kwargs.get("student")
            or kwargs.get("student_id")
            or kwargs.get("student_name")
            or kwargs.get("name")
        )

    if timestamp is None:
        timestamp = (
            kwargs.get("time")
            or kwargs.get("date_time")
            or kwargs.get("datetime")
            or kwargs.get("date")
        )

    if model_data is None:
        return "Model not trained"

    if student_id is None:
        return "Student ID missing"

    if timestamp is None:
        timestamp = pd.Timestamp.now()

    try:
        ml_model = model_data["model"]
        student_encoder = model_data["student_encoder"]
        status_encoder = model_data["status_encoder"]

        timestamp = pd.to_datetime(timestamp, errors="coerce")

        if pd.isna(timestamp):
            return "Invalid timestamp"

        hour = timestamp.hour
        day = timestamp.dayofweek

        student_id = str(student_id)

        if student_id in student_encoder.classes_:
            student_id_encoded = student_encoder.transform([student_id])[0]
        else:
            student_id_encoded = 0

        input_data = pd.DataFrame(
            [[student_id_encoded, hour, day]],
            columns=["student_id_encoded", "hour", "day"]
        )

        prediction = ml_model.predict(input_data)[0]
        predicted_label = status_encoder.inverse_transform([prediction])[0]

        predicted_label_lower = str(predicted_label).lower()

        if predicted_label_lower in [
            "proxy",
            "suspicious",
            "anomaly",
            "fake",
            "fraud",
            "1",
            "yes",
            "true",
        ]:
            return "Suspicious"

        return "Normal"

    except Exception as e:
        return f"Prediction error: {e}"