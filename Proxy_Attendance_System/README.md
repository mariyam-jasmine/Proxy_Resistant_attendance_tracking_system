# Proxy-Resistant Intelligent Attendance Tracking System

## Project Description

This project is a Proxy-Resistant Intelligent Attendance Tracking System built using Python, Streamlit, and Machine Learning.

Traditional attendance systems using manual entry, ID cards, or static biometric verification can be affected by proxy attendance and impersonation. This system improves attendance validation by checking identity verification, registered device, work efficiency, focus pattern, output quality, and rework frequency.

## Objective

To create a smart attendance system that can identify genuine attendance and detect possible proxy attendance using task-level behavior and machine learning-based anomaly detection.

## Features

- Employee identity verification
- Registered device validation
- Efficiency tracking
- Focus score tracking
- Output quality monitoring
- Rework frequency checking
- Proxy risk score calculation
- Machine learning-based abnormal behavior detection
- Manager-friendly explainable insights
- Dashboard using Streamlit

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Joblib

## Project Structure

```text
Proxy_Attendance_System/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── employee_data.csv
│   └── attendance_logs.csv
│
├── models/
│   └── anomaly_model.pkl
│
├── utils/
│   ├── __init__.py
│   ├── risk_detection.py
│   └── ml_model.py
│
└── screenshots/