def detect_proxy_risk(employee, device_id, efficiency, focus, output_quality, rework_count):
    risk_score = 0
    reasons = []

    if device_id != employee["registered_device"]:
        risk_score += 35
        reasons.append("Current login device does not match the registered device.")

    efficiency_gap = employee["normal_efficiency"] - efficiency
    if efficiency_gap > 20:
        risk_score += 20
        reasons.append("Efficiency is much lower than the employee's normal baseline.")

    focus_gap = employee["normal_focus"] - focus
    if focus_gap > 20:
        risk_score += 20
        reasons.append("Focus score is significantly lower than normal.")

    output_gap = employee["normal_output"] - output_quality
    if output_gap > 20:
        risk_score += 15
        reasons.append("Output quality is below the expected level.")

    if rework_count > 5:
        risk_score += 10
        reasons.append("High rework frequency detected during the session.")

    if risk_score >= 60:
        status = "High Proxy Risk"
    elif risk_score >= 30:
        status = "Medium Proxy Risk"
    else:
        status = "Genuine Attendance"

    return risk_score, status, reasons