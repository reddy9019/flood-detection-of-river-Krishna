def get_alert_level(scenario: str, rainfall: str) -> tuple:
    '''
    Determines alert level and relevant messages based on scenario selections.
    
    Returns:
        tuple: (alert_type, list_of_messages)
    '''
    if scenario == "August 2019 (Flood)" and rainfall == "Heavy Rainfall":
        return "critical", [
            "🔴 CRITICAL: Severe flood risk detected",
            "⚠ Immediate evacuation recommended",
            "📍 High-risk zones identified near river banks"
        ]
    elif scenario == "August 2019 (Flood)" and rainfall == "Normal Rainfall":
        return "warning", [
            "🟡 Moderate flood risk detected",
            "⚠ Monitor water levels closely"
        ]
    elif scenario == "July 2019 (Pre-flood)":
        return "safe", [
            "🟢 No significant flood risk",
            "ℹ Pre-flood baseline conditions"
        ]
    else:
        return "info", ["Please select a scenario to view alert levels."]
