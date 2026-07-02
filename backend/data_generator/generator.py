"""
FocusGuard AI - Synthetic Data Generator
Generates realistic behavioral data for prototype demonstration
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import json
import os

random.seed(42)
np.random.seed(42)

# App definitions with distraction weights
APP_PROFILES = {
    "vscode":        {"category": "productive",      "distraction": 0.05, "avg_session": 45},
    "pycharm":       {"category": "productive",      "distraction": 0.05, "avg_session": 40},
    "notion":        {"category": "productive",      "distraction": 0.10, "avg_session": 20},
    "chrome_docs":   {"category": "productive",      "distraction": 0.10, "avg_session": 25},
    "zoom":          {"category": "communication",   "distraction": 0.30, "avg_session": 35},
    "slack":         {"category": "communication",   "distraction": 0.45, "avg_session": 8},
    "gmail":         {"category": "communication",   "distraction": 0.40, "avg_session": 10},
    "whatsapp":      {"category": "social",          "distraction": 0.85, "avg_session": 6},
    "instagram":     {"category": "social",          "distraction": 0.92, "avg_session": 12},
    "twitter":       {"category": "social",          "distraction": 0.88, "avg_session": 9},
    "youtube":       {"category": "entertainment",   "distraction": 0.90, "avg_session": 18},
    "netflix":       {"category": "entertainment",   "distraction": 0.95, "avg_session": 45},
    "chrome_news":   {"category": "entertainment",   "distraction": 0.70, "avg_session": 7},
    "spotify":       {"category": "neutral",         "distraction": 0.15, "avg_session": 60},
    "terminal":      {"category": "productive",      "distraction": 0.05, "avg_session": 30},
    "postman":       {"category": "productive",      "distraction": 0.05, "avg_session": 20},
    "figma":         {"category": "productive",      "distraction": 0.08, "avg_session": 35},
    "stackoverflow": {"category": "productive",      "distraction": 0.12, "avg_session": 8},
}

# User persona definitions
USER_PERSONAS = {
    "focused_dev": {
        "name": "Focused Developer",
        "productive_bias": 0.75,
        "social_bias": 0.10,
        "peak_hours": [9, 10, 11, 14, 15, 16],
        "break_frequency": 90,
    },
    "distracted_student": {
        "name": "Distracted Student",
        "productive_bias": 0.40,
        "social_bias": 0.45,
        "peak_hours": [10, 11, 20, 21],
        "break_frequency": 30,
    },
    "balanced_worker": {
        "name": "Balanced Professional",
        "productive_bias": 0.60,
        "social_bias": 0.25,
        "peak_hours": [9, 10, 14, 15],
        "break_frequency": 60,
    },
}


def get_productivity_multiplier(hour: int, persona: dict) -> float:
    """Returns focus multiplier based on time of day and persona"""
    base = 0.5
    if hour in persona["peak_hours"]:
        base = 0.90
    elif 6 <= hour <= 8:
        base = 0.55
    elif 12 <= hour <= 13:
        base = 0.45
    elif 17 <= hour <= 19:
        base = 0.50
    elif hour >= 22 or hour <= 5:
        base = 0.30
    noise = np.random.normal(0, 0.08)
    return max(0.1, min(1.0, base + noise))


def pick_app(persona: dict, hour: int) -> str:
    """Pick next app based on persona and time"""
    productive_apps = [a for a, p in APP_PROFILES.items() if p["category"] == "productive"]
    social_apps = [a for a, p in APP_PROFILES.items() if p["category"] == "social"]
    comm_apps = [a for a, p in APP_PROFILES.items() if p["category"] == "communication"]
    entertain_apps = [a for a, p in APP_PROFILES.items() if p["category"] == "entertainment"]
    neutral_apps = [a for a, p in APP_PROFILES.items() if p["category"] == "neutral"]

    mult = get_productivity_multiplier(hour, persona)
    prod_prob = persona["productive_bias"] * mult
    social_prob = persona["social_bias"] * (1 - mult * 0.5)
    comm_prob = 0.15
    entertain_prob = max(0, 1 - prod_prob - social_prob - comm_prob - 0.05)
    neutral_prob = 0.05

    total = prod_prob + social_prob + comm_prob + entertain_prob + neutral_prob
    probs = [prod_prob/total, social_prob/total, comm_prob/total, entertain_prob/total, neutral_prob/total]

    category = random.choices(
        ["productive", "social", "communication", "entertainment", "neutral"],
        weights=probs
    )[0]

    pool = {"productive": productive_apps, "social": social_apps,
            "communication": comm_apps, "entertainment": entertain_apps,
            "neutral": neutral_apps}
    return random.choice(pool[category])


def generate_day_sessions(date: datetime, persona_key: str, user_id: int) -> list:
    """Generate all app sessions for a single day"""
    persona = USER_PERSONAS[persona_key]
    sessions = []
    current_time = date.replace(hour=8, minute=random.randint(0, 45), second=0)
    end_of_day = date.replace(hour=21, minute=0, second=0)

    while current_time < end_of_day:
        hour = current_time.hour
        app = pick_app(persona, hour)
        profile = APP_PROFILES[app]

        duration_minutes = max(1, int(np.random.exponential(profile["avg_session"])))
        duration_minutes = min(duration_minutes, 120)

        end_time = current_time + timedelta(minutes=duration_minutes)

        mult = get_productivity_multiplier(hour, persona)
        distraction_score = profile["distraction"] * (1 + (1 - mult) * 0.5)
        focus_contribution = max(0, 1 - distraction_score) * duration_minutes

        sessions.append({
            "user_id": user_id,
            "date": date.strftime("%Y-%m-%d"),
            "app_name": app,
            "category": profile["category"],
            "start_time": current_time.strftime("%Y-%m-%d %H:%M:%S"),
            "end_time": end_time.strftime("%Y-%m-%d %H:%M:%S"),
            "duration_minutes": duration_minutes,
            "distraction_score": round(distraction_score, 3),
            "focus_contribution": round(focus_contribution, 2),
            "hour": hour,
            "persona": persona_key,
        })

        gap = random.randint(0, 3)
        current_time = end_time + timedelta(minutes=gap)

    return sessions


def compute_daily_metrics(sessions: list, date: str, user_id: int) -> dict:
    """Compute aggregated daily focus metrics from sessions"""
    day_sessions = [s for s in sessions if s["date"] == date and s["user_id"] == user_id]
    if not day_sessions:
        return {}

    total_minutes = sum(s["duration_minutes"] for s in day_sessions)
    productive_minutes = sum(
        s["duration_minutes"] for s in day_sessions
        if s["category"] == "productive"
    )
    social_minutes = sum(
        s["duration_minutes"] for s in day_sessions
        if s["category"] == "social"
    )
    focus_total = sum(s["focus_contribution"] for s in day_sessions)

    context_switches = len(day_sessions)
    distraction_events = sum(1 for s in day_sessions if s["distraction_score"] > 0.6)
    notifications = int(np.random.poisson(context_switches * 0.8))

    raw_score = (focus_total / max(total_minutes, 1)) * 100
    switch_penalty = min(20, context_switches * 0.3)
    notification_penalty = min(10, notifications * 0.2)
    focus_score = max(0, min(100, raw_score - switch_penalty - notification_penalty))
    focus_score = round(focus_score + np.random.normal(0, 2), 1)

    peak_hour = max(
        set(s["hour"] for s in day_sessions),
        key=lambda h: sum(
            s["focus_contribution"] for s in day_sessions if s["hour"] == h
        )
    )

    top_distractor = max(
        [s for s in day_sessions if s["distraction_score"] > 0.5],
        key=lambda s: s["distraction_score"] * s["duration_minutes"],
        default=day_sessions[0]
    )["app_name"]

    return {
        "user_id": user_id,
        "date": date,
        "focus_score": max(0, min(100, focus_score)),
        "total_active_minutes": total_minutes,
        "productive_minutes": productive_minutes,
        "social_minutes": social_minutes,
        "deep_focus_minutes": max(0, productive_minutes - int(context_switches * 1.5)),
        "context_switches": context_switches,
        "distraction_events": distraction_events,
        "notifications_received": notifications,
        "peak_focus_hour": peak_hour,
        "top_distractor_app": top_distractor,
        "productivity_ratio": round(productive_minutes / max(total_minutes, 1), 3),
    }


def generate_dataset(n_users: int = 10, n_days: int = 30) -> dict:
    """Generate complete dataset for all users across all days"""
    print(f"Generating data for {n_users} users over {n_days} days...")

    all_sessions = []
    all_daily_metrics = []
    users = []

    persona_keys = list(USER_PERSONAS.keys())

    for user_id in range(1, n_users + 1):
        persona_key = persona_keys[(user_id - 1) % len(persona_keys)]
        persona = USER_PERSONAS[persona_key]
        users.append({
            "user_id": user_id,
            "name": f"User {user_id}",
            "persona": persona_key,
            "persona_label": persona["name"],
            "email": f"user{user_id}@focusguard.demo",
        })

        end_date = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        for day_offset in range(n_days, 0, -1):
            date = end_date - timedelta(days=day_offset)
            if date.weekday() >= 5:
                continue
            sessions = generate_day_sessions(date, persona_key, user_id)
            all_sessions.extend(sessions)
            metrics = compute_daily_metrics(all_sessions, date.strftime("%Y-%m-%d"), user_id)
            if metrics:
                all_daily_metrics.append(metrics)

        print(f"  User {user_id} ({persona['name']}): done")

    return {
        "users": users,
        "sessions": all_sessions,
        "daily_metrics": all_daily_metrics,
    }


def save_dataset(data: dict, output_dir: str = "/app/data"):
    """Save generated dataset to JSON files"""
    os.makedirs(output_dir, exist_ok=True)

    for key, records in data.items():
        path = os.path.join(output_dir, f"{key}.json")
        with open(path, "w") as f:
            json.dump(records, f, indent=2, default=str)
        print(f"Saved {len(records)} records → {path}")


if __name__ == "__main__":
    data = generate_dataset(n_users=10, n_days=30)
    save_dataset(data, output_dir="./generated_data")
    print("\nDataset generation complete!")
    print(f"  Users:          {len(data['users'])}")
    print(f"  Sessions:       {len(data['sessions'])}")
    print(f"  Daily metrics:  {len(data['daily_metrics'])}")
