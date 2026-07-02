"""
FocusGuard AI - FastAPI Backend
All API endpoints for the prototype
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import json
import os
import sys
import random
from datetime import datetime, timedelta

sys.path.append("/app")
from ml_engine.engine import (
    FocusScoreModel, DistractionDetector, FocusDegradationPredictor,
    RecommendationEngine, LiveFocusSimulator, engineer_features
)
from data_generator.generator import APP_PROFILES

app = FastAPI(title="FocusGuard AI API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global state ──────────────────────────────
DATA_DIR = os.getenv("DATA_DIR", "/app/data")
MODEL_DIR = os.getenv("MODEL_DIR", "/app/models")

_data = {}
_focus_model = FocusScoreModel()
_detector = DistractionDetector()
_predictor = FocusDegradationPredictor()
_recommender = RecommendationEngine()
_simulators = {}   # user_id → LiveFocusSimulator


def load_data():
    global _data
    for name in ["users", "sessions", "daily_metrics"]:
        path = f"{DATA_DIR}/{name}.json"
        if os.path.exists(path):
            with open(path) as f:
                _data[name] = json.load(f)
    print(f"Data loaded: {', '.join(f'{k}={len(v)}' for k,v in _data.items())}")


def load_models():
    fm_path = f"{MODEL_DIR}/focus_score_model.pkl"
    dd_path = f"{MODEL_DIR}/distraction_detector.pkl"
    if os.path.exists(fm_path):
        _focus_model.load(fm_path)
        print("FocusScoreModel loaded")
    if os.path.exists(dd_path):
        _detector.load(dd_path)
        print("DistractionDetector loaded")


@app.on_event("startup")
async def startup():
    load_data()
    load_models()


# ── Helper ────────────────────────────────────

def get_user_metrics(user_id: int) -> list:
    return [m for m in _data.get("daily_metrics", []) if m["user_id"] == user_id]


def get_user_sessions(user_id: int) -> list:
    return [s for s in _data.get("sessions", []) if s["user_id"] == user_id]


# ── Routes ────────────────────────────────────

@app.get("/")
def root():
    return {"service": "FocusGuard AI", "status": "running", "version": "1.0.0"}


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "data_loaded": bool(_data),
        "models_loaded": _focus_model.is_trained,
        "users": len(_data.get("users", [])),
        "records": len(_data.get("daily_metrics", [])),
    }


# ── Users ─────────────────────────────────────

@app.get("/users")
def list_users():
    return _data.get("users", [])


@app.get("/users/{user_id}")
def get_user(user_id: int):
    users = [u for u in _data.get("users", []) if u["user_id"] == user_id]
    if not users:
        raise HTTPException(404, "User not found")
    return users[0]


# ── Dashboard ─────────────────────────────────

@app.get("/dashboard/{user_id}")
def dashboard(user_id: int):
    metrics = get_user_metrics(user_id)
    if not metrics:
        raise HTTPException(404, "No data for user")

    metrics_sorted = sorted(metrics, key=lambda m: m["date"])
    today = metrics_sorted[-1]
    yesterday = metrics_sorted[-2] if len(metrics_sorted) >= 2 else today

    score_change = round(today["focus_score"] - yesterday["focus_score"], 1)
    weekly = metrics_sorted[-5:]
    weekly_avg = round(sum(m["focus_score"] for m in weekly) / len(weekly), 1)

    prediction = _predictor.predict_next_day(metrics_sorted)
    anomaly = _detector.predict(today)
    recommendations = _recommender.generate(today, prediction)

    return {
        "user_id": user_id,
        "today": today,
        "score_change_from_yesterday": score_change,
        "weekly_avg_score": weekly_avg,
        "weekly_scores": [{"date": m["date"], "score": m["focus_score"]} for m in weekly],
        "prediction": prediction,
        "anomaly": anomaly,
        "recommendations": recommendations,
    }


# ── Focus Analytics ───────────────────────────

@app.get("/analytics/{user_id}/weekly")
def weekly_analytics(user_id: int):
    metrics = sorted(get_user_metrics(user_id), key=lambda m: m["date"])
    last_10 = metrics[-10:]

    hourly_focus = {}
    for s in get_user_sessions(user_id)[-500:]:
        h = s["hour"]
        hourly_focus.setdefault(h, []).append(1 - s["distraction_score"])

    peak_hours = sorted(
        {h: round(sum(v)/len(v)*100, 1) for h, v in hourly_focus.items()}.items(),
        key=lambda x: x[1], reverse=True
    )[:3]

    app_time = {}
    for s in get_user_sessions(user_id)[-200:]:
        app_time[s["app_name"]] = app_time.get(s["app_name"], 0) + s["duration_minutes"]

    top_apps = sorted(app_time.items(), key=lambda x: x[1], reverse=True)[:8]

    return {
        "user_id": user_id,
        "daily_scores": [{"date": m["date"], "score": m["focus_score"],
                          "productive_min": m["productive_minutes"],
                          "switches": m["context_switches"]} for m in last_10],
        "peak_focus_hours": [{"hour": h, "avg_focus": s} for h, s in peak_hours],
        "top_apps": [{"app": a, "minutes": round(t)} for a, t in top_apps],
        "avg_focus_score": round(sum(m["focus_score"] for m in last_10) / len(last_10), 1),
        "avg_deep_focus_min": round(sum(m["deep_focus_minutes"] for m in last_10) / len(last_10), 1),
        "avg_context_switches": round(sum(m["context_switches"] for m in last_10) / len(last_10), 1),
    }


@app.get("/analytics/{user_id}/distraction-patterns")
def distraction_patterns(user_id: int):
    sessions = get_user_sessions(user_id)[-500:]

    # Distraction by hour
    hourly = {}
    for s in sessions:
        h = s["hour"]
        hourly.setdefault(h, []).append(s["distraction_score"])
    hourly_avg = {h: round(sum(v)/len(v), 3) for h, v in hourly.items()}

    # Distraction by app category
    by_category = {}
    for s in sessions:
        cat = s["category"]
        by_category.setdefault(cat, {"total_min": 0, "distraction_sum": 0, "count": 0})
        by_category[cat]["total_min"] += s["duration_minutes"]
        by_category[cat]["distraction_sum"] += s["distraction_score"]
        by_category[cat]["count"] += 1

    category_summary = [
        {"category": cat, "total_minutes": round(v["total_min"]),
         "avg_distraction": round(v["distraction_sum"]/v["count"], 3)}
        for cat, v in by_category.items()
    ]

    # Top distractors
    distraction_by_app = {}
    for s in sessions:
        if s["distraction_score"] > 0.5:
            distraction_by_app[s["app_name"]] = distraction_by_app.get(s["app_name"], 0) + s["duration_minutes"]
    top_distractors = sorted(distraction_by_app.items(), key=lambda x: x[1], reverse=True)[:5]

    return {
        "user_id": user_id,
        "distraction_by_hour": [{"hour": h, "avg_distraction": v}
                                  for h, v in sorted(hourly_avg.items())],
        "distraction_by_category": category_summary,
        "top_distractors": [{"app": a, "distracted_minutes": round(m)}
                             for a, m in top_distractors],
    }


# ── Live Focus Score ───────────────────────────

@app.get("/live/{user_id}")
def live_focus(user_id: int):
    if user_id not in _simulators:
        _simulators[user_id] = LiveFocusSimulator()
        # Initialize score from latest real data
        metrics = get_user_metrics(user_id)
        if metrics:
            last = sorted(metrics, key=lambda m: m["date"])[-1]
            _simulators[user_id].current_score = last["focus_score"]
    return _simulators[user_id].tick(user_id)


# ── Focus Sessions ─────────────────────────────

class SessionStartRequest(BaseModel):
    user_id: int
    planned_duration_minutes: int = 90
    goal: Optional[str] = "deep_work"

_active_sessions = {}

@app.post("/sessions/start")
def start_session(req: SessionStartRequest):
    _active_sessions[req.user_id] = {
        "user_id": req.user_id,
        "start_time": datetime.now().isoformat(),
        "planned_duration": req.planned_duration_minutes,
        "goal": req.goal,
        "status": "active",
    }
    return {"message": "Session started", "session": _active_sessions[req.user_id]}


@app.post("/sessions/end/{user_id}")
def end_session(user_id: int):
    if user_id not in _active_sessions:
        raise HTTPException(404, "No active session")
    session = _active_sessions.pop(user_id)
    start = datetime.fromisoformat(session["start_time"])
    actual_duration = int((datetime.now() - start).total_seconds() / 60)
    completion_pct = min(100, round(actual_duration / session["planned_duration"] * 100))
    score_earned = round(completion_pct * 0.8 + random.randint(5, 20))
    return {
        "message": "Session ended",
        "actual_duration_minutes": actual_duration,
        "completion_percentage": completion_pct,
        "focus_points_earned": score_earned,
    }


@app.get("/sessions/active/{user_id}")
def get_active_session(user_id: int):
    if user_id not in _active_sessions:
        return {"active": False}
    session = _active_sessions[user_id]
    start = datetime.fromisoformat(session["start_time"])
    elapsed = int((datetime.now() - start).total_seconds() / 60)
    return {"active": True, "session": session, "elapsed_minutes": elapsed}


# ── Goals ─────────────────────────────────────

_default_goals = {
    1: [
        {"id": 1, "name": "4h deep focus/day", "target": 240, "unit": "minutes",
         "metric": "deep_focus_minutes", "icon": "clock"},
        {"id": 2, "name": "Focus score ≥ 75", "target": 75, "unit": "points",
         "metric": "focus_score", "icon": "chart-bar"},
        {"id": 3, "name": "Max 10 interruptions", "target": 10, "unit": "switches",
         "metric": "context_switches", "icon": "bell", "lower_is_better": True},
    ]
}

@app.get("/goals/{user_id}")
def get_goals(user_id: int):
    goals = _default_goals.get(user_id, _default_goals[1])
    metrics = get_user_metrics(user_id)
    if not metrics:
        return goals
    today = sorted(metrics, key=lambda m: m["date"])[-1]

    result = []
    for g in goals:
        current = today.get(g["metric"], 0)
        if g.get("lower_is_better"):
            pct = max(0, round((1 - current/g["target"]) * 100 + 100))
            achieved = current <= g["target"]
        else:
            pct = min(100, round(current / g["target"] * 100))
            achieved = current >= g["target"]
        result.append({**g, "current": current, "progress_pct": pct, "achieved": achieved})
    return result


# ── Recommendations ────────────────────────────

@app.get("/recommendations/{user_id}")
def get_recommendations(user_id: int):
    metrics = get_user_metrics(user_id)
    if not metrics:
        raise HTTPException(404, "No data")
    metrics_sorted = sorted(metrics, key=lambda m: m["date"])
    today = metrics_sorted[-1]
    prediction = _predictor.predict_next_day(metrics_sorted)
    return {
        "user_id": user_id,
        "generated_at": datetime.now().isoformat(),
        "recommendations": _recommender.generate(today, prediction),
        "prediction": prediction,
    }


# ── Admin / Platform Stats ─────────────────────

@app.get("/admin/stats")
def admin_stats():
    metrics = _data.get("daily_metrics", [])
    users = _data.get("users", [])
    if not metrics:
        return {}
    avg_score = round(sum(m["focus_score"] for m in metrics) / len(metrics), 1)
    avg_switches = round(sum(m["context_switches"] for m in metrics) / len(metrics), 1)
    avg_productive = round(sum(m["productive_minutes"] for m in metrics) / len(metrics), 1)

    by_user = {}
    for m in metrics:
        uid = m["user_id"]
        by_user.setdefault(uid, []).append(m["focus_score"])
    user_avgs = [{"user_id": uid, "avg_score": round(sum(s)/len(s), 1)}
                 for uid, s in by_user.items()]
    user_avgs.sort(key=lambda x: x["avg_score"], reverse=True)

    return {
        "total_users": len(users),
        "total_records": len(metrics),
        "platform_avg_focus_score": avg_score,
        "platform_avg_context_switches": avg_switches,
        "platform_avg_productive_minutes": avg_productive,
        "top_users": user_avgs[:5],
        "models_loaded": {
            "focus_scorer": _focus_model.is_trained,
            "distraction_detector": _detector.is_trained,
        },
    }
