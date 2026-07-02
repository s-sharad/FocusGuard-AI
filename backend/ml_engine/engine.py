"""
FocusGuard AI - ML Engine
Focus scoring, distraction detection, and recommendation generation
"""

import numpy as np
import pandas as pd
import json
import os
import joblib
from datetime import datetime, timedelta
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, mean_absolute_error

from data_generator.generator import APP_PROFILES


# ─────────────────────────────────────────────
# 1. FEATURE ENGINEERING
# ─────────────────────────────────────────────

def engineer_features(daily_metrics: list) -> pd.DataFrame:
    """Build ML feature matrix from daily metrics"""
    df = pd.DataFrame(daily_metrics)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["user_id", "date"]).reset_index(drop=True)

    # Rolling features (3-day window per user)
    df["rolling_focus_3d"] = df.groupby("user_id")["focus_score"].transform(
        lambda x: x.shift(1).rolling(3, min_periods=1).mean()
    )
    df["rolling_switches_3d"] = df.groupby("user_id")["context_switches"].transform(
        lambda x: x.shift(1).rolling(3, min_periods=1).mean()
    )
    df["focus_trend"] = df["focus_score"] - df["rolling_focus_3d"]

    # Derived ratios
    df["distraction_ratio"] = df["distraction_events"] / df["context_switches"].clip(lower=1)
    df["notification_density"] = df["notifications_received"] / df["total_active_minutes"].clip(lower=1)
    df["productive_efficiency"] = df["productive_minutes"] / df["total_active_minutes"].clip(lower=1)
    df["deep_focus_ratio"] = df["deep_focus_minutes"] / df["productive_minutes"].clip(lower=1)

    # Time features
    df["day_of_week"] = df["date"].dt.dayofweek
    df["is_monday"] = (df["day_of_week"] == 0).astype(int)
    df["is_friday"] = (df["day_of_week"] == 4).astype(int)

    # Focus fatigue: high switches + low score = fatigue
    df["fatigue_index"] = (df["context_switches"] * df["distraction_ratio"]) / \
                          df["focus_score"].clip(lower=1) * 10

    return df


FEATURE_COLS = [
    "context_switches", "distraction_events", "notifications_received",
    "productive_minutes", "total_active_minutes", "deep_focus_minutes",
    "social_minutes", "rolling_focus_3d", "rolling_switches_3d",
    "distraction_ratio", "notification_density", "productive_efficiency",
    "deep_focus_ratio", "day_of_week", "fatigue_index",
]


# ─────────────────────────────────────────────
# 2. FOCUS SCORE MODEL (XGBoost Regressor)
# ─────────────────────────────────────────────

class FocusScoreModel:
    def __init__(self):
        self.model = xgb.XGBRegressor(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbosity=0,
        )
        self.scaler = StandardScaler()
        self.is_trained = False

    def train(self, df: pd.DataFrame):
        df = df.dropna(subset=FEATURE_COLS + ["focus_score"])
        X = df[FEATURE_COLS].fillna(0)
        y = df["focus_score"]

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        self.model.fit(X_train_scaled, y_train)
        preds = self.model.predict(X_test_scaled)
        mae = mean_absolute_error(y_test, preds)
        print(f"  FocusScoreModel MAE: {mae:.2f} points")
        self.is_trained = True
        return mae

    def predict(self, features: dict) -> float:
        if not self.is_trained:
            return self._heuristic_score(features)
        # Engineer derived features that may be missing from raw dict
        row = dict(features)
        row.setdefault("rolling_focus_3d", row.get("focus_score", 70))
        row.setdefault("rolling_switches_3d", row.get("context_switches", 15))
        row.setdefault("focus_trend", 0)
        total = max(row.get("total_active_minutes", 1), 1)
        productive = row.get("productive_minutes", 0)
        switches = max(row.get("context_switches", 1), 1)
        dist_events = row.get("distraction_events", 0)
        notifs = row.get("notifications_received", 0)
        row.setdefault("distraction_ratio", dist_events / switches)
        row.setdefault("notification_density", notifs / total)
        row.setdefault("productive_efficiency", productive / total)
        row.setdefault("deep_focus_ratio", row.get("deep_focus_minutes", 0) / max(productive, 1))
        row.setdefault("day_of_week", 2)
        row.setdefault("is_monday", 0)
        row.setdefault("is_friday", 0)
        dist_ratio = row["distraction_ratio"]
        focus_score = row.get("focus_score", 70)
        row.setdefault("fatigue_index", (switches * dist_ratio) / max(focus_score, 1) * 10)
        X = pd.DataFrame([row])[FEATURE_COLS].fillna(0)
        X_scaled = self.scaler.transform(X)
        score = self.model.predict(X_scaled)[0]
        return float(np.clip(score, 0, 100))

    def _heuristic_score(self, features: dict) -> float:
        """Fallback heuristic when model not trained"""
        prod_ratio = features.get("productive_efficiency", 0.5)
        switch_penalty = min(25, features.get("context_switches", 10) * 0.4)
        notif_penalty = min(10, features.get("notifications_received", 5) * 0.3)
        score = prod_ratio * 100 - switch_penalty - notif_penalty
        return float(np.clip(score + np.random.normal(0, 3), 0, 100))

    def get_feature_importance(self) -> dict:
        if not self.is_trained:
            return {}
        importance = self.model.feature_importances_
        return dict(sorted(
            zip(FEATURE_COLS, importance),
            key=lambda x: x[1], reverse=True
        ))

    def save(self, path: str):
        joblib.dump({"model": self.model, "scaler": self.scaler}, path)
        print(f"  FocusScoreModel saved → {path}")

    def load(self, path: str):
        data = joblib.load(path)
        self.model = data["model"]
        self.scaler = data["scaler"]
        self.is_trained = True


# ─────────────────────────────────────────────
# 3. DISTRACTION ANOMALY DETECTOR (Isolation Forest)
# ─────────────────────────────────────────────

class DistractionDetector:
    def __init__(self):
        self.model = Pipeline([
            ("scaler", StandardScaler()),
            ("iso", IsolationForest(contamination=0.15, random_state=42, n_estimators=100)),
        ])
        self.is_trained = False

    ANOMALY_FEATURES = [
        "context_switches", "distraction_events",
        "notifications_received", "distraction_ratio",
        "notification_density", "fatigue_index",
    ]

    def train(self, df: pd.DataFrame):
        X = df[self.ANOMALY_FEATURES].fillna(0)
        self.model.fit(X)
        self.is_trained = True
        n_anomalies = (self.model.predict(X) == -1).sum()
        print(f"  DistractionDetector trained — {n_anomalies} anomaly days detected in training set")

    def predict(self, features: dict) -> dict:
        row = dict(features)
        switches = max(row.get("context_switches", 1), 1)
        total = max(row.get("total_active_minutes", 1), 1)
        dist_events = row.get("distraction_events", 0)
        notifs = row.get("notifications_received", 0)
        focus_score = row.get("focus_score", 70)
        row.setdefault("distraction_ratio", dist_events / switches)
        row.setdefault("notification_density", notifs / total)
        row.setdefault("fatigue_index", (switches * row["distraction_ratio"]) / max(focus_score, 1) * 10)
        X = pd.DataFrame([row])[self.ANOMALY_FEATURES].fillna(0)
        if self.is_trained:
            label = self.model.predict(X)[0]
            score = self.model.decision_function(X)[0]
            is_anomaly = label == -1
        else:
            distraction_ratio = features.get("distraction_ratio", 0)
            is_anomaly = distraction_ratio > 0.6
            score = -distraction_ratio

        severity = "high" if score < -0.2 else "medium" if score < 0 else "low"
        return {
            "is_distraction_anomaly": bool(is_anomaly),
            "anomaly_score": round(float(score), 4),
            "severity": severity if is_anomaly else "none",
        }

    def save(self, path: str):
        joblib.dump(self.model, path)
        print(f"  DistractionDetector saved → {path}")

    def load(self, path: str):
        self.model = joblib.load(path)
        self.is_trained = True


# ─────────────────────────────────────────────
# 4. FOCUS DEGRADATION PREDICTOR (Time-series)
# ─────────────────────────────────────────────

class FocusDegradationPredictor:
    """
    Predicts tomorrow's focus score based on recent trend.
    Uses weighted moving average + fatigue signal.
    """

    def predict_next_day(self, recent_metrics: list) -> dict:
        if not recent_metrics:
            return {"predicted_score": 70.0, "risk_level": "medium", "confidence": 0.5}

        scores = [m["focus_score"] for m in recent_metrics[-7:]]
        weights = np.array([0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30])[-len(scores):]
        weights = weights / weights.sum()
        weighted_avg = float(np.dot(scores, weights))

        # Trend signal
        if len(scores) >= 3:
            trend = np.polyfit(range(len(scores)), scores, 1)[0]
        else:
            trend = 0

        # Fatigue signal from last day
        last = recent_metrics[-1]
        fatigue = last.get("fatigue_index", 0)
        fatigue_penalty = min(8, fatigue * 0.5)

        predicted = weighted_avg + (trend * 0.5) - fatigue_penalty
        predicted = float(np.clip(predicted + np.random.normal(0, 2), 20, 100))

        risk_level = "low" if predicted >= 70 else "medium" if predicted >= 50 else "high"
        confidence = min(0.95, 0.5 + len(scores) * 0.05)

        return {
            "predicted_score": round(predicted, 1),
            "risk_level": risk_level,
            "trend": round(float(trend), 3),
            "confidence": round(confidence, 2),
        }


# ─────────────────────────────────────────────
# 5. RECOMMENDATION ENGINE
# ─────────────────────────────────────────────

RECOMMENDATION_RULES = [
    {
        "id": "high_switches",
        "condition": lambda m: m.get("context_switches", 0) > 20,
        "title": "Reduce app switching",
        "body": "You switched apps {context_switches} times today. Try grouping similar tasks together.",
        "type": "behavioral",
        "priority": 1,
    },
    {
        "id": "low_deep_focus",
        "condition": lambda m: m.get("deep_focus_minutes", 0) < 60,
        "title": "Schedule a deep work block",
        "body": "You had only {deep_focus_minutes} min of deep focus. Block 90 min tomorrow morning.",
        "type": "schedule",
        "priority": 1,
    },
    {
        "id": "social_overuse",
        "condition": lambda m: m.get("social_minutes", 0) > 45,
        "title": "Social media is draining focus",
        "body": "You spent {social_minutes} min on social apps. Try checking only at lunch and end of day.",
        "type": "behavioral",
        "priority": 2,
    },
    {
        "id": "notification_overload",
        "condition": lambda m: m.get("notifications_received", 0) > 40,
        "title": "Too many notifications",
        "body": "You received {notifications_received} notifications. Turn on Do Not Disturb during work sessions.",
        "type": "notification",
        "priority": 1,
    },
    {
        "id": "good_focus",
        "condition": lambda m: m.get("focus_score", 0) >= 75,
        "title": "Great focus day!",
        "body": "Your score of {focus_score:.0f} is above your average. Keep this routine tomorrow.",
        "type": "positive",
        "priority": 3,
    },
    {
        "id": "fatigue_risk",
        "condition": lambda m: m.get("fatigue_index", 0) > 5,
        "title": "Focus fatigue detected",
        "body": "High switch frequency + low score signals cognitive fatigue. Take a proper break.",
        "type": "health",
        "priority": 1,
    },
    {
        "id": "low_productive_time",
        "condition": lambda m: m.get("productive_efficiency", 1) < 0.4,
        "title": "Low productive time ratio",
        "body": "Less than 40% of your screen time was productive. Try the Pomodoro technique.",
        "type": "schedule",
        "priority": 2,
    },
]


class RecommendationEngine:
    def generate(self, metrics: dict, prediction: dict) -> list:
        recommendations = []

        for rule in RECOMMENDATION_RULES:
            try:
                if rule["condition"](metrics):
                    body = rule["body"].format(**{k: round(v, 1) if isinstance(v, float) else v
                                                  for k, v in metrics.items()})
                    recommendations.append({
                        "id": rule["id"],
                        "title": rule["title"],
                        "body": body,
                        "type": rule["type"],
                        "priority": rule["priority"],
                    })
            except Exception:
                pass

        # Add prediction-based recommendation
        if prediction.get("risk_level") == "high":
            recommendations.append({
                "id": "degradation_warning",
                "title": "Focus risk tomorrow",
                "body": f"Predicted score: {prediction['predicted_score']:.0f}. Plan lighter tasks and more breaks.",
                "type": "predictive",
                "priority": 1,
            })

        recommendations.sort(key=lambda r: r["priority"])
        return recommendations[:5]


# ─────────────────────────────────────────────
# 6. LIVE FOCUS SIMULATOR (for real-time demo)
# ─────────────────────────────────────────────

class LiveFocusSimulator:
    """
    Simulates a live, updating focus score for the dashboard.
    Called every 30 seconds by the backend.
    """

    def __init__(self):
        self.session_start = datetime.now()
        self.current_score = 70.0
        self.app_history = []

    def tick(self, user_id: int) -> dict:
        """Advance simulation by one tick (30 seconds)"""
        hour = datetime.now().hour
        is_peak = 9 <= hour <= 12 or 14 <= hour <= 16

        drift = np.random.normal(0.5 if is_peak else -0.5, 2.0)
        self.current_score = float(np.clip(self.current_score + drift, 20, 100))

        random_app = random.choice(list(APP_PROFILES.keys()))
        self.app_history.append(random_app)
        if len(self.app_history) > 20:
            self.app_history.pop(0)

        recent_distraction = np.mean([
            APP_PROFILES[a]["distraction"] for a in self.app_history[-5:]
        ]) if self.app_history else 0.3

        switches_last_5min = random.randint(0, 4)
        notifications = random.randint(0, 3)

        return {
            "user_id": user_id,
            "timestamp": datetime.now().isoformat(),
            "live_focus_score": round(self.current_score, 1),
            "current_app": random_app,
            "current_app_category": APP_PROFILES[random_app]["category"],
            "recent_distraction_level": round(float(recent_distraction), 3),
            "switches_last_5min": switches_last_5min,
            "notifications_last_5min": notifications,
            "session_duration_minutes": int(
                (datetime.now() - self.session_start).total_seconds() / 60
            ),
            "status": "focused" if self.current_score >= 70 else
                      "at_risk" if self.current_score >= 50 else "distracted",
        }


# ─────────────────────────────────────────────
# 7. TRAINING PIPELINE
# ─────────────────────────────────────────────

def train_all_models(data_dir: str = "/app/data", model_dir: str = "/app/models"):
    os.makedirs(model_dir, exist_ok=True)
    print("\n=== FocusGuard ML Training Pipeline ===\n")

    # Load data
    with open(f"{data_dir}/daily_metrics.json") as f:
        daily_metrics = json.load(f)

    print(f"Loaded {len(daily_metrics)} daily metric records")

    df = engineer_features(daily_metrics)
    print(f"Feature matrix shape: {df.shape}")

    # Train Focus Score Model
    print("\n[1/2] Training Focus Score Model (XGBoost)...")
    focus_model = FocusScoreModel()
    focus_model.train(df)
    focus_model.save(f"{model_dir}/focus_score_model.pkl")

    # Print top features
    importance = focus_model.get_feature_importance()
    print("  Top features:")
    for feat, imp in list(importance.items())[:5]:
        print(f"    {feat}: {imp:.4f}")

    # Train Distraction Detector
    print("\n[2/2] Training Distraction Detector (Isolation Forest)...")
    detector = DistractionDetector()
    detector.train(df)
    detector.save(f"{model_dir}/distraction_detector.pkl")

    print("\n=== Training Complete ===")
    print(f"Models saved to: {model_dir}")
    return focus_model, detector


if __name__ == "__main__":
    train_all_models(data_dir="./generated_data", model_dir="./trained_models")
