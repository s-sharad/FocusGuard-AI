# FocusGuard AI — Prototype

AI-powered human attention preservation platform. Full prototype with synthetic data + trained ML models.

## Quick Start (One Command)

```bash
docker compose up --build
```

That's it. Docker will:
1. Generate synthetic behavioral data (10 users × 30 days)
2. Train XGBoost focus scorer + Isolation Forest distraction detector
3. Start FastAPI backend on port 8000
4. Serve React dashboard on port 3000

## Access

| Service | URL |
|---|---|
| Web Dashboard | http://localhost:3000 |
| API (FastAPI) | http://localhost:8000 |
| API Docs (Swagger) | http://localhost:8000/docs |
| Health Check | http://localhost:8000/health |

## Features

- **Live Focus Score** — updates every 5 seconds via simulation engine
- **Weekly Analytics** — focus trends, peak hours, app usage breakdown
- **Distraction Detection** — Isolation Forest anomaly detection
- **Predictive Score** — tomorrow's focus prediction with risk level
- **Focus Sessions** — start/stop timer with completion tracking
- **Smart Recommendations** — rule-based + ML-driven suggestions
- **Goal Tracking** — progress bars with daily metric comparison
- **Admin Portal** — platform-wide stats and model status

## API Endpoints

```
GET  /health                          Health check
GET  /users                           List all users
GET  /dashboard/{user_id}             Full dashboard data
GET  /analytics/{user_id}/weekly      Weekly focus analytics
GET  /analytics/{user_id}/distraction-patterns  Distraction breakdown
GET  /live/{user_id}                  Live focus score (call every 5s)
POST /sessions/start                  Start a focus session
POST /sessions/end/{user_id}          End active session
GET  /sessions/active/{user_id}       Check active session
GET  /goals/{user_id}                 Goal progress
GET  /recommendations/{user_id}       AI recommendations
GET  /admin/stats                     Platform statistics
```

## Project Structure

```
focusguard/
├── data_generator/
│   └── generator.py        # Synthetic behavioral data engine
├── ml_engine/
│   └── engine.py           # XGBoost + Isolation Forest + recommender
├── backend/
│   ├── app/main.py         # FastAPI application
│   ├── entrypoint.sh       # Data gen → train → serve pipeline
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   └── index.html          # React dashboard (single file)
├── docker/
│   └── nginx.conf
└── docker-compose.yml
```

## ML Models

| Model | Algorithm | Purpose |
|---|---|---|
| Focus Scorer | XGBoost Regressor | Predict daily focus score (0–100) |
| Distraction Detector | Isolation Forest | Flag anomalous distraction days |
| Degradation Predictor | Weighted time-series | Predict tomorrow's focus risk |
| Recommendation Engine | Rule-based + context | Generate personalized tips |

## Stopping

```bash
docker compose down          # Stop containers
docker compose down -v       # Stop + delete all data/models
```
