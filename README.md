# MP222 — Tiffin Relay Delivery Time (Guwahati)

**Group:** G127  **Problem:** MP222  **Course:** SCSE3040 MLOps  **Faculty:** Ravi Pratap, Batch 13

| Enrolment no. | Member |
|---|---|
| S24CSEU1118 | Naman Gupta |
| S24CSEU1100 | Mahin Sharma |
| S24CSEU1108 | Mohammed Akhtar Aayan |
| S24CSEU1672 | Ayan Goel |

We predict `delivery_min` (minutes from pick-up to the office desk) for each tiffin
batch of the Guwahati Dabba Relay Union. It is a regression problem, scored with MAE.

## Layout

| Path | What it does |
|---|---|
| `params.yaml` | every setting: paths, columns, cleaning factors, model settings, MLflow names, monitoring rules |
| `src/tiffin/config.py` | reads `params.yaml`, hashes `train.csv`, fills `reports/findings.yaml` |
| `src/tiffin/checks.py` | looks for the seven data problems in `train.csv` |
| `src/tiffin/cleaning.py` | undoes them: duplicates, metres→km for Old City, extra-zero targets, transport spellings |
| `src/tiffin/model.py` | builds the scikit-learn pipeline (scaling + one-hot + regressor) |
| `src/tiffin/training.py` | v1: one MLflow run per setting, registers the best, alias `@champion` |
| `src/tiffin/monitoring.py` | PSI per column, v1 MAE per `route_zone`, v2 retrain, 12% promotion rule |
| `src/tiffin/predict.py` | predicts `holdout_features.csv` with `@champion` |
| `app/main.py` | FastAPI: `POST /predict`, `GET /health`, JSON logs to stdout |
| `tests/` | pytest, incl. TestClient tests; build their own small data |
| `k8s/` | Deployment `mp222-api` (3 replicas) and Service `mp222-svc` (80 → 8000) |

## What we found in `train.csv`

| Problem | Present | Details |
|---|---|---|
| leaking column | no | only the target is missing from the holdout file |
| unit mix-up | yes | `distance_km` in **Old City** typed in metres (factor 1000) |
| sentinel value | no | |
| duplicate rows | yes | 38 extra copies |
| stuck sensor | no | longest repeat is 7 rows over 3 days |
| target typos | yes | 15 targets typed 10× too big |
| spelling variants | yes | `transport`: 3 real levels (`bicycle`, `local_train`, `scooter`) |

## Results

- **v1** (trained on cleaned `train.csv`): Ridge had the best 5-fold CV MAE, 2.10 min.
- **Drift:** `tiffins` moved the most (PSI 6.64): July–August batches are bigger than any in training.
- **Worst-served group:** Old City (v1 MAE 26.6 on `later.csv`).
- **v2** (train + first 70% of `later.csv`): two candidates, each its own MLflow run, picked on
  5-fold CV over those rows only: Ridge 4.75, gradient boosting **3.18** → v2 is gradient boosting.
  On the last 30% (never seen while choosing) MAE fell from 13.56 (v1) to 5.69 (−58.1%).
  The rule needs at least 12%, so **v2 was promoted** and is `@champion` (version 2).

## Run it

### Prerequisites

- Python 3.12 (the API Docker image uses this version)
- Git and DVC for retrieving the raw CSV files
- Docker, for the containerized API
- Kubernetes and `kubectl`, for deployment

Create the virtual environment and install the pinned dependencies before running
the pipeline:

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
dvc pull                                               # gets data/raw/train.csv and later.csv

export PYTHONPATH=src                                  # Windows PowerShell: $env:PYTHONPATH="src"
python -m tiffin.checks        # seven data checks -> reports/findings.yaml
python -m tiffin.training      # v1 runs in mlflow.db, @champion = 1
python -m tiffin.monitoring    # PSI, per-group MAE, v2, promotion decision
python -m tiffin.predict       # predictions/holdout_predictions.csv

pytest                                                 # tests
mlflow ui --backend-store-uri sqlite:///mlflow.db      # look at the runs
uvicorn app.main:app --port 8000                       # the API
```

On Windows PowerShell, activate the environment with
`.venv\Scripts\Activate.ps1` and set `PYTHONPATH` with
`$env:PYTHONPATH = "src"`.

## Docker and Kubernetes

```bash
docker build -t mp222-api:1.0 .
docker run -p 8000:8000 mp222-api:1.0
kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml
```

Example request:

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"distance_km": 8.5, "tiffins": 40, "handovers": 3, "wait_at_station_min": 12,
       "rider_age": 35, "temp_c": 30, "transport": "scooter", "route_zone": "Central"}'
```

The response includes the estimated duration and the selected model alias:

```json
{
  "delivery_min": 24.32,
  "model_version": "champion"
}
```

Use `GET /health` to confirm that the service and model file are available.
Requests with missing or extra fields, unsupported transport/route values,
`tiffins` above 150, or `wait_at_station_min` below 0 receive status 422.

## Future Scope

Future improvements include real-time delivery tracking, automated model retraining based on incoming delivery data, and integration with live weather and traffic information to improve prediction accuracy. The system can also be extended with a monitoring dashboard to visualize delivery performance, data drift, and model health over time.
