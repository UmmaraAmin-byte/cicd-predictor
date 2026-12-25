"""Predicts whether CI/CD builds will succeed or fail.

1. Reads /input/data/cicd_build_test_data.csv and writes /output/predictions.csv.
2. Starts a web server, so that new builds can be sent to POST /predict.
Input records and failure alerts are saved in /output/input_log.csv and /output/alerts.csv.
"""
import csv
import fcntl
import hashlib
import os
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from flask import Flask, Response, jsonify, request

INPUT_FILE = Path(os.getenv("INPUT_FILE", "/input/data/cicd_build_test_data.csv"))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "/output"))
MODEL_FILE = Path(__file__).with_name("model.pkl")
POD = os.getenv("HOSTNAME", "local")

with open(MODEL_FILE, "rb") as f:
    saved = pickle.load(f)
MODEL, FEATURES = saved["model"], saved["features"]


def predict(builds):
    """Return the builds with a prediction. Only the five features are used."""
    X = builds[FEATURES]  # build_id and the target build_status are left out
    probability = MODEL.predict_proba(X)[:, list(MODEL.classes_).index(1)]
    result = builds[[c for c in ["build_id", *FEATURES] if c in builds]].copy()
    result["failure_probability"] = probability.round(3)
    result["predicted_status"] = MODEL.predict(X)
    result["prediction"] = result["predicted_status"].map({0: "SUCCESS", 1: "FAILURE"})
    return result


def append(path, rows):
    """Add rows to a CSV file. The lock allows several pods to share the file."""
    if rows.empty:
        return
    with open(path, "a", newline="") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        rows.to_csv(f, index=False, header=f.tell() == 0, quoting=csv.QUOTE_MINIMAL)


def save_logs(result, source):
    """Store the received builds, and an alert for every predicted failure."""
    rows = result.copy()
    if "build_id" not in rows:
        rows.insert(0, "build_id", "")
    rows.insert(0, "source", source)
    rows.insert(0, "time", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"))
    append(OUTPUT_DIR / "input_log.csv", rows[["time", "source", "build_id", *FEATURES]])
    alerts = rows[rows["predicted_status"] == 1]
    append(OUTPUT_DIR / "alerts.csv", alerts[["time", "source", "build_id", "failure_probability", "prediction"]])


def run_batch():
    """Predict the test file. The file is logged once, even when pods restart."""
    builds = pd.read_csv(INPUT_FILE)
    result = predict(builds)
    checksum = hashlib.sha256(INPUT_FILE.read_bytes()).hexdigest()
    with open(OUTPUT_DIR / ".batch", "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        temporary = OUTPUT_DIR / ".predictions.tmp"
        result.to_csv(temporary, index=False)
        temporary.replace(OUTPUT_DIR / "predictions.csv")
        lock.seek(0)
        if checksum not in lock.read():
            save_logs(result, "batch")
            lock.write(checksum + "\n")
    failures = int(result["predicted_status"].sum())
    print(f"Builds analysed    : {len(result)}")
    print(f"Predicted success  : {len(result) - failures}")
    print(f"Predicted failure  : {failures}")
    if "build_status" in builds:  # only used to check the result
        print(f"Accuracy           : {(builds['build_status'] == result['predicted_status']).mean():.2f}")
    print(f"Results saved in   : {OUTPUT_DIR / 'predictions.csv'}", flush=True)


app = Flask(__name__)


@app.get("/health")
def health():
    return jsonify(status="ok", pod=POD)


@app.get("/")
def home():
    return jsonify(
        service="CI/CD build failure prediction",
        pod=POD,
        use={"GET /predictions": "results of the test data", "GET /alerts": "predicted failures",
             "POST /predict": "predict a new build"},
    )


def send(name):
    path = OUTPUT_DIR / name
    if not path.exists():
        return jsonify(error=f"{name} does not exist yet"), 404
    return Response(path.read_text(), mimetype="text/plain")


@app.get("/predictions")
def predictions():
    return send("predictions.csv")


@app.get("/alerts")
def alerts():
    return send("alerts.csv")


@app.post("/predict")
def predict_build():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Send one build as JSON"), 400
    missing = [f for f in FEATURES if f not in data]
    if missing:
        return jsonify(error=f"Missing values: {', '.join(missing)}"), 400
    try:
        values = {f: float(data[f]) for f in FEATURES}
    except (TypeError, ValueError):
        return jsonify(error="All values must be numbers"), 400
    if not all(0 <= v < 1e9 for v in values.values()):
        return jsonify(error="All values must be zero or higher"), 400
    build_id = "".join(c for c in str(data.get("build_id", "")) if c.isalnum() or c in "-_")[:40]
    result = predict(pd.DataFrame([{"build_id": build_id, **values}]))
    save_logs(result, "api")
    row = result.iloc[0]
    return jsonify(build_id=build_id, prediction=row["prediction"],
                   failure_probability=float(row["failure_probability"]), pod=POD)


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    run_batch()
    if "--batch-only" in sys.argv:
        sys.exit()
    from waitress import serve

    print("Listening on port 8080", flush=True)
    serve(app, host="0.0.0.0", port=8080)
