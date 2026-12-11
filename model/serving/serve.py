"""Model serving API with A/B testing support."""
import os
import random
import time

import mlflow
import numpy as np
from flask import Flask, jsonify, request
from prometheus_client import Counter, Gauge, Histogram, make_wsgi_app
from werkzeug.middleware.dispatcher import DispatcherMiddleware

app = Flask(__name__)
app.wsgi_app = DispatcherMiddleware(app.wsgi_app, {"/metrics": make_wsgi_app()})

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "iris-rf")
CANARY_TRAFFIC_PERCENT = int(os.getenv("CANARY_TRAFFIC_PERCENT", "0"))

PREDICTION_COUNT = Counter("model_predictions_total", "Total predictions", ["model_version", "class"])
PREDICTION_LATENCY = Histogram("model_prediction_duration_seconds", "Prediction latency", ["model_version"])
MODEL_VERSION_GAUGE = Gauge("model_active_version", "Currently loaded model version", ["alias"])

champion_model = None
canary_model = None
champion_version = "unknown"
canary_version = "unknown"


def load_models():
    global champion_model, canary_model, champion_version, canary_version
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    try:
        champion_model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@champion")
        champion_version = "champion"
        MODEL_VERSION_GAUGE.labels(alias="champion").set(1)
        print(f"Loaded champion model: {MODEL_NAME}@champion")
    except (mlflow.exceptions.MlflowException, OSError) as e:
        print(f"Failed to load champion model: {e}")

    if CANARY_TRAFFIC_PERCENT > 0:
        try:
            canary_model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@challenger")
            canary_version = "challenger"
            MODEL_VERSION_GAUGE.labels(alias="challenger").set(1)
            print(f"Loaded canary model: {MODEL_NAME}@challenger ({CANARY_TRAFFIC_PERCENT}% traffic)")
        except (mlflow.exceptions.MlflowException, OSError) as e:
            print(f"No canary model available: {e}")


@app.route("/api/health")
def health():
    return jsonify({
        "status": "healthy",
        "champion_loaded": champion_model is not None,
        "canary_loaded": canary_model is not None,
        "canary_traffic_percent": CANARY_TRAFFIC_PERCENT,
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if not data or "features" not in data:
        return jsonify({"error": "Missing 'features' in request body"}), 400

    features = np.array(data["features"]).reshape(1, -1)

    use_canary = (
        canary_model is not None
        and CANARY_TRAFFIC_PERCENT > 0
        and random.randint(1, 100) <= CANARY_TRAFFIC_PERCENT
    )

    model = canary_model if use_canary else champion_model
    version = canary_version if use_canary else champion_version

    if model is None:
        return jsonify({"error": "No model loaded"}), 503

    start = time.time()
    prediction = model.predict(features)
    latency = time.time() - start

    class_names = ["setosa", "versicolor", "virginica"]
    predicted_class = class_names[int(prediction[0])]

    PREDICTION_COUNT.labels(model_version=version, **{"class": predicted_class}).inc()
    PREDICTION_LATENCY.labels(model_version=version).observe(latency)

    return jsonify({
        "prediction": predicted_class,
        "prediction_index": int(prediction[0]),
        "model_version": version,
        "latency_ms": round(latency * 1000, 2),
    })


@app.route("/api/models")
def models_info():
    return jsonify({
        "champion": {"loaded": champion_model is not None, "version": champion_version},
        "canary": {"loaded": canary_model is not None, "version": canary_version},
        "canary_traffic_percent": CANARY_TRAFFIC_PERCENT,
    })


with app.app_context():
    load_models()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
