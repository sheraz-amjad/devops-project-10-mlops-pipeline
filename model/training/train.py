"""Model training pipeline with MLflow tracking."""
import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, f1_score, classification_report
import json
import os

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT_NAME = os.getenv("EXPERIMENT_NAME", "iris-classifier")
MODEL_NAME = os.getenv("MODEL_NAME", "iris-rf")


def load_data():
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42, stratify=iris.target
    )
    return X_train, X_test, y_train, y_test, iris.target_names


def train_model(X_train, y_train, n_estimators=100, max_depth=None):
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test, target_names):
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, average="weighted")
    report = classification_report(y_test, predictions, target_names=target_names, output_dict=True)
    return accuracy, f1, report


def main():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    X_train, X_test, y_train, y_test, target_names = load_data()

    hyperparams = [
        {"n_estimators": 50, "max_depth": 5},
        {"n_estimators": 100, "max_depth": 10},
        {"n_estimators": 200, "max_depth": None},
    ]

    best_accuracy = 0
    best_run_id = None

    for params in hyperparams:
        with mlflow.start_run(run_name=f"rf-n{params['n_estimators']}-d{params['max_depth']}"):
            mlflow.log_params(params)
            mlflow.log_param("dataset", "iris")
            mlflow.log_param("model_type", "RandomForestClassifier")

            model = train_model(X_train, y_train, **params)

            cv_scores = cross_val_score(model, X_train, y_train, cv=5)
            mlflow.log_metric("cv_mean_accuracy", cv_scores.mean())
            mlflow.log_metric("cv_std_accuracy", cv_scores.std())

            accuracy, f1, report = evaluate_model(model, X_test, y_test, target_names)
            mlflow.log_metric("test_accuracy", accuracy)
            mlflow.log_metric("test_f1_weighted", f1)

            mlflow.log_dict(report, "classification_report.json")

            mlflow.sklearn.log_model(
                model,
                artifact_path="model",
                registered_model_name=MODEL_NAME,
            )

            print(f"  Params: {params} → Accuracy: {accuracy:.4f}, F1: {f1:.4f}")

            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_run_id = mlflow.active_run().info.run_id

    print(f"\nBest run: {best_run_id} with accuracy {best_accuracy:.4f}")

    client = mlflow.MlflowClient()
    latest_versions = client.get_latest_versions(MODEL_NAME)
    if latest_versions:
        best_version = max(latest_versions, key=lambda v: float(
            client.get_run(v.run_id).data.metrics.get("test_accuracy", 0)
        ))
        client.set_registered_model_alias(MODEL_NAME, "champion", best_version.version)
        print(f"Promoted version {best_version.version} to 'champion'")


if __name__ == "__main__":
    main()
