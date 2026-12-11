"""Model validation tests — run before promoting to production."""
import os
import sys

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))
from train import evaluate_model, train_model  # noqa: E402


@pytest.fixture
def iris_data():
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42, stratify=iris.target
    )
    return X_train, X_test, y_train, y_test, iris.target_names


def test_model_accuracy_above_threshold(iris_data):
    X_train, X_test, y_train, y_test, target_names = iris_data
    model = train_model(X_train, y_train, n_estimators=100, max_depth=10)
    accuracy, _, _ = evaluate_model(model, X_test, y_test, target_names)
    assert accuracy >= 0.90, f"Accuracy {accuracy:.4f} below threshold 0.90"


def test_model_f1_above_threshold(iris_data):
    X_train, X_test, y_train, y_test, target_names = iris_data
    model = train_model(X_train, y_train, n_estimators=100, max_depth=10)
    _, f1, _ = evaluate_model(model, X_test, y_test, target_names)
    assert f1 >= 0.85, f"F1 {f1:.4f} below threshold 0.85"


def test_model_handles_edge_cases(iris_data):
    X_train, _, y_train, _, _ = iris_data
    model = train_model(X_train, y_train)
    zeros = np.zeros((1, 4))
    prediction = model.predict(zeros)
    assert prediction.shape == (1,)
    assert prediction[0] in [0, 1, 2]


def test_model_prediction_shape(iris_data):
    X_train, X_test, y_train, _, _ = iris_data
    model = train_model(X_train, y_train)
    predictions = model.predict(X_test)
    assert predictions.shape[0] == X_test.shape[0]


def test_all_classes_predicted(iris_data):
    X_train, X_test, y_train, _, _ = iris_data
    model = train_model(X_train, y_train)
    predictions = model.predict(X_test)
    unique_classes = set(predictions)
    assert len(unique_classes) >= 2, "Model should predict at least 2 classes"
