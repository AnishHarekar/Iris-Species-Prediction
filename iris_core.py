"""Shared code used by the training script, the app and the tests."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RANDOM_STATE = 42
FEATURES = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
HERE = Path(__file__).parent
DATA_PATH = HERE / "Iris.csv"
MODEL_PATH = HERE / "model" / "iris_svm.joblib"
# Result of the grid search in train_mlflow.py (linear kernel, small C)
TUNED_PARAMS = {"C": 0.1, "kernel": "linear", "gamma": "scale"}


def load_data():
    df = pd.read_csv(DATA_PATH).drop(columns=["Id"])
    return df[FEATURES], df["Species"]


def make_pipeline(**svc_params):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(probability=True, random_state=RANDOM_STATE, **svc_params)),
    ])


def load_or_train():
    """Use the saved model if it loads; otherwise retrain (takes about a second)."""
    try:
        return joblib.load(MODEL_PATH)
    except Exception:
        X, y = load_data()
        return make_pipeline(**TUNED_PARAMS).fit(X, y)
