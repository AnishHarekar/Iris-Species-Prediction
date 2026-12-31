"""
Train the Iris SVM models and track everything with MLflow.

Run once from this folder:   python train_mlflow.py
Then look at the results:    mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
import matplotlib

matplotlib.use("Agg")  # no pop-up windows, we only save figures
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_val_score,
                                     train_test_split)
import joblib

from iris_core import FEATURES, MODEL_PATH, RANDOM_STATE, make_pipeline

MODEL_NAME = "iris-svm"          # name in the MLflow Model Registry

# 1) Where MLflow stores things: a local SQLite file + an mlruns/ folder
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("iris-species")

# 2) Data (same steps as your notebook)
df = pd.read_csv("Iris.csv").drop(columns=["Id"])
X, y = df[FEATURES], df["Species"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)


def test_metrics(model):
    pred = model.predict(X_test)
    return {"test_accuracy": accuracy_score(y_test, pred),
            "test_precision_macro": precision_score(y_test, pred, average="macro"),
            "test_recall_macro": recall_score(y_test, pred, average="macro"),
            "test_f1_macro": f1_score(y_test, pred, average="macro")}


def log_run(run_name, model, params, cv_scores):
    """One MLflow run = one experiment you can compare later."""
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)                                   # what we set
        mlflow.log_metric("cv_f1_macro_mean", cv_scores.mean())     # how it did
        mlflow.log_metric("cv_f1_macro_std", cv_scores.std())
        mlflow.log_metrics(test_metrics(model))

        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, ax=ax,
                                              cmap="Blues", colorbar=False)
        ax.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        mlflow.log_figure(fig, "confusion_matrix.png")              # a picture
        plt.close(fig)

        signature = infer_signature(X_train, model.predict(X_train))
        mlflow.sklearn.log_model(model, name="model", signature=signature,
                                 input_example=X_train.head(3))     # the model itself
        return run.info.run_id


cv_fair = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=RANDOM_STATE)

# 3) Run A: default SVM
default_model = make_pipeline().fit(X_train, y_train)
default_cv = cross_val_score(make_pipeline(), X_train, y_train, cv=cv_fair, scoring="f1_macro")
log_run("svm-default", default_model,
        {"model": "SVC", "C": 1.0, "kernel": "rbf", "gamma": "scale"}, default_cv)

# 4) Run B: tuned SVM (same grid as your notebook)
grid = GridSearchCV(
    make_pipeline(),
    {"classifier__C": [0.1, 1, 10],
     "classifier__kernel": ["linear", "rbf"],
     "classifier__gamma": ["scale", 0.1, 1]},
    cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
    scoring="f1_macro", n_jobs=1).fit(X_train, y_train)
tuned_model = grid.best_estimator_
tuned_cv = cross_val_score(make_pipeline(**{k.split("__")[1]: v for k, v in grid.best_params_.items()}),
                           X_train, y_train, cv=cv_fair, scoring="f1_macro")
tuned_run_id = log_run("svm-tuned", tuned_model,
                       {"model": "SVC", **{k.split("__")[1]: v for k, v in grid.best_params_.items()}},
                       tuned_cv)

print(f"default  CV f1_macro: {default_cv.mean():.3f} +/- {default_cv.std():.3f}")
print(f"tuned    CV f1_macro: {tuned_cv.mean():.3f} +/- {tuned_cv.std():.3f}")
print("best params:", grid.best_params_)

# 5) Register the chosen (tuned) model and mark it as the one the app should use
client = MlflowClient()
version = mlflow.register_model(f"runs:/{tuned_run_id}/model", MODEL_NAME)
client.set_registered_model_alias(MODEL_NAME, "champion", version.version)
print(f"Registered {MODEL_NAME} v{version.version} with alias 'champion'")

# 6) Save the same model as a plain file, so the deployed app doesn't need MLflow
MODEL_PATH.parent.mkdir(exist_ok=True)
joblib.dump(tuned_model, MODEL_PATH)
print("Saved", MODEL_PATH)
