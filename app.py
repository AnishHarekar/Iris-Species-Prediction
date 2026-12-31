"""
Simple Iris species predictor.   Run:  python -m streamlit run app.py

Model source, in order:
  1. MLflow registry alias 'champion'   (local dev, if mlflow + mlflow.db exist)
  2. model/iris_svm.joblib              (deployed app)
  3. retrain from Iris.csv              (last resort)
"""
import pandas as pd
import streamlit as st

import iris_core as core

st.set_page_config(page_title="Iris Species Predictor", page_icon="🌸")


@st.cache_resource
def load_model():
    try:
        import mlflow
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        return mlflow.sklearn.load_model("models:/iris-svm@champion"), "MLflow registry (champion)"
    except Exception:
        pass
    try:
        import joblib
        return joblib.load(core.MODEL_PATH), "saved model file"
    except Exception:
        return core.load_or_train(), "retrained at startup"


st.title("🌸 Iris Species Predictor")
st.caption("An SVM tracked with MLflow. Move the sliders to describe a flower.")

model, source = load_model()

col1, col2 = st.columns(2)
with col1:
    sepal_length = st.slider("Sepal length (cm)", 4.0, 8.0, 5.8, 0.1)
    sepal_width = st.slider("Sepal width (cm)", 2.0, 4.5, 3.0, 0.1)
with col2:
    petal_length = st.slider("Petal length (cm)", 1.0, 7.0, 4.3, 0.1)
    petal_width = st.slider("Petal width (cm)", 0.1, 2.6, 1.3, 0.1)

flower = pd.DataFrame([[sepal_length, sepal_width, petal_length, petal_width]], columns=core.FEATURES)

species = model.predict(flower)[0]
proba = pd.Series(model.predict_proba(flower)[0], index=model.classes_)

st.subheader(f"Prediction: {species.replace('Iris-', '').title()}")
st.metric("Confidence", f"{proba.max():.0%}")
st.bar_chart(proba.rename(lambda s: s.replace("Iris-", "")))
st.caption(f"Model loaded from: {source}")

try:  # only available locally, where mlflow.db exists
    import mlflow
    runs = mlflow.search_runs(experiment_names=["iris-species"])
    if len(runs):
        with st.expander("Model runs tracked in MLflow"):
            cols = ["tags.mlflow.runName", "params.kernel", "params.C",
                    "metrics.cv_f1_macro_mean", "metrics.test_f1_macro"]
            st.dataframe(runs[[c for c in cols if c in runs.columns]].round(3), hide_index=True)
except Exception:
    pass
