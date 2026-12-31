# Iris Species Predictor

Linear SVM (tuned) tracked with MLflow, served with Streamlit.

## Run locally
    pip install -r requirements-dev.txt
    python train_mlflow.py                                        # trains, logs to MLflow, saves model/
    python -m streamlit run app.py                                # app at localhost:8501
    python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --workers 1   # dashboard at localhost:5000
    python -m pytest                                              # tests + quality gate

## CI/CD
- CI (`.github/workflows/ci.yml`): on every push and pull request it runs the tests (including an F1 quality gate) and retrains the model.
- CD: Streamlit Community Cloud redeploys the app every time `main` changes.
