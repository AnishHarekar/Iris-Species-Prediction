import sys
from pathlib import Path

import pandas as pd
import pytest
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import iris_core as core  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return core.load_data()


def test_data_schema(data):
    X, y = data
    assert X.shape == (150, 4)
    assert list(X.columns) == core.FEATURES
    assert X.isna().sum().sum() == 0
    assert set(y) == {"Iris-setosa", "Iris-versicolor", "Iris-virginica"}


def test_quality_gate(data):
    """CI fails if the tuned model drops below this score."""
    X, y = data
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=core.RANDOM_STATE)
    scores = cross_val_score(core.make_pipeline(**core.TUNED_PARAMS), X, y, cv=cv, scoring="f1_macro")
    assert scores.mean() >= 0.93, f"f1_macro too low: {scores.mean():.3f}"


@pytest.fixture(scope="module")
def model(data):
    return core.load_or_train()


@pytest.mark.parametrize("flower, expected", [
    ([5.1, 3.5, 1.4, 0.2], "Iris-setosa"),
    ([6.0, 2.8, 4.3, 1.3], "Iris-versicolor"),
    ([6.7, 3.0, 5.6, 2.3], "Iris-virginica"),
])
def test_known_flowers(model, flower, expected):
    row = pd.DataFrame([flower], columns=core.FEATURES)
    assert model.predict(row)[0] == expected


def test_probabilities_sum_to_one(model):
    row = pd.DataFrame([[5.8, 3.0, 4.3, 1.3]], columns=core.FEATURES)
    assert model.predict_proba(row).sum() == pytest.approx(1.0)
