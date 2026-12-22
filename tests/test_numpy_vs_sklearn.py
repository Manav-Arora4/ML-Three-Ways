"""Phase 2: from-scratch NumPy results within a small tolerance of scikit-learn."""
import numpy as np
import pytest

from common.data import load_dataset
from common.registry import TASKS, build
from tests.helpers import close_enough, evaluate

# Plain unpenalised LogisticRegression (lbfgs, run to convergence) overfits this nearly
# separable data, so the fair reference for gradient descent is SGDClassifier.
REFERENCE = {"logistic_regression": "sklearn_sgd"}


@pytest.mark.parametrize("name,dataset", TASKS)
def test_numpy_matches_sklearn(name, dataset):
    X_tr, y_tr, X_te, y_te = load_dataset(dataset)
    ref = REFERENCE.get(name, "sklearn")
    a = evaluate(build(name, "numpy", dataset).fit(X_tr, y_tr), name, X_tr, y_tr, X_te, y_te)
    b = evaluate(build(name, ref, dataset).fit(X_tr, y_tr), name, X_tr, y_tr, X_te, y_te)
    assert close_enough(name, a, b, len(y_te)), f"numpy={a} {ref}={b}"


def test_sgd_regressor_close_to_closed_form():
    X_tr, y_tr, X_te, y_te = load_dataset("housing")
    a = build("linear_regression", "sklearn_sgd").fit(X_tr, y_tr).score(X_te, y_te)
    b = build("linear_regression", "sklearn").fit(X_tr, y_tr).score(X_te, y_te)
    assert abs(a - b) <= 0.01 * b


def test_neural_network_loss_curve_matches_sklearn():
    """Same start weights, same batches, same updates -> nearly identical loss curves."""
    X_tr, y_tr, _, _ = load_dataset("digits")
    a = build("neural_network", "numpy", "digits").fit(X_tr, y_tr).loss_curve
    b = build("neural_network", "sklearn", "digits").fit(X_tr, y_tr).loss_curve
    np.testing.assert_allclose(a, b, rtol=1e-6)


def test_kmeans_centres_match_sklearn():
    X_tr, y_tr, _, _ = load_dataset("blobs")
    a = build("kmeans", "numpy", "blobs").fit(X_tr, y_tr).impl.cluster_centers_
    b = build("kmeans", "sklearn", "blobs").fit(X_tr, y_tr).impl.model.cluster_centers_
    np.testing.assert_allclose(a, b, rtol=1e-6)
