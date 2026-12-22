"""Phase 3/4: Rust (via PyO3) matches NumPy. Skipped until `maturin develop` has run."""
import numpy as np
import pytest

from common.data import load_dataset
from common.registry import TASKS, build, rust_available
from tests.helpers import close_enough, evaluate

pytestmark = pytest.mark.skipif(not rust_available(), reason="ml_rust not built (run maturin develop)")


@pytest.mark.parametrize("name,dataset", TASKS)
@pytest.mark.parametrize("threads", [1, 0])
def test_rust_matches_numpy(name, dataset, threads):
    X_tr, y_tr, X_te, y_te = load_dataset(dataset)
    a = evaluate(build(name, "rust", dataset, threads=threads).fit(X_tr, y_tr), name, X_tr, y_tr, X_te, y_te)
    b = evaluate(build(name, "numpy", dataset).fit(X_tr, y_tr), name, X_tr, y_tr, X_te, y_te)
    assert close_enough(name, a, b, len(y_te)), f"rust={a} numpy={b}"


def test_rust_nn_loss_curve_matches_numpy():
    X_tr, y_tr, _, _ = load_dataset("digits")
    a = build("neural_network", "rust", "digits").fit(X_tr, y_tr).loss_curve
    b = build("neural_network", "numpy", "digits").fit(X_tr, y_tr).loss_curve
    np.testing.assert_allclose(a, b, rtol=1e-6)


def test_rust_predictions_identical_across_thread_counts():
    X_tr, y_tr, X_te, _ = load_dataset("digits")
    p1 = build("neural_network", "rust", "digits", threads=1).fit(X_tr, y_tr).predict(X_te)
    pn = build("neural_network", "rust", "digits", threads=0).fit(X_tr, y_tr).predict(X_te)
    np.testing.assert_array_equal(p1, pn)
