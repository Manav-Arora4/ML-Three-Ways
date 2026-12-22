"""Phase 1: analytic gradients must match numerical ones."""
import numpy as np

from numpy_impl import LinearRegression, LogisticRegression, NeuralNetwork
from numpy_impl.gradient_check import numerical_grad, relative_error


def test_logistic_regression_gradient():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 4))
    y = (rng.random(20) > 0.5).astype(float)
    w, b = rng.normal(size=4), np.array(0.3)
    gw, gb = LogisticRegression.gradient(X, y, w, float(b))
    num = numerical_grad(lambda: LogisticRegression.loss(X, y, w, float(b)), [w, b])
    assert relative_error([gw, np.array(gb)], num) < 1e-7


def test_linear_regression_gradient():
    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(15, 3)), rng.normal(size=15)
    w, b = rng.normal(size=3), np.array(-0.2)
    m = LinearRegression()
    _, gw, gb = m.loss_and_grad(X, y, w, float(b))
    num = numerical_grad(lambda: m.loss_and_grad(X, y, w, float(b))[0], [w, b])
    assert relative_error([gw, np.array(gb)], num) < 1e-7


def test_neural_network_gradient_tiny():
    """2 inputs -> 3 hidden -> 2 hidden -> 3 classes, as the plan suggests."""
    rng = np.random.default_rng(2)
    X = rng.normal(size=(6, 2))
    Y = np.eye(3)[rng.integers(0, 3, 6)]
    net = NeuralNetwork(hidden_layers=[3, 2])
    Ws, bs = net.init_params([2, 3, 2, 3])
    _, dWs, dbs = NeuralNetwork.backward(X, Y, Ws, bs)
    loss = lambda: NeuralNetwork.loss(NeuralNetwork.forward(X, Ws, bs)[-1], Y)
    num = numerical_grad(loss, [*Ws, *bs])
    assert relative_error([*dWs, *dbs], num) < 1e-6
