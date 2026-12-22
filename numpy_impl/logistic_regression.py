"""Binary logistic regression: sigmoid + log loss, full-batch gradient descent."""
import numpy as np

EPS = 1e-15


def sigmoid(z):
    # Split by sign so exp never overflows.
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


class LogisticRegression:
    def __init__(self, learning_rate=0.1, epochs=1000, track_loss=True):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.track_loss = track_loss  # the loss is a second full pass; only loss curves need it

    @staticmethod
    def loss(X, y, w, b):
        p = np.clip(sigmoid(X @ w + b), EPS, 1 - EPS)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    @staticmethod
    def gradient(X, y, w, b):
        err = sigmoid(X @ w + b) - y
        return X.T @ err / len(y), err.mean()

    def fit(self, X, y):
        self.weights = np.zeros(X.shape[1])
        self.bias = 0.0
        self.loss_curve_ = []
        for _ in range(self.epochs):
            gw, gb = self.gradient(X, y, self.weights, self.bias)
            if self.track_loss:
                self.loss_curve_.append(self.loss(X, y, self.weights, self.bias))
            self.weights -= self.learning_rate * gw
            self.bias -= self.learning_rate * gb
        return self

    def predict_proba(self, X):
        return sigmoid(X @ self.weights + self.bias)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(np.float64)
