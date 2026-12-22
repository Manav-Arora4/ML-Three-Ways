"""Linear regression trained with full-batch gradient descent on mean squared error."""
import numpy as np


class LinearRegression:
    def __init__(self, learning_rate=0.1, epochs=1000, track_loss=True):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.track_loss = track_loss  # record the loss each epoch (only loss curves need it)

    def loss_and_grad(self, X, y, w, b):
        err = X @ w + b - y
        n = len(y)
        loss = np.mean(err**2)
        return loss, (2.0 / n) * (X.T @ err), 2.0 * err.mean()

    def fit(self, X, y):
        self.weights = np.zeros(X.shape[1])
        self.bias = 0.0
        self.loss_curve_ = []
        for _ in range(self.epochs):
            loss, gw, gb = self.loss_and_grad(X, y, self.weights, self.bias)
            if self.track_loss:
                self.loss_curve_.append(loss)
            self.weights -= self.learning_rate * gw
            self.bias -= self.learning_rate * gb
        return self

    def predict(self, X):
        return X @ self.weights + self.bias
