"""Multi-layer perceptron: ReLU hidden layers, softmax output, cross-entropy loss,
mini-batch SGD with backprop. Batches are taken in order (no shuffling) so the
NumPy, sklearn and Rust versions see exactly the same updates."""
import numpy as np

EPS = np.finfo(np.float64).eps


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


class NeuralNetwork:
    def __init__(self, hidden_layers=(64,), learning_rate=0.1, epochs=30, batch_size=32, seed=42):
        self.hidden_layers = list(hidden_layers)
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed

    def init_params(self, layer_sizes):
        rng = np.random.default_rng(self.seed)
        Ws, bs = [], []
        for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            bound = np.sqrt(6.0 / (fan_in + fan_out))
            Ws.append(rng.uniform(-bound, bound, (fan_in, fan_out)))
            bs.append(rng.uniform(-bound, bound, fan_out))
        return Ws, bs

    @staticmethod
    def forward(X, Ws, bs):
        acts = [X]
        for i, (W, b) in enumerate(zip(Ws, bs)):
            z = acts[-1] @ W + b
            acts.append(softmax(z) if i == len(Ws) - 1 else np.maximum(z, 0.0))
        return acts

    @staticmethod
    def loss(probs, Y):
        return -np.sum(Y * np.log(np.clip(probs, EPS, 1 - EPS))) / len(Y)

    @classmethod
    def backward(cls, X, Y, Ws, bs):
        """Return (loss, dWs, dbs) for one batch. Y is one-hot."""
        acts = cls.forward(X, Ws, bs)
        loss = cls.loss(acts[-1], Y)
        delta = (acts[-1] - Y) / len(X)
        dWs, dbs = [None] * len(Ws), [None] * len(Ws)
        for i in range(len(Ws) - 1, -1, -1):
            dWs[i] = acts[i].T @ delta
            dbs[i] = delta.sum(0)
            if i > 0:
                delta = (delta @ Ws[i].T) * (acts[i] > 0)
        return loss, dWs, dbs

    def fit(self, X, y, init=None):
        y = y.astype(np.int64)
        self.n_classes_ = int(y.max()) + 1
        sizes = [X.shape[1], *self.hidden_layers, self.n_classes_]
        Ws, bs = init if init is not None else self.init_params(sizes)
        self.coefs_ = [W.copy() for W in Ws]
        self.intercepts_ = [b.copy() for b in bs]
        Y = np.eye(self.n_classes_)[y]
        n = len(X)
        self.loss_curve_ = []
        for _ in range(self.epochs):
            total = 0.0
            for start in range(0, n, self.batch_size):
                xb, yb = X[start:start + self.batch_size], Y[start:start + self.batch_size]
                loss, dWs, dbs = self.backward(xb, yb, self.coefs_, self.intercepts_)
                total += loss * len(xb)
                for W, b, dW, db in zip(self.coefs_, self.intercepts_, dWs, dbs):
                    W -= self.learning_rate * dW
                    b -= self.learning_rate * db
            self.loss_curve_.append(total / n)
        return self

    def predict_proba(self, X):
        return self.forward(X, self.coefs_, self.intercepts_)[-1]

    def predict(self, X):
        return self.predict_proba(X).argmax(1).astype(np.float64)
