from common.registry import METRIC


def close_enough(model_name, a, b, n_test):
    """Tolerance used everywhere implementations are compared."""
    metric = METRIC[model_name]
    if metric == "accuracy":
        # 1%, but never less than 2 test samples (114 samples -> 1 sample = 0.9%)
        return abs(a - b) <= max(0.01, 2.0 / n_test) + 1e-12
    return abs(a - b) <= 0.01 * abs(b)  # RMSE / inertia within 1%


def evaluate(model, name, X_tr, y_tr, X_te, y_te):
    return model.score(X_tr, y_tr) if name == "kmeans" else model.score(X_te, y_te)
