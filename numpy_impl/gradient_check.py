"""Numerical gradient checking (central differences)."""
import numpy as np


def numerical_grad(f, params, h=1e-6):
    """Gradient of scalar f() w.r.t. each array in `params` (arrays are perturbed in place)."""
    grads = []
    for p in params:
        g = np.zeros_like(p)
        it = np.nditer(p, flags=["multi_index"])
        for _ in it:
            i = it.multi_index
            old = p[i]
            p[i] = old + h
            plus = f()
            p[i] = old - h
            minus = f()
            p[i] = old
            g[i] = (plus - minus) / (2 * h)
        grads.append(g)
    return grads


def relative_error(a, b):
    a, b = np.concatenate([x.ravel() for x in a]), np.concatenate([x.ravel() for x in b])
    return np.linalg.norm(a - b) / max(np.linalg.norm(a) + np.linalg.norm(b), 1e-12)
