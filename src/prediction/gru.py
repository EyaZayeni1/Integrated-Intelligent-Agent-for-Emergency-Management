"""A small GRU sequence classifier written with NumPy only (Member 3).

Why NumPy instead of PyTorch/TensorFlow: the project must install on every
team member's machine with a light dependency list, and writing the forward
and backward passes by hand shows exactly what the recurrent network does.
The gradients are verified against finite differences in the tests.

Model (one layer, hidden size H, C classes), for each time step t:

    z_t = sigmoid(x_t Wz + h_{t-1} Uz + bz)            update gate
    r_t = sigmoid(x_t Wr + h_{t-1} Ur + br)            reset gate
    c_t = tanh(x_t Wh + (r_t * h_{t-1}) Uh + bh)       candidate state
    n_t = (1 - z_t) * h_{t-1} + z_t * c_t              new state
    h_t = m_t * n_t + (1 - m_t) * h_{t-1}              mask: padding keeps h

    p = softmax(h_T Wo + bo)                           class probabilities

Training: weighted cross-entropy (class imbalance), L2 penalty, Adam,
global gradient-norm clipping, early stopping on a validation split.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

_WEIGHT_NAMES = ("Wz", "Wr", "Wh", "Uz", "Ur", "Uh", "Wo")
_PARAM_NAMES = ("Wz", "Wr", "Wh", "Uz", "Ur", "Uh", "bz", "br", "bh", "Wo", "bo")


def _sigmoid(a: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * a))  # numerically stable sigmoid


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=1, keepdims=True)


class GRUClassifier:
    def __init__(
        self, input_size: int, hidden_size: int = 16, n_classes: int = 4, seed: int = 0
    ) -> None:
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.n_classes = n_classes
        rng = np.random.default_rng(seed)
        D, H, C = input_size, hidden_size, n_classes

        def xavier(rows: int, cols: int) -> np.ndarray:
            limit = np.sqrt(6.0 / (rows + cols))
            return rng.uniform(-limit, limit, (rows, cols))

        def orthogonal(size: int) -> np.ndarray:
            q, _ = np.linalg.qr(rng.normal(size=(size, size)))
            return q

        self.params: dict[str, np.ndarray] = {
            "Wz": xavier(D, H), "Wr": xavier(D, H), "Wh": xavier(D, H),
            "Uz": orthogonal(H), "Ur": orthogonal(H), "Uh": orthogonal(H),
            "bz": np.zeros(H), "br": np.zeros(H), "bh": np.zeros(H),
            "Wo": xavier(H, C), "bo": np.zeros(C),
        }

    # ------------------------------------------------------------ forward
    def _forward(self, X: np.ndarray, M: np.ndarray):
        p = self.params
        B, T, _ = X.shape
        h = np.zeros((B, self.hidden_size))
        cache = []
        for t in range(T):
            x = X[:, t, :]
            m = M[:, t : t + 1]
            z = _sigmoid(x @ p["Wz"] + h @ p["Uz"] + p["bz"])
            r = _sigmoid(x @ p["Wr"] + h @ p["Ur"] + p["br"])
            rh = r * h
            c = np.tanh(x @ p["Wh"] + rh @ p["Uh"] + p["bh"])
            n = (1.0 - z) * h + z * c
            h_next = m * n + (1.0 - m) * h
            cache.append((x, m, h, z, r, rh, c))
            h = h_next
        logits = h @ p["Wo"] + p["bo"]
        return _softmax(logits), h, cache

    def predict_proba(self, X: np.ndarray, M: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        M = np.asarray(M, dtype=np.float64)
        if X.ndim == 2:  # a single sequence
            X, M = X[None], M[None]
        probs, _, _ = self._forward(X, M)
        return probs

    def predict(self, X: np.ndarray, M: np.ndarray) -> np.ndarray:
        return self.predict_proba(X, M).argmax(axis=1)

    # ------------------------------------------------------------ backward
    def loss_and_grads(
        self,
        X: np.ndarray,
        M: np.ndarray,
        y: np.ndarray,
        class_weights: np.ndarray | None = None,
        l2: float = 0.0,
    ) -> tuple[float, dict[str, np.ndarray]]:
        p = self.params
        probs, h_last, cache = self._forward(X, M)
        B = len(y)
        w = np.ones(B) if class_weights is None else class_weights[y]
        w_sum = w.sum()

        nll = -np.log(probs[np.arange(B), y] + 1e-12)
        loss = float((w * nll).sum() / w_sum)
        loss += 0.5 * l2 * sum(float((p[k] ** 2).sum()) for k in _WEIGHT_NAMES)

        g = {k: np.zeros_like(v) for k, v in p.items()}
        dlogits = probs.copy()
        dlogits[np.arange(B), y] -= 1.0
        dlogits *= (w / w_sum)[:, None]
        g["Wo"] += h_last.T @ dlogits
        g["bo"] += dlogits.sum(axis=0)
        dh = dlogits @ p["Wo"].T

        for x, m, h_prev, z, r, rh, c in reversed(cache):
            dn = m * dh                      # gradient reaching the new state
            dh_prev = (1.0 - m) * dh         # padding step: h passed through unchanged
            dz = dn * (c - h_prev)
            dc = dn * z
            dh_prev += dn * (1.0 - z)

            da_h = dc * (1.0 - c * c)        # tanh'
            g["Wh"] += x.T @ da_h
            g["Uh"] += rh.T @ da_h
            g["bh"] += da_h.sum(axis=0)
            drh = da_h @ p["Uh"].T
            dr = drh * h_prev
            dh_prev += drh * r

            da_r = dr * r * (1.0 - r)        # sigmoid'
            g["Wr"] += x.T @ da_r
            g["Ur"] += h_prev.T @ da_r
            g["br"] += da_r.sum(axis=0)
            dh_prev += da_r @ p["Ur"].T

            da_z = dz * z * (1.0 - z)
            g["Wz"] += x.T @ da_z
            g["Uz"] += h_prev.T @ da_z
            g["bz"] += da_z.sum(axis=0)
            dh_prev += da_z @ p["Uz"].T

            dh = dh_prev

        for k in _WEIGHT_NAMES:
            g[k] += l2 * p[k]
        return loss, g

    # ------------------------------------------------------------ training
    def fit(
        self,
        X: np.ndarray,
        M: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray,
        M_val: np.ndarray,
        y_val: np.ndarray,
        *,
        epochs: int = 60,
        batch_size: int = 64,
        learning_rate: float = 0.01,
        l2: float = 1e-4,
        clip_norm: float = 5.0,
        patience: int = 10,
        class_weights: np.ndarray | None = None,
        seed: int = 0,
    ) -> list[dict[str, float]]:
        rng = np.random.default_rng(seed)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        m_t = {k: np.zeros_like(v) for k, v in self.params.items()}
        v_t = {k: np.zeros_like(v) for k, v in self.params.items()}
        step = 0
        best_loss, best_params, waited = np.inf, None, 0
        history: list[dict[str, float]] = []

        for epoch in range(1, epochs + 1):
            order = rng.permutation(len(y))
            train_losses = []
            for start in range(0, len(y), batch_size):
                idx = order[start : start + batch_size]
                loss, grads = self.loss_and_grads(
                    X[idx], M[idx], y[idx], class_weights, l2
                )
                train_losses.append(loss)

                norm = np.sqrt(sum(float((gk ** 2).sum()) for gk in grads.values()))
                scale = min(1.0, clip_norm / (norm + 1e-12))

                step += 1
                for k in self.params:
                    gk = grads[k] * scale
                    m_t[k] = beta1 * m_t[k] + (1 - beta1) * gk
                    v_t[k] = beta2 * v_t[k] + (1 - beta2) * gk * gk
                    m_hat = m_t[k] / (1 - beta1 ** step)
                    v_hat = v_t[k] / (1 - beta2 ** step)
                    self.params[k] -= learning_rate * m_hat / (np.sqrt(v_hat) + eps)

            val_loss, _ = self.loss_and_grads(X_val, M_val, y_val, class_weights, 0.0)
            val_acc = float((self.predict(X_val, M_val) == y_val).mean())
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": float(np.mean(train_losses)),
                    "val_loss": float(val_loss),
                    "val_accuracy": val_acc,
                }
            )
            if val_loss < best_loss - 1e-4:
                best_loss, waited = val_loss, 0
                best_params = {k: v.copy() for k, v in self.params.items()}
            else:
                waited += 1
                if waited >= patience:
                    break

        if best_params is not None:
            self.params = best_params  # early stopping: keep the best epoch
        return history

    # ------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        np.savez(
            path,
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            n_classes=self.n_classes,
            **self.params,
        )

    @classmethod
    def load(cls, path: str | Path) -> "GRUClassifier":
        with np.load(path, allow_pickle=False) as data:
            model = cls(
                int(data["input_size"]), int(data["hidden_size"]), int(data["n_classes"])
            )
            model.params = {k: data[k].astype(np.float64) for k in _PARAM_NAMES}
        return model
