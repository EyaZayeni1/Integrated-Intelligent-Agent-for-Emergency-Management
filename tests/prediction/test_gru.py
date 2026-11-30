import numpy as np

from prediction.gru import GRUClassifier


def test_backpropagation_matches_finite_differences() -> None:
    rng = np.random.default_rng(0)
    model = GRUClassifier(input_size=3, hidden_size=4, n_classes=3, seed=1)
    X = rng.normal(size=(5, 4, 3))
    M = np.ones((5, 4))
    M[0, :2] = 0.0  # padded steps must be handled by the backward pass too
    M[1, :3] = 0.0
    y = np.array([0, 1, 2, 1, 0])
    weights = np.array([1.0, 2.0, 0.5])

    _, grads = model.loss_and_grads(X, M, y, weights, l2=0.01)
    eps, worst = 1e-6, 0.0
    for name, value in model.params.items():
        for idx in np.ndindex(value.shape):
            old = value[idx]
            value[idx] = old + eps
            plus, _ = model.loss_and_grads(X, M, y, weights, l2=0.01)
            value[idx] = old - eps
            minus, _ = model.loss_and_grads(X, M, y, weights, l2=0.01)
            value[idx] = old
            numeric = (plus - minus) / (2 * eps)
            denom = max(1e-8, abs(numeric) + abs(grads[name][idx]))
            worst = max(worst, abs(numeric - grads[name][idx]) / denom)
    assert worst < 1e-5


def test_learns_a_trend_that_the_last_value_cannot_reveal() -> None:
    # Every sequence ends at 0; only the direction of the trend gives the class.
    rng = np.random.default_rng(3)
    n, T = 400, 6
    y = rng.integers(0, 2, n)
    slope = np.where(y == 1, 1.0, -1.0) * rng.uniform(0.2, 0.5, n)
    steps = np.arange(T) - (T - 1)
    X = (slope[:, None] * steps[None, :])[:, :, None] + rng.normal(0, 0.02, (n, T, 1))
    M = np.ones((n, T))
    model = GRUClassifier(input_size=1, hidden_size=8, n_classes=2, seed=0)
    model.fit(X[:300], M[:300], y[:300], X[300:], M[300:], y[300:], epochs=40, learning_rate=0.02)
    assert (model.predict(X[300:], M[300:]) == y[300:]).mean() > 0.9


def test_padding_steps_do_not_change_the_prediction() -> None:
    rng = np.random.default_rng(1)
    model = GRUClassifier(input_size=2, hidden_size=5, n_classes=4, seed=2)
    seq = rng.normal(size=(3, 2))
    short = model.predict_proba(seq, np.ones(3))
    padded_x = np.vstack([rng.normal(size=(4, 2)), seq])  # garbage in padded steps
    padded_m = np.array([0, 0, 0, 0, 1, 1, 1.0])
    assert np.allclose(model.predict_proba(padded_x, padded_m), short)


def test_save_and_load_round_trip(tmp_path) -> None:
    model = GRUClassifier(input_size=2, hidden_size=3, n_classes=4, seed=5)
    path = tmp_path / "gru.npz"
    model.save(path)
    loaded = GRUClassifier.load(path)
    x, m = np.ones((4, 2)), np.ones(4)
    assert np.allclose(model.predict_proba(x, m), loaded.predict_proba(x, m))
