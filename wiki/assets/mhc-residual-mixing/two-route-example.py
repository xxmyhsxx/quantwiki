"""CPU float64 teaching example; not a DeepInfer/kernel reproduction.

Coefficient formulas follow the pinned DeepGEMM mhc_reference described in
mhc-residual-mixing.md. Two routes and zero epsilons simplify the arithmetic;
the production Mega mHC path has different shape/dtype requirements.
"""

import numpy as np


def pre(residual, fn, scales, bases, post_scale=2.0, eps=0.0):
    routes, hidden = residual.shape
    rms = np.sqrt(np.mean(residual**2) + eps)
    projected = fn @ residual.reshape(-1) / rms
    scaled = projected * np.repeat(scales, [routes, routes, routes**2]) + bases
    a = 1 / (1 + np.exp(-scaled[:routes])) + eps
    b = post_scale / (1 + np.exp(-scaled[routes : 2 * routes]))
    logits = scaled[2 * routes :].reshape(routes, routes)
    c = np.exp(logits - logits.max(axis=1, keepdims=True))
    c = c / c.sum(axis=1, keepdims=True) + eps
    c /= c.sum(axis=0, keepdims=True) + eps
    for _ in range(9):
        c /= c.sum(axis=1, keepdims=True) + eps
        c /= c.sum(axis=0, keepdims=True) + eps
    z = a @ residual
    normalized = z / np.sqrt(np.mean(z**2) + eps)
    return a, b, c, z, normalized


def post(residual, sublayer_output, b, c):
    # c[input_route, output_route]: transpose is essential.
    return c.T @ residual + b[:, None] * sublayer_output


def consume_lazy(sublayer_output, lazy, next_parameters):
    residual, b, c = lazy
    updated = post(residual, sublayer_output, b, c)
    return updated, pre(updated, *next_parameters)


if __name__ == "__main__":
    residual = np.eye(2, dtype=np.float64)  # one middle-layer token, two routes
    rms = np.sqrt(np.mean(residual**2))
    target_logits = np.array(
        [-np.log(3), np.log(3), np.log(2 / 3), -np.log(9), np.log(4), 0, 0, np.log(4)]
    )
    fn = np.outer(target_logits, [rms, 0, 0, 0])  # shape [8, 4]
    scales, bases = np.ones(3), np.zeros(8)
    a, b, c, z, normalized = pre(residual, fn, scales, bases)
    sublayer_output = np.array([2.0, -1.0])  # stipulated; not attention simulation
    immediate = post(residual, sublayer_output, b, c)

    # Adjacent sublayers have distinct coefficients, even in this toy setup.
    next_parameters = (fn * 0.7, np.array([0.8, 0.5, 1.1]), np.arange(8) * 0.02)
    eager_next = pre(immediate, *next_parameters)
    lazy = (residual.copy(), b.copy(), c.copy())
    deferred, lazy_next = consume_lazy(sublayer_output, lazy, next_parameters)
    np.testing.assert_allclose(a, [0.25, 0.75], atol=1e-14)
    np.testing.assert_allclose(b, [0.8, 0.2], atol=1e-14)
    np.testing.assert_allclose(c, [[0.8, 0.2], [0.2, 0.8]], atol=1e-14)
    np.testing.assert_allclose(normalized, np.array([1, 3]) / np.sqrt(5), atol=1e-14)
    np.testing.assert_allclose(immediate, [[2.4, -0.6], [0.6, 0.6]], atol=1e-14)
    np.testing.assert_allclose(deferred, immediate, atol=1e-14)
    for eager_value, lazy_value in zip(eager_next, lazy_next, strict=True):
        np.testing.assert_allclose(eager_value, lazy_value, atol=1e-14)

    # A two-by-two doubly stochastic matrix is symmetric. Use three routes
    # solely to check that the example's input/output-axis convention is sound.
    rotation = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=np.float64)
    three_routes = np.array([[1, 0], [0, 1], [2, 3]], dtype=np.float64)
    np.testing.assert_array_equal(
        post(three_routes, np.zeros(2), np.zeros(3), rotation), [[2, 3], [1, 0], [0, 1]]
    )
    np.set_printoptions(precision=6, suppress=True)
    for name, value in [
        ("R", residual), ("fn", fn), ("pre a", a), ("post b", b),
        ("C", c), ("pre sum z", z), ("normalized input", normalized),
        ("stipulated sublayer output", sublayer_output), ("updated R", immediate),
    ]:
        print(f"{name}:\n{value}")
    print("Immediate and delayed schedules agree; route-axis check passed.")
