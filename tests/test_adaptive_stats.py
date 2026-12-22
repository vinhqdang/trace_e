import numpy as np
from trace_e.adaptive.stats import bh, contrast, holm


def test_adjustments():
    p = [0.01, 0.04, 0.03, 0.005]
    assert np.allclose(holm(p), [0.03, 0.06, 0.06, 0.02])
    assert np.allclose(bh(p), [0.02, 0.04, 0.04, 0.02])


def test_sign_flip_is_calibrated():
    rng = np.random.default_rng(0)
    p = np.array([contrast(*(rng.exponential(1, (2, 40)) + 1), seed=i)["p"] for i in range(200)])
    assert (p < 0.05).mean() < 0.10 and contrast(np.ones(40) + rng.random(40) / 10, np.full(40, 2.0))["p"] < 1e-3
