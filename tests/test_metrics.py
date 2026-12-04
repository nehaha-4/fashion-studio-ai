import numpy as np

from fashion_studio.forecasting.metrics import bias, interval_coverage, total_wape, wape


def test_wape_perfect_and_known_value():
    y = np.array([[10, 0], [5, 5]], dtype=float)
    assert wape(y, y) == 0
    assert np.isclose(wape(y, y * 1.5), 50.0)


def test_total_wape_ignores_timing_errors():
    y = np.array([[10, 0]], dtype=float)
    shifted = np.array([[0, 10]], dtype=float)
    assert wape(y, shifted) == 200.0
    assert total_wape(y, shifted) == 0.0


def test_bias_sign():
    y = np.ones((3, 4))
    assert bias(y, y * 1.2) > 0
    assert bias(y, y * 0.8) < 0


def test_interval_coverage():
    y = np.array([1, 5, 10])
    assert np.isclose(interval_coverage(y, np.array([0, 0, 0]), np.array([2, 6, 9])), 200 / 3)
