"""Recalibration (D21): temperature scaling, isotonic regression, cross-fitting."""

import numpy as np
import pytest

from vericite.eval.calibration import (
    IsotonicCalibrator,
    apply_temperature,
    cross_fit,
    ece,
    fit_temperature,
    isotonic_fitter,
    temperature_fitter,
    temperature_nll,
)


def _sample_with_temperature(t_true: float, n: int = 6000, seed: int = 0):
    rng = np.random.default_rng(seed)
    logits = rng.normal(0, 2.5, size=(n, 3))
    probs = apply_temperature(logits, t_true)
    labels = np.array([rng.choice(3, p=p) for p in probs])
    return logits, labels


def test_temperature_recovers_a_known_t():
    logits, labels = _sample_with_temperature(2.0)
    t = fit_temperature(logits, labels)
    assert t == pytest.approx(2.0, rel=0.1)
    assert temperature_nll(logits, labels, t) <= temperature_nll(logits, labels, 1.0)
    logits, labels = _sample_with_temperature(0.5, seed=1)
    assert fit_temperature(logits, labels) == pytest.approx(0.5, rel=0.1)


def test_apply_temperature_rows_sum_to_one():
    p = apply_temperature([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], 2.0)
    assert np.allclose(p.sum(axis=1), 1.0) and np.allclose(p[1], 1 / 3)


def test_isotonic_lowers_ece_and_clips():
    rng = np.random.default_rng(0)
    p_true = rng.uniform(0.3, 1.0, 4000)
    correct = (rng.uniform(size=p_true.size) < p_true).astype(float)
    overconfident = np.sqrt(p_true)  # systematically too high
    cal = IsotonicCalibrator().fit(overconfident, correct)
    fixed = cal.predict(overconfident)
    assert ece(fixed, correct, 10) < ece(overconfident, correct, 10) / 2
    assert fixed.min() >= 0 and fixed.max() <= 1
    assert np.all(np.diff(cal.predict(np.linspace(0, 1, 11))) >= 0)  # monotone
    with pytest.raises(RuntimeError):
        IsotonicCalibrator().predict([0.5])


def test_cross_fit_is_out_of_fold():
    y = np.array([1.0] * 5 + [0.0] * 5)
    x = np.arange(10, dtype=float)
    train_sizes = []

    def memorising_fitter(xt, yt):
        """Returns the training label of an item it has seen, else -1."""
        train_sizes.append(len(xt))
        seen = dict(zip(xt.tolist(), yt.tolist(), strict=True))
        return lambda xs: np.array([seen.get(v, -1.0) for v in xs.tolist()])

    out = cross_fit(memorising_fitter, x, y, folds=5, seed=0)
    assert out.shape == (10,)
    assert np.all(out == -1.0)  # no item is ever predicted by a fit that saw it
    assert train_sizes == [8] * 5
    with pytest.raises(ValueError):
        cross_fit(memorising_fitter, x[:3], y[:3], folds=5)


def test_cross_fit_with_isotonic_and_temperature_fitters():
    rng = np.random.default_rng(1)
    conf = rng.uniform(0.4, 1.0, 200)
    correct = (rng.uniform(size=200) < conf**2).astype(float)
    out = cross_fit(isotonic_fitter, conf, correct, folds=5, seed=0)
    assert out.shape == (200,) and out.min() >= 0 and out.max() <= 1
    logits, labels = _sample_with_temperature(2.0, n=300)
    maxp = cross_fit(temperature_fitter, logits, labels, folds=5, seed=0)
    assert maxp.shape == (300,) and np.all((maxp >= 1 / 3 - 1e-9) & (maxp <= 1))
