import numpy as np

from sure_or_loud.metrics import ece_equal_width
from sure_or_loud.recal import crossfit, fit, heldout_report


def test_crossfit_never_sees_its_own_half():
    conf = np.full(20, 0.7)
    correct = np.array([1] * 10 + [0] * 10)
    in_a = np.array([True] * 10 + [False] * 10)
    for method in ("isotonic", "platt"):
        out = crossfit(method, conf, correct, in_a)
        assert np.allclose(out[:10], 0.0)  # half A is predicted by the fit on half B (all wrong)
        assert np.allclose(out[10:], 1.0)


def test_isotonic_fixes_plain_overconfidence_on_heldout():
    rng = np.random.default_rng(0)
    conf = rng.choice([0.9, 0.95, 1.0], size=400)
    correct = (rng.uniform(size=400) < 0.6).astype(int)  # says 90 to 100, right 60%
    in_a = np.arange(400) < 200
    rep = heldout_report(conf, correct, in_a, n_boot=200, seed=0)
    pooled = rep["isotonic"]["pooled_heldout"]
    assert pooled["ece_before"] > 0.25 and pooled["ece_after"] < 0.1
    assert pooled["helped_ece"] and pooled["ece_improvement_ci"][0] > 0


def test_fix_does_not_claim_help_on_calibrated_data():
    rng = np.random.default_rng(2)
    conf = rng.uniform(0.05, 0.95, 300)
    correct = (rng.uniform(size=300) < conf).astype(int)
    rep = heldout_report(conf, correct, np.arange(300) < 150, n_boot=300, seed=0)
    assert not rep["platt"]["pooled_heldout"]["helped_brier"]


def test_one_class_falls_back_to_base_rate():
    f = fit("platt", [0.9, 0.8], [1, 1])
    assert np.allclose(f(np.array([0.1, 0.5])), 1.0)


def test_recalibrated_is_monotone_for_isotonic():
    rng = np.random.default_rng(3)
    conf = rng.uniform(0, 1, 300)
    correct = (rng.uniform(size=300) < conf ** 2).astype(int)
    f = fit("isotonic", conf, correct)
    grid = np.linspace(0, 1, 50)
    assert np.all(np.diff(f(grid)) >= -1e-12)
    assert ece_equal_width(f(conf), correct) <= ece_equal_width(conf, correct)
