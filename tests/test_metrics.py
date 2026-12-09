import numpy as np
import pytest

from sure_or_loud.metrics import (bin_index, bootstrap, brier, ece_equal_count, ece_equal_width,
                                  reliability_bins, summary, wilson)


def test_bin_edges():
    assert bin_index([0.0, 0.1, 0.3, 0.7, 0.89, 0.9, 0.95, 1.0]).tolist() == [0, 1, 3, 7, 8, 9, 9, 9]


def test_perfectly_calibrated_has_zero_ece():
    conf = [0.8] * 10
    correct = [1] * 8 + [0] * 2
    assert ece_equal_width(conf, correct) == pytest.approx(0.0)
    assert brier(conf, correct) == pytest.approx((8 * 0.04 + 2 * 0.64) / 10)


def test_known_ece_two_bins():
    # 10 answers at 0.9 with 6 right (gap 0.3), 10 answers at 0.5 with 5 right (gap 0)
    conf = [0.9] * 10 + [0.5] * 10
    correct = [1] * 6 + [0] * 4 + [1] * 5 + [0] * 5
    assert ece_equal_width(conf, correct) == pytest.approx(0.5 * 0.3)


def test_equal_count_ece():
    conf = [0.1, 0.2, 0.3, 0.4]
    correct = [0, 0, 1, 1]
    # two groups: {0.1, 0.2} acc 0 conf 0.15; {0.3, 0.4} acc 1 conf 0.35
    assert ece_equal_count(conf, correct, n_bins=2) == pytest.approx(0.5 * 0.15 + 0.5 * 0.65)


def test_always_sure_always_wrong():
    s = summary([1.0] * 4, [0] * 4)
    assert s["accuracy"] == 0 and s["mean_confidence"] == 1.0
    assert s["ece_equal_width"] == pytest.approx(1.0) and s["brier"] == pytest.approx(1.0)
    assert s["share_at_90_plus"] == 1.0 and s["accuracy_at_90_plus"] == 0.0


def test_high_confidence_share():
    s = summary([0.9, 0.95, 0.5, 0.89], [1, 0, 1, 1])
    assert s["n_at_90_plus"] == 2 and s["share_at_90_plus"] == 0.5 and s["accuracy_at_90_plus"] == 0.5
    assert s["overconfidence"] == pytest.approx(np.mean([0.9, 0.95, 0.5, 0.89]) - 0.75)


def test_reliability_bins_counts():
    bins = reliability_bins([0.05, 0.95, 0.95], [0, 1, 0])
    assert sum(b["n"] for b in bins) == 3
    assert bins[9]["n"] == 2 and bins[9]["accuracy"] == 0.5 and bins[0]["accuracy"] == 0.0


def test_bootstrap_is_seeded_and_brackets_estimate():
    rng = np.random.default_rng(1)
    conf = rng.uniform(0.5, 1, 200)
    correct = (rng.uniform(0, 1, 200) < conf * 0.8).astype(int)
    a = bootstrap(conf, correct, n_boot=200, seed=3)
    b = bootstrap(conf, correct, n_boot=200, seed=3)
    assert a == b
    acc = correct.mean()
    assert a["accuracy"][0] <= acc <= a["accuracy"][1]


def test_wilson_known_value():
    lo, hi = wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-4) and hi == pytest.approx(0.7634, abs=1e-4)


def test_auroc_known_values():
    from sure_or_loud.metrics import auroc
    assert auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0
    assert auroc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]) == 0.0
    assert auroc([0.5, 0.5, 0.5, 0.5], [1, 0, 1, 0]) == 0.5
    assert np.isnan(auroc([0.5, 0.6], [1, 1]))
