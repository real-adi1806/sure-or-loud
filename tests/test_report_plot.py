import numpy as np

from sure_or_loud.metrics import reliability_bins, summary
from sure_or_loud.plot import reliability_figure, token_figure
from sure_or_loud.report import _spearman


def _block(seed):
    rng = np.random.default_rng(seed)
    conf = rng.uniform(0, 1, 120)
    correct = (rng.uniform(size=120) < conf).astype(int)
    return {"summary": summary(conf, correct), "bins_equal_width": reliability_bins(conf, correct)}


def test_figures_are_written(tmp_path):
    results = {"models": {"m1": {"triviaqa": {"stated": _block(1)}, "medqa": {"stated": _block(2)}},
                          "m2": {"triviaqa": {"stated": _block(3), "token_probability": _block(4)}}}}
    reliability_figure(results, ["m1", "m2"], {"m1": "Model one"}, tmp_path / "r.png")
    token_figure(results, "m2", tmp_path / "t.png", "words vs tokens")
    assert (tmp_path / "r.png").stat().st_size > 10_000
    assert (tmp_path / "t.png").stat().st_size > 10_000


def test_spearman_handles_ties():
    assert _spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert _spearman([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    assert np.isnan(_spearman([1, 1, 1], [1, 2, 3]))
    assert abs(_spearman([1, 2, 2, 3], [1, 2, 3, 4]) - 0.9486832980505138) < 1e-9
