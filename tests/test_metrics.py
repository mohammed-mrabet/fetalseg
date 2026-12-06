import numpy as np
import pytest

from fetalseg.ellipse import Ellipse
from fetalseg.metrics import bootstrap_ci, dice, hausdorff_mm, image_metrics, summarize


def test_dice_bounds():
    a = np.zeros((10, 10), np.uint8)
    a[2:6, 2:6] = 1
    assert dice(a, a) == 1.0
    assert dice(a, np.zeros_like(a)) == 0.0


def test_perfect_prediction():
    e = Ellipse(400, 270, 150, 110, 0.2)
    m = image_metrics(e, e, 0.1, (540, 800))
    assert m["adf_mm"] == pytest.approx(0, abs=1e-9)
    assert m["dice"] == 1.0
    assert m["hd_mm"] == pytest.approx(0, abs=1e-6)


def test_hausdorff_of_shifted_ellipse():
    e = Ellipse(400, 270, 150, 110, 0.0)
    shifted = Ellipse(410, 270, 150, 110, 0.0)
    assert hausdorff_mm(shifted, e, 0.5) == pytest.approx(5.0, abs=0.3)


def test_failure_is_counted_not_hidden():
    e = Ellipse(400, 270, 150, 110, 0.0)
    m = image_metrics(None, e, 0.1, (540, 800), hc_ref_mm=100.0)
    assert m["failed"] and m["dice"] == 0.0 and np.isnan(m["adf_mm"])
    s = summarize([m, image_metrics(e, e, 0.1, (540, 800))])
    assert s["n_failed"] == 1
    assert s["within_2mm"] == 0.5  # l'échec compte comme hors tolérance


def test_grouped_bootstrap_is_wider_for_correlated_images():
    rng = np.random.default_rng(0)
    exam_effect = rng.normal(0, 3, 40)
    values = np.repeat(exam_effect, 5) + rng.normal(0, 0.3, 200)
    groups = np.repeat(np.arange(40), 5)
    _, lo_i, hi_i = bootstrap_ci(values, None, n_boot=500)
    _, lo_g, hi_g = bootstrap_ci(values, groups, n_boot=500)
    assert (hi_g - lo_g) > 1.5 * (hi_i - lo_i)


def test_best_run_never_picks_a_model_without_measures(tmp_path):
    import json

    from fetalseg.compare import best_run, compare

    for name, adf in (("a", float("nan")), ("b", 3.1), ("c", 2.4)):
        d = tmp_path / name
        d.mkdir()
        m = {"mean": adf, "ci95": [adf, adf]}
        (d / "summary.json").write_text(json.dumps({
            "adf_mm": m, "df_mm": m, "dice": {"mean": 0.9, "ci95": [0.9, 0.9]}, "hd_mm": m,
            "within_2mm": 0.5, "n_failed": 0, "n_images": 10}))
    dirs = [str(tmp_path / n) for n in "abc"]
    assert best_run(dirs).endswith("c")
    table = compare(dirs).splitlines()
    assert "c |" in table[2] and "a |" in table[-1]
