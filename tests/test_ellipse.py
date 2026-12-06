import math

import numpy as np
import pytest

from fetalseg.ellipse import (
    Ellipse,
    draw_filled,
    ellipse_from_annotation,
    field_of_view,
    fit_ellipse_to_mask,
    ramanujan_perimeter,
)


def test_circle_perimeter_is_exact():
    assert ramanujan_perimeter(10, 10) == pytest.approx(2 * math.pi * 10, rel=1e-12)


def test_ramanujan_matches_numeric_integration():
    a, b = 120.0, 85.0
    t = np.linspace(0, 2 * np.pi, 200_001)
    x, y = a * np.cos(t), b * np.sin(t)
    numeric = np.sum(np.hypot(np.diff(x), np.diff(y)))
    assert ramanujan_perimeter(a, b) == pytest.approx(numeric, rel=1e-7)


@pytest.mark.parametrize("angle", [0.0, 0.4, -1.2, 1.5])
def test_fit_recovers_drawn_ellipse(angle):
    e = Ellipse(400, 270, 180, 130, angle)
    fit = fit_ellipse_to_mask(draw_filled(e, (540, 800)))
    assert fit.a == pytest.approx(e.a, abs=1.5)
    assert fit.b == pytest.approx(e.b, abs=1.5)
    assert fit.perimeter_px() == pytest.approx(e.perimeter_px(), rel=0.01)
    # l'angle n'est défini qu'à pi près
    d = (fit.angle - e.angle + math.pi / 2) % math.pi - math.pi / 2
    assert abs(d) < 0.03


def test_axes_are_ordered_and_mm_conversion():
    fit = fit_ellipse_to_mask(draw_filled(Ellipse(400, 270, 100, 160, 0.0), (540, 800)))
    assert fit.a >= fit.b
    assert fit.perimeter_mm(0.2) == pytest.approx(fit.perimeter_px() * 0.2)


def test_empty_or_tiny_mask_gives_no_measure():
    assert fit_ellipse_to_mask(np.zeros((540, 800), np.uint8)) is None
    tiny = np.zeros((540, 800), np.uint8)
    tiny[10:13, 10:13] = 1
    assert fit_ellipse_to_mask(tiny) is None


def test_small_false_positive_is_ignored():
    e = Ellipse(400, 270, 150, 110, 0.3)
    m = draw_filled(e, (540, 800))
    m[5:25, 5:25] = 1  # tache isolée
    assert fit_ellipse_to_mask(m).perimeter_px() == pytest.approx(e.perimeter_px(), rel=0.01)


def test_annotation_outline_even_when_cut_by_image_border():
    import cv2

    e = Ellipse(700, 270, 200, 150, 0.0)  # dépasse à droite : tracé ouvert
    outline = np.zeros((540, 800), np.uint8)
    cv2.ellipse(outline, (700, 270), (200, 150), 0, 0, 360, 255, 1)
    fit = ellipse_from_annotation(outline)
    assert fit.perimeter_px() == pytest.approx(e.perimeter_px(), rel=0.01)


def test_fov_aware_fit_extrapolates_truncated_head():
    e = Ellipse(560, 270, 230, 170, 0.0)
    gray = np.zeros((540, 800), np.uint8)
    gray[:, :650] = 120  # la sonde ne voit que la partie gauche
    mask = draw_filled(e, (540, 800))
    mask[:, 650:] = 0  # le modèle ne peut segmenter que ce qui est visible
    naive = fit_ellipse_to_mask(mask)
    aware = fit_ellipse_to_mask(mask, fov=field_of_view(gray))
    err_naive = abs(naive.perimeter_px() - e.perimeter_px())
    err_aware = abs(aware.perimeter_px() - e.perimeter_px())
    assert err_aware < 0.25 * err_naive
    assert err_aware / e.perimeter_px() < 0.02
