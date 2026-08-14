"""Pure mapping math for the gimbal scope (no Qt widget instantiation)."""

import pytest

from ember_gs.ui.gimbal_scope import LIMIT_DEG, deg_to_px, px_to_deg


def test_center_maps_to_center():
    assert deg_to_px(0.0, 0.0, 100.0) == (0.0, 0.0)
    assert px_to_deg(0.0, 0.0, 100.0) == (0.0, 0.0)


def test_axes_orientation():
    # +X deg is right (+px), +Y deg is up (-px in screen coords).
    dx, dy = deg_to_px(5.0, 0.0, 100.0)
    assert (dx, dy) == (100.0, 0.0)
    dx, dy = deg_to_px(0.0, 5.0, 100.0)
    assert (dx, dy) == (0.0, -100.0)


def test_roundtrip():
    for x, y in [(1.25, -0.4), (-3.0, 2.0), (0.01, 0.0), (4.9, -4.9 / 7)]:
        dx, dy = deg_to_px(x, y, 87.0)
        rx, ry = px_to_deg(dx, dy, 87.0)
        assert rx == pytest.approx(x)
        assert ry == pytest.approx(y)


def test_clamped_radially_to_limit():
    dx, dy = deg_to_px(10.0, 0.0, 100.0)
    assert dx == pytest.approx(100.0)  # pinned to the outer ring
    x, y = px_to_deg(300.0, -400.0, 100.0)
    assert (x * x + y * y) ** 0.5 == pytest.approx(LIMIT_DEG)
    # Direction is preserved under clamping.
    assert x > 0 and y > 0
    assert y / x == pytest.approx(400.0 / 300.0)


def test_degenerate_radius():
    assert px_to_deg(50.0, 50.0, 0.0) == (0.0, 0.0)
