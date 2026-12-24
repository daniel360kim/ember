"""Tables against scipy's interpolation, at the ends, and as something to differentiate."""

import numpy as np
import pytest
import torch
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator

from ember_sim.core.interp import Table1D, TableND

UNEVEN = np.array([0.0, 0.1, 0.15, 0.6, 1.4, 1.5, 3.0])
EVEN = np.linspace(-1.0, 2.0, 7)


@pytest.fixture
def values():
    return np.random.default_rng(0).normal(size=(7, 3))


@pytest.mark.parametrize("x", [UNEVEN, EVEN], ids=["uneven", "even"])
def test_curves_agree_with_scipy(x, values):
    q = np.concatenate([np.linspace(x[0], x[-1], 301), x])
    linear, smooth = Table1D(x, values)(torch.as_tensor(q)), Table1D(x, values, "pchip")(torch.as_tensor(q)[:, None])
    np.testing.assert_allclose(linear, np.column_stack([np.interp(q, x, c) for c in values.T]), atol=1e-13)
    np.testing.assert_allclose(smooth, PchipInterpolator(x, values)(q), atol=1e-13)


@pytest.mark.parametrize("method", ["linear", "pchip"])
def test_beyond_its_ends_a_curve_keeps_the_last_value_and_is_flat(values, method):
    q = torch.tensor([-5.0, 9.0], dtype=torch.float64, requires_grad=True)
    out = Table1D(UNEVEN, values, method)(q)
    np.testing.assert_allclose(out.detach(), values[[0, -1]], atol=1e-13)
    out.sum().backward()
    assert (q.grad == 0.0).all()


def test_a_monotone_curve_never_overshoots():
    """A thrust curve must not dip below zero after a sudden burnout."""
    thrust = np.array([0.0, 25.0, 25.0, 24.0, 0.0, 0.0, 0.0])
    fine = Table1D(UNEVEN, thrust, "pchip")(torch.linspace(0.0, 3.0, 2000, dtype=torch.float64))
    assert fine.min() >= 0.0 and fine.max() <= 25.0


@pytest.mark.parametrize("shape", [(4, 7), (4, 7, 5)])
def test_tables_of_several_variables_agree_with_scipy(shape):
    rng = np.random.default_rng(1)
    axes = [np.sort(rng.uniform(0, 1, n)) if k else np.linspace(0, 1, n) for k, n in enumerate(shape)]
    data = rng.normal(size=(*shape, 2))
    q = np.stack([rng.uniform(a[0], a[-1], 200) for a in axes], axis=-1)
    ours = TableND(axes, data)(*(torch.as_tensor(c) for c in q.T))
    np.testing.assert_allclose(ours, RegularGridInterpolator(axes, data)(q), atol=1e-13)
    assert TableND(axes, data[..., 0])(*(torch.full((1, 1), 9.0, dtype=torch.float64) for _ in axes)).item() == data[..., 0].reshape(-1)[-1]


def test_slopes_agree_with_differences(values):
    q = torch.tensor([0.05, 0.31, 0.9, 1.45, 2.2], dtype=torch.float64, requires_grad=True)
    for method in ("linear", "pchip"):
        assert torch.autograd.gradcheck(Table1D(UNEVEN, values, method), q)
    table = TableND([UNEVEN, EVEN], np.random.default_rng(2).normal(size=(7, 7, 2)))
    assert torch.autograd.gradcheck(table, (q, q.detach().clone().requires_grad_() - 0.43))


def test_one_lost_rocket_does_not_disturb_the_others(values):
    """A state that has become NaN stays NaN, and the rows beside it get their values."""
    for table in (Table1D(EVEN, values), Table1D(UNEVEN, values)):
        out = table(torch.tensor([0.5, float("nan"), 1.0], dtype=torch.float64))
        assert torch.isfinite(out[[0, 2]]).all() and torch.isnan(out[1]).all()


def test_mistakes_are_named(values):
    for wrong, why in ((lambda: Table1D([0, 0, 1], [1, 2, 3]), "strictly increasing"), (lambda: Table1D([0, 1], [1, 2, 3]), "2 points but table has 3"),
                       (lambda: Table1D([0, 1], [1, 2], "cubic"), "unknown interpolation"), (lambda: TableND([[0, 1], [0, 1]], np.zeros((2, 3))), "does not match"),
                       (lambda: TableND([[0, 1]], np.zeros(2)), "2 or 3 axes")):
        with pytest.raises(ValueError, match=why):
            wrong()
