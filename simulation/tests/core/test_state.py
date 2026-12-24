"""The integrator, the state and the parameters that every model is built on."""

import math

import pytest
import torch

from ember_sim.core.integrate import euler_step, rk4_step
from ember_sim.core.math3d import quat_deriv, quat_exp, quat_mul
from ember_sim.core.params import PARAM_DIM, PARAMS, EpisodeParams
from ember_sim.core.state import S, StateLayout

F64 = torch.float64


@pytest.mark.parametrize("step, order", [(euler_step, 1), (rk4_step, 4)])
def test_halving_the_step_shrinks_the_error_by_the_order(step, order):
    """A rocket on a spring that turns at a constant rate: both motions are known exactly."""
    omega = torch.tensor([[0.8, -0.5, 1.2]], dtype=F64)

    def rate(t, x):
        return torch.cat([x[:, S.VEL], quat_deriv(x[:, S.QUAT], omega), -4.0 * x[:, S.POS], torch.zeros(1, S.BASE - 10, dtype=F64)], dim=-1)

    def error(steps):
        x, h, start = StateLayout().zeros(1, dtype=F64), 1.0 / steps, torch.tensor([1.0, 0.0, 2.0], dtype=F64)
        x[:, S.POS] = start
        for k in range(steps):
            x = step(rate, torch.full((1, 1), k * h, dtype=F64), x, h)
        turn = quat_mul(StateLayout().zeros(1, dtype=F64)[:, S.QUAT], quat_exp(omega))
        return float((x[:, S.POS] - math.cos(2.0) * start).norm()), float((x[:, S.QUAT] - turn).norm())

    position, attitude = (math.log2(coarse / fine) for coarse, fine in zip(error(40), error(80)))
    assert position == pytest.approx(order, abs=0.1)
    assert attitude > order - 0.1       # Euler steps gain an order here, because normalising undoes most of their error


def test_extra_states_get_places_of_their_own():
    layout = StateLayout(fins=3, airbrake=0, flex=4)
    assert layout.dim == S.BASE + 7 and layout["fins"] == slice(17, 20) and layout["flex"] == slice(20, 24)
    assert "airbrake" not in layout
    x = layout.zeros(2, dtype=torch.float32)
    assert x.dtype == torch.float32 and x[0].tolist() == [0.0] * 6 + [1.0] + [0.0] * (layout.dim - 7)


def test_normalising_touches_nothing_but_the_attitude():
    x = torch.randn(5, 20, dtype=F64, generator=torch.Generator().manual_seed(0))
    y = StateLayout.project(x)
    torch.testing.assert_close(y[:, S.QUAT].norm(dim=-1), torch.ones(5, dtype=F64))
    rest = [i for i in range(20) if not 3 <= i < 7]
    assert torch.equal(y[:, rest], x[:, rest])


def test_parameters_are_views_of_one_tensor():
    ep = EpisodeParams.nominal(4, dtype=F64)
    assert ep.data.shape == (4, PARAM_DIM) and ep.batch == 4
    assert ep.to_dict() == {p.name: p.nominal if p.size == 1 else [p.nominal] * p.size for p in PARAMS}
    changed = ep.replace(thrust_scale=1.1, wind_offset=(1.0, 2.0, 3.0), ca_scale=torch.tensor([[1.0], [2.0], [3.0], [4.0]]))
    assert (ep.thrust_scale == 1.0).all() and (changed.thrust_scale == 1.1).all()
    assert changed.wind_offset[3].tolist() == [1.0, 2.0, 3.0] and changed.ca_scale[:, 0].tolist() == [1.0, 2.0, 3.0, 4.0]
    assert changed.index([2]).ca_scale.item() == 3.0 and changed.index(torch.tensor([False, True, False, True])).batch == 2
    mixed = ep.where(torch.tensor([True, False, False, True]), changed)
    assert mixed.ca_scale[:, 0].tolist() == [1.0, 1.0, 1.0, 4.0]
    assert torch.equal(EpisodeParams.from_dict(changed.to_dict(1), 4, dtype=F64).data[1], changed.data[1])
    usual = ep.to_dict()
    assert changed.differing() == [{k: v for k, v in changed.to_dict(row).items() if v != usual[k]} for row in range(changed.batch)]
    with pytest.raises(AttributeError):
        ep.thrust
    with pytest.raises(KeyError, match="unknown episode parameter 'thrust'"):
        ep.replace(thrust=2.0)
    with pytest.raises(ValueError, match="expected"):
        EpisodeParams(torch.zeros(4, 3))


def test_a_view_read_without_gradients_does_not_hide_later_ones():
    ep = EpisodeParams(EpisodeParams.nominal(2, dtype=F64).data.requires_grad_())
    with torch.no_grad():
        ep.thrust_scale
    slope, = torch.autograd.grad(ep.thrust_scale.sum(), ep.data)
    assert float(slope.sum()) == 2.0


def test_every_parameter_says_what_it_is():
    assert len({p.name for p in PARAMS}) == len(PARAMS)
    for p in PARAMS:
        low, high = p.spread
        assert p.doc and p.unit and p.group and low <= p.nominal <= high, p.name
    assert torch.isfinite(EpisodeParams.nominal().data).all()
