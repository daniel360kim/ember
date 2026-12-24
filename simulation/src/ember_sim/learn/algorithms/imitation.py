"""Imitation of a model-based controller by dataset aggregation (DAgger).

The network flies. At every step an expert says what it would have done in the same situation, and the
network learns that from all situations met so far. Watching the expert fly would not be enough: a
network makes small mistakes, they lead to states in which the expert never gets, and there it has learned
nothing (Ross, Gordon and Bagnell, "A Reduction of Imitation Learning and Structured Prediction to
No-Regret Online Learning", AISTATS 2011).

The expert sees the true state, the network only what it will see in flight. So it learns to do without
what the flight computer cannot measure, and not to copy the reaction of the expert to noise. Any controller of
``control.factory`` can be the expert, also a trained policy that is too large for the flight computer.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from ...control.base import NavState, Reference
from ...control.factory import build_controller
from ...core.state import S
from ...spec.training import ImitationSpec
from .base import OnPolicy, faded

_STEPS = 64             # control steps of every rocket in an iteration
_HANDOVER = 0.5         # share of the run after which the expert no longer flies


class Lessons:
    """The last situations met and what the expert would have done, as strands of ``length`` consecutive steps.

    A strand is what is learned from in one piece. A feed-forward network takes single steps, a recurrent
    one needs a stretch of a flight and the memory it had when that began. That memory was made by an older
    network, which the length of the strand soon makes up for.
    """

    def __init__(self, strands: int, length: int, memory: int, obs_dim: int, act_dim: int, *, device=None, dtype=None):
        blank = lambda *shape, **kind: torch.zeros(*shape, device=device, **{"dtype": dtype, **kind})  # noqa: E731
        self.strands, self.length = strands, length
        self.obs, self.wanted = blank(length, strands, obs_dim), blank(length, strands, act_dim)
        self.over, self.start = blank(length, strands, dtype=torch.bool), blank(strands, memory)
        self.written = 0        # strands, ever

    def __len__(self) -> int:
        return min(self.written, self.strands)

    def add(self, obs: Tensor, wanted: Tensor, over: Tensor, start: Tensor) -> None:
        """A stretch of flight of all rockets, (steps, rockets, ...), and their memories (rockets, m) at its beginning."""
        if self.length == 1:
            obs, wanted, over = (v.flatten(0, 1).unsqueeze(0) for v in (obs, wanted, over))
            start = start.new_zeros(obs.shape[1], 0)
        rows = torch.arange(self.written, self.written + obs.shape[1], device=obs.device) % self.strands
        self.obs[:, rows], self.wanted[:, rows], self.over[:, rows], self.start[rows] = obs, wanted, over, start
        self.written += obs.shape[1]


class Imitation(OnPolicy):
    """In the first part of a run the expert flies some of the rockets, because a network that knows nothing
    loses all of them within a second. Its share falls from ``expert_fraction`` to zero."""

    spec: ImitationSpec

    def __init__(self, spec, env, actor, *, iterations, generator):
        super().__init__(spec, env, actor, iterations=iterations, generator=generator)
        like = dict(device=env.device, dtype=env.dtype)
        self.expert = build_controller(spec.expert, env.vehicle, dt=env.dt).to(**like).requires_grad_(False)
        length = _STEPS if actor.memory_size else 1
        self.lessons = Lessons(max(spec.buffer // length, env.num_envs * _STEPS // length), length, actor.memory_size, env.obs_dim, env.act_dim, **like)
        self.optimizer = torch.optim.Adam(actor.parameters(), lr=spec.learning_rate)

    def iterate(self, i: int) -> dict[str, float]:
        share = self.spec.expert_fraction * max(0.0, 1.0 - i / (_HANDOVER * self.iterations))
        self._gather(share)
        rate = faded(self.spec.learning_rate, i, self.iterations)
        self.optimizer.param_groups[0]["lr"] = rate
        return {**self.episodes.metrics(), "loss": self._study(), "expert_fraction": share, "learning_rate": rate}

    @torch.no_grad()
    def _gather(self, share: float) -> None:
        """Fly on, with the expert at the controls of a ``share`` of the rockets, and ask it for its opinion on all of them."""
        env, count, like = self.env, self.env.num_envs, dict(device=self.env.device, dtype=self.env.dtype)
        fresh = self.expert.initial_memory(count, **like)
        if self.obs is None:
            self.launch()
            self._expert_memory = fresh
        by_expert = torch.rand(count, 1, generator=self.generator, **like) < share
        seen, wanted, ends, start = [], [], [], self.memory
        for _ in range(_STEPS):
            command, self._expert_memory = self.expert(*self._truth(), self._expert_memory)
            seen.append(self.obs)
            wanted.append(env.label(command))
            action, memory = self.actor(self.obs, self.memory)
            step = self.fly(torch.where(by_expert, wanted[-1], action), memory)
            ends.append(step.terminated | step.truncated)
            self._expert_memory = torch.where(ends[-1][:, None], fresh, self._expert_memory)
        self.lessons.add(torch.stack(seen), torch.stack(wanted), torch.stack(ends), start)

    def _truth(self) -> tuple[NavState, Reference]:
        """What a perfect navigation would tell the expert. Only the accelerometer reading is the real one."""
        s = self.env.state
        nav = s.nav.replace(quat=s.x[:, S.QUAT], omega=s.x[:, S.OMEGA], altitude=s.x[:, 2:3], velocity=s.x[:, S.VEL], position=s.x[:, S.POS])
        return nav, self.env.loop.guidance(nav, s.loop.launch_quat)

    def _study(self) -> float:
        """Go over all lessons ``epochs`` times. Returns the mean squared difference between network and expert."""
        lessons, losses = self.lessons, []
        for _ in range(self.spec.epochs):
            order = torch.randperm(len(lessons), generator=self.generator, device=self.env.device)
            for strands in order.split(max(1, self.spec.batch // lessons.length)):
                memory, off = lessons.start[strands], []
                for k in range(lessons.length):
                    action, memory = self.actor(lessons.obs[k, strands], memory)
                    memory = memory * ~lessons.over[k, strands, None]
                    off.append(action - lessons.wanted[k, strands])
                loss = torch.stack(off).square().mean()
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                self.optimizer.step()
                losses.append(loss.detach())
        return torch.stack(losses).mean().item()

    def state_dict(self) -> dict[str, Any]:
        """Without the lessons, which can be large. A resumed run gathers new ones."""
        return {"optimizer": self.optimizer.state_dict()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.optimizer.load_state_dict(state["optimizer"])
