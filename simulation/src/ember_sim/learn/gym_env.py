"""The training environment through Gymnasium, for use with other people's algorithms.

::

    import gymnasium, ember_sim.learn.gym_env
    env = gymnasium.make("Ember/Ascent-v0", vehicle="configs/vehicles/atlas.yaml")
    envs = gymnasium.make_vec("Ember/Landing-v0", num_envs=256, vehicle="configs/vehicles/atlas.yaml")

Importing this module registers both environments. One rocket alone costs nearly as much to
simulate as a hundred together, so use the vector environment whenever the algorithm allows.

Actions are in [-1, 1]; what they mean, and what is observed, comes from ``TrainingSpec.policy``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import Tensor

from ..core.math3d import tilt_angle
from ..core.state import S
from ..spec.base import Spec
from ..spec.training import TrainingSpec
from .env import RocketVecEnv, StepResult

try:
    import gymnasium
    from gymnasium.vector import AutoresetMode, VectorEnv
except ModuleNotFoundError as e:
    raise ModuleNotFoundError("the Gymnasium environments need the package 'gymnasium': pip install 'ember-sim[gym]'", name=e.name) from None

_SHOWN = 4      # rockets of a vector environment that are drawn


def training_spec(config: TrainingSpec | Mapping[str, Any] | str | Path | None, kind: str, num_envs: int, **changes: Any) -> tuple[TrainingSpec, Path | None]:
    """The specification to fly and the folder its file names start from.

    Args:
        config: a training configuration, as an object, a mapping or a YAML file, or None for the defaults.
        kind: "ascent" or "landing"; must agree with the task that ``config`` or ``changes`` give.
        changes: fields of :class:`TrainingSpec` that replace those of ``config``, such as ``vehicle``,
            ``policy`` or ``task``. The type of the task can be left out.
    """
    folder = None
    if isinstance(config, (str, Path)):
        folder, config = Path(config).resolve().parent, TrainingSpec.from_yaml(config)
    fields = {**_plain(config or {}), **{name: _plain(value) for name, value in changes.items()}, "num_envs": num_envs}
    if "vehicle" not in fields:
        raise ValueError("say which rocket to fly: vehicle='path/to/vehicle.yaml'")
    fields["task"] = {"type": kind, **fields.get("task", {})}
    spec = TrainingSpec.model_validate(fields)
    if spec.task.type != kind:
        raise ValueError(f"the configuration is for the task {spec.task.type!r}, but this environment is for {kind!r}")
    return spec, folder


def _plain(value: Any) -> Any:
    return value.model_dump(by_alias=True) if isinstance(value, Spec) else value


class _Frontend:
    """What the single and the vector environment have in common: spaces, conversions and pictures."""

    def __init__(self, spec: TrainingSpec, folder: Path | None, render_mode: str | None, **options: Any):
        if render_mode not in (None, "rgb_array", "human"):
            raise ValueError(f"unknown render_mode {render_mode!r}; use 'rgb_array' or 'human'")
        self.env = RocketVecEnv(spec, base_dir=folder, **options)
        self.render_mode = render_mode
        self.observation_space = gymnasium.spaces.Box(-np.inf, np.inf, (self.env.obs_dim,), np.float32)
        self.action_space = gymnasium.spaces.Box(-1.0, 1.0, (self.env.act_dim,), np.float32)
        self._renderer = self._window = None
        self._trails: list[list[np.ndarray]] = [[] for _ in range(min(_SHOWN, spec.num_envs))]

    def reset(self, random: np.random.Generator) -> np.ndarray:
        generator = torch.Generator(self.env.device).manual_seed(int(random.integers(2**63 - 1)))
        self._trails = [[] for _ in self._trails]
        obs = self.env.reset(generator)
        self._follow()
        return array(obs)

    def step(self, actions: np.ndarray) -> StepResult:
        with torch.no_grad():
            result = self.env.step(torch.as_tensor(np.asarray(actions, np.float32), device=self.env.device).to(self.env.dtype))
        if self.env.autoreset:
            over = (result.terminated | result.truncated)[: len(self._trails)].tolist()
            self._trails = [[] if new else trail for new, trail in zip(over, self._trails)]
        self._follow()
        return result

    def frames(self) -> list[np.ndarray]:
        from .render import Renderer

        env, state = self.env, self.env.state
        if self._renderer is None:
            geometry = env.vehicle.configurations[0].built.geometry
            motors = env.plant.propulsion.motors
            self._renderer = Renderer(geometry.length, geometry.ref_diameter, sum(float(m.thrust.max()) for m in motors))
        rows = state.rows(slice(len(self._trails)))
        thrust, tilt = array(env.thrust(rows)), np.degrees(array(tilt_angle(rows.x[:, S.QUAT])))
        x, cg, t = array(rows.x).astype(float), array(rows.cg), array(rows.t)
        gimbal = array(env.plant.servo.deflection(rows.x[:, S.GIMBAL]))
        return [
            self._renderer.frame(x[k, S.POS], x[k, S.QUAT], gimbal[k], float(thrust[k]), float(cg[k, 2]), trail=self._trails[k], telemetry={
                "time": f"{t[k, 0]:.2f} s", "altitude": f"{max(x[k, 2] - cg[k, 2], 0.0):.1f} m", "climb": f"{x[k, 9]:.1f} m/s", "tilt": f"{tilt[k, 0]:.1f} deg",
                "gimbal": f"{np.degrees(np.hypot(*gimbal[k])):.1f} deg", "thrust": f"{thrust[k]:.1f} N",
            })
            for k in range(len(self._trails))
        ]

    def show(self) -> None:
        from .render import Window

        if self._window is None:
            self._window = Window(self.env.vehicle.spec.name)
        self._window.show(self.frames()[0])

    def close(self) -> None:
        if self._window is not None:
            self._window.close()
            self._window = None

    def _follow(self) -> None:
        if self.render_mode is not None:
            for trail, position in zip(self._trails, array(self.env.state.x[: len(self._trails), S.POS])):
                trail.append(position)
        if self.render_mode == "human":
            self.show()


def array(v: Tensor) -> np.ndarray:
    """A numpy copy, so that later steps cannot change what was handed out."""
    return v.detach().cpu().numpy().copy()


def _metadata(dt: float | None = None, **more: Any) -> dict[str, Any]:
    return {"render_modes": ["human", "rgb_array"], "render_fps": 100 if dt is None else round(1.0 / dt), **more}


class RocketEnv(gymnasium.Env):
    """One rocket.

    Args:
        config, kind, changes: see :func:`training_spec`.
        render_mode: "rgb_array" for pictures as arrays, "human" for a window.
        compile, device: see :class:`RocketVecEnv`.
    """

    metadata = _metadata()

    def __init__(self, config=None, *, kind: str = "ascent", render_mode: str | None = None, compile: bool | str = "auto", device: str | None = None,
                 **changes: Any):
        spec, folder = training_spec(config, kind, 1, **changes)
        self._frontend = _Frontend(spec, folder, render_mode, compile=compile, device=device, autoreset=False)
        self.render_mode = render_mode
        self.rockets = self._frontend.env
        self.metadata = _metadata(self.rockets.dt)
        self.observation_space, self.action_space = self._frontend.observation_space, self._frontend.action_space

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        return self._frontend.reset(self.np_random)[0], {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        r = self._frontend.step(np.asarray(action)[None])
        info = {"success": bool(r.success[0]), "cost": float(r.cost[0]), **{f"cost/{name}": float(v[0]) for name, v in r.terms.items()}}
        return array(r.final_obs[0]), float(r.reward[0]), bool(r.terminated[0]), bool(r.truncated[0]), info

    def render(self) -> np.ndarray | None:
        return self._frontend.frames()[0] if self.render_mode == "rgb_array" else None

    def close(self) -> None:
        self._frontend.close()


class RocketVectorEnv(VectorEnv):
    """Many rockets in one batch, each starting a new episode in the step that ends the old one.

    The last observation of an ended episode is in ``infos["final_obs"]``, as Gymnasium has it for
    ``AutoresetMode.SAME_STEP``. Pictures show the first few rockets.
    """

    metadata = _metadata(autoreset_mode=AutoresetMode.SAME_STEP)

    def __init__(self, num_envs: int = 64, config=None, *, kind: str = "ascent", render_mode: str | None = None, compile: bool | str = "auto",
                 device: str | None = None, **changes: Any):
        spec, folder = training_spec(config, kind, num_envs, **changes)
        self._frontend = _Frontend(spec, folder, render_mode, compile=compile, device=device)
        self.num_envs, self.render_mode = num_envs, render_mode
        self.rockets = self._frontend.env
        self.metadata = _metadata(self.rockets.dt, autoreset_mode=AutoresetMode.SAME_STEP)
        self.single_observation_space, self.single_action_space = self._frontend.observation_space, self._frontend.action_space
        self.observation_space = gymnasium.vector.utils.batch_space(self.single_observation_space, num_envs)
        self.action_space = gymnasium.vector.utils.batch_space(self.single_action_space, num_envs)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        return self._frontend.reset(self.np_random), {}

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        r = self._frontend.step(actions)
        terminated, truncated = array(r.terminated), array(r.truncated)
        infos: dict[str, Any] = {"success": array(r.success), "cost": array(r.cost)}
        if (over := terminated | truncated).any():
            last = np.full(self.num_envs, None, dtype=object)
            for k, obs in zip(np.flatnonzero(over), array(r.final_obs)[over]):
                last[k] = obs
            infos |= {"final_obs": last, "_final_obs": over}
        return array(r.obs), array(r.reward), terminated, truncated, infos

    def render(self) -> tuple[np.ndarray, ...] | None:
        return tuple(self._frontend.frames()) if self.render_mode == "rgb_array" else None

    def close_extras(self, **kwargs: Any) -> None:
        self._frontend.close()


for _name, _kind in (("Ember/Ascent-v0", "ascent"), ("Ember/Landing-v0", "landing")):
    if _name not in gymnasium.registry:
        gymnasium.register(_name, entry_point=f"{__name__}:RocketEnv", vector_entry_point=f"{__name__}:RocketVectorEnv", kwargs={"kind": _kind})
