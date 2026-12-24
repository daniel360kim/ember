"""The environment as other people's programs see it."""

import warnings

import numpy as np
import pytest
import torch
from small_runs import CONFIGS

from ember_sim.spec import AscentTask, LandingTask, PolicyNetSpec, TrainingSpec

gymnasium = pytest.importorskip("gymnasium")

import ember_sim.learn.gym_env  # noqa: E402, F401, registers the environments
from gymnasium.utils.env_checker import check_env  # noqa: E402

ATLAS = str(CONFIGS / "vehicles" / "atlas.yaml")


@pytest.mark.parametrize("name", ["Ember/Ascent-v0", "Ember/Landing-v0"])
def test_gymnasium_accepts_the_environment(name):
    env = gymnasium.make(name, vehicle=ATLAS, render_mode="rgb_array", compile=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        check_env(env.unwrapped)
    complaints = [str(w.message) for w in caught if "infinity" not in str(w.message) and "no display" not in str(w.message)]
    assert not complaints, "only the open observation space and the missing display may be remarked on"
    env.close()


def test_single_environment_reports_costs_and_ends():
    env = gymnasium.make("Ember/Ascent-v0", vehicle=ATLAS, compile=False, task={"start": "flight", "max_tilt_deg": 6.0})
    obs, _ = env.reset(seed=5)
    assert obs.shape == env.observation_space.shape == (9,) and obs.dtype == np.float32
    for steps in range(1, 200):
        obs, reward, terminated, truncated, info = env.step(np.array([1.0, 0.0], np.float32))
        assert info["cost"] == pytest.approx(sum(v for k, v in info.items() if k.startswith("cost/")), rel=1e-5)
        if terminated or truncated:
            break
    assert terminated and not info["success"] and reward < -4.0 and steps > 1
    assert np.hypot(obs[0], obs[1]) * 10 > 5.9, "the last observation is the one that ended the episode"
    torch.testing.assert_close(env.unwrapped.rockets.state.obs[0], torch.as_tensor(obs))


def test_vector_environment_restarts_rockets_in_the_same_step():
    envs = gymnasium.make_vec("Ember/Ascent-v0", num_envs=6, vehicle=ATLAS, render_mode="rgb_array", compile=False,
                              task=AscentTask(start="flight", initial_tilt_deg=9.5, initial_rate_deg_s=120.0, max_tilt_deg=10.0))
    assert envs.metadata["autoreset_mode"] == gymnasium.vector.AutoresetMode.SAME_STEP and envs.metadata["render_fps"] == 100
    first, _ = envs.reset(seed=3)
    again, _ = envs.reset(seed=3)
    np.testing.assert_array_equal(first, again)
    ended = 0
    for _ in range(12):
        obs, reward, terminated, truncated, info = envs.step(np.zeros((6, 2), np.float32))
        over = terminated | truncated
        assert obs in envs.observation_space and reward.shape == (6,)
        if over.any():
            np.testing.assert_array_equal(info["_final_obs"], over)
            for k in np.flatnonzero(over):
                assert np.hypot(*info["final_obs"][k][:2]) > 0.98 > np.hypot(*obs[k][:2])
            ended += over.sum()
    assert ended > 0
    frames = envs.render()
    assert len(frames) == 4 and frames[0].shape == (480, 640, 3)
    envs.close()


def test_picture_shows_the_plume_where_the_nozzle_points():
    from ember_sim.learn.render import Renderer

    renderer = Renderer(1.0, 0.08, 20.0)
    ember = lambda frame: np.argwhere((frame[..., 0] > 220) & (frame[..., 1] < 190) & (frame[..., 2] < 90))  # noqa: E731
    draw = lambda thrust, dx=0.0: ember(renderer.frame(np.array([0.0, 0.0, 5.0]), np.array([0.0, 0.0, 0.0, 1.0]), np.array([dx, 0.0]), thrust, 0.4))  # noqa: E731
    assert len(draw(0.0)) == 0
    straight, half, turned = draw(20.0), draw(10.0), draw(20.0, dx=0.3)
    assert len(straight) > 1.8 * len(half) > 0
    assert abs(straight[:, 1].mean() - 319.5) < 1.5 and turned[:, 1].mean() < 310, "thrust toward +x sends the jet to -x, left when looking north"
    assert straight[:, 0].min() > 240, "below the rocket"


def test_configuration_files_and_mistakes(tmp_path):
    from ember_sim.learn.gym_env import RocketEnv, training_spec

    TrainingSpec(vehicle="atlas", policy=PolicyNetSpec(observations=["attitude_error"])).to_yaml(tmp_path / "run.yaml")
    spec, folder = training_spec(tmp_path / "run.yaml", "ascent", 1, sim_dt=0.005)
    assert (spec.vehicle, spec.num_envs, spec.sim_dt, folder) == ("atlas", 1, 0.005, tmp_path)
    assert training_spec(None, "landing", 7, vehicle=ATLAS, task={"lateral_offset": 0.0})[0].task == LandingTask(lateral_offset=0.0)
    with pytest.raises(ValueError, match="which rocket"):
        gymnasium.make("Ember/Ascent-v0")
    with pytest.raises(ValueError, match="is for the task 'ascent'"):
        training_spec(tmp_path / "run.yaml", "landing", 1)
    with pytest.raises(ValueError, match="render_mode"):
        RocketEnv(vehicle=ATLAS, render_mode="ascii")


@pytest.mark.slow
def test_stable_baselines_trains_on_it():
    sb3 = pytest.importorskip("stable_baselines3")
    from stable_baselines3.common.env_checker import check_env as check_for_sb3

    env = gymnasium.make("Ember/Ascent-v0", vehicle=ATLAS, compile=True)
    check_for_sb3(env)
    torch.manual_seed(0)
    model = sb3.PPO("MlpPolicy", env, n_steps=64, batch_size=32, n_epochs=2, device="cpu", seed=0).learn(128)
    action, _ = model.predict(env.reset(seed=0)[0], deterministic=True)
    assert model.num_timesteps == 128 and env.action_space.contains(action)
