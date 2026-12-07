"""End-to-end tests: build SB3 models, export them, compile the C header and compare.

Freshly initialised SB3 policies have tiny output layers (gain 0.01), which would make
the comparison too easy. We therefore randomise the weights before saving.
"""

import pickle
import shutil

import gymnasium as gym
import numpy as np
import pytest
import torch
from stable_baselines3 import A2C, DDPG, PPO, SAC, TD3
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from sb3_to_mcu import convert
from sb3_to_mcu.cli import main
from sb3_to_mcu.extract import ConversionError, load_policy
from sb3_to_mcu.quantize import quantize_spec
from sb3_to_mcu.reference import forward
from sb3_to_mcu.verify import find_compiler, run_header, sample_observations, sb3_predict

needs_cc = pytest.mark.skipif(find_compiler() is None, reason="no C compiler available")


def _randomize(model, scale=0.6, seed=0):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.policy.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * scale)
    return model


def _save(model, tmp_path, name="model"):
    path = tmp_path / f"{name}.zip"
    model.save(path)
    return str(path)


CASES = [
    ("ppo_box", lambda: PPO("MlpPolicy", "Pendulum-v1", seed=0)),
    ("ppo_relu_deep", lambda: PPO("MlpPolicy", "Pendulum-v1", seed=0,
                                  policy_kwargs=dict(net_arch=[32, 16, 8], activation_fn=torch.nn.ReLU))),
    ("ppo_elu", lambda: PPO("MlpPolicy", "MountainCarContinuous-v0", seed=0,
                            policy_kwargs=dict(activation_fn=torch.nn.ELU))),
    ("ppo_sde_squash", lambda: PPO("MlpPolicy", "Pendulum-v1", seed=0, use_sde=True,
                                   policy_kwargs=dict(squash_output=True))),
    ("a2c_discrete", lambda: A2C("MlpPolicy", "CartPole-v1", seed=0)),
    ("ppo_discrete_silu", lambda: PPO("MlpPolicy", "Acrobot-v1", seed=0,
                                      policy_kwargs=dict(activation_fn=torch.nn.SiLU))),
    ("sac", lambda: SAC("MlpPolicy", "Pendulum-v1", seed=0, buffer_size=1000)),
    ("td3", lambda: TD3("MlpPolicy", "Pendulum-v1", seed=0, buffer_size=1000)),
    ("ddpg_small", lambda: DDPG("MlpPolicy", "MountainCarContinuous-v0", seed=0, buffer_size=1000,
                                policy_kwargs=dict(net_arch=[16, 16]))),
]


@pytest.mark.parametrize("name,factory", CASES, ids=[c[0] for c in CASES])
def test_reference_matches_sb3(name, factory, tmp_path):
    model = _randomize(factory())
    path = _save(model, tmp_path)
    spec = load_policy(path)
    obs = sample_observations(spec, model.observation_space, 300)
    ref = forward(spec, obs)
    truth = sb3_predict(path, obs, None)
    if spec.action_kind == "discrete":
        assert np.array_equal(ref, truth.reshape(-1))
    else:
        np.testing.assert_allclose(ref, truth.reshape(ref.shape), atol=2e-5)


@needs_cc
@pytest.mark.parametrize("name,factory", CASES, ids=[c[0] for c in CASES])
@pytest.mark.parametrize("int8", [False, True], ids=["f32", "int8"])
def test_c_header_matches(name, factory, int8, tmp_path):
    model = _randomize(factory())
    path = _save(model, tmp_path)
    header = tmp_path / "policy.h"
    spec = convert(path, header, int8=int8)
    q = quantize_spec(spec) if int8 else None
    obs = sample_observations(spec, model.observation_space, 300)
    c_out = run_header(header, spec, "policy", obs, find_compiler())
    ref = forward(spec, obs, q)
    if spec.action_kind == "discrete":
        assert np.array_equal(c_out, ref)
    else:
        np.testing.assert_allclose(c_out, ref, atol=1e-4)
    if not int8:
        truth = sb3_predict(path, obs, None)
        if spec.action_kind == "discrete":
            assert np.array_equal(c_out, truth.reshape(-1))
        else:
            np.testing.assert_allclose(c_out, truth.reshape(c_out.shape), atol=1e-4)


@needs_cc
def test_vecnormalize_is_baked_in(tmp_path):
    venv = VecNormalize(DummyVecEnv([lambda: gym.make("Pendulum-v1")]), norm_reward=False, clip_obs=5.0)
    venv.reset()
    for _ in range(200):
        venv.step(np.array([venv.action_space.sample()]))
    model = _randomize(PPO("MlpPolicy", venv, seed=0))
    path = _save(model, tmp_path)
    stats = tmp_path / "vecnormalize.pkl"
    venv.save(stats)

    header = tmp_path / "pend.h"
    spec = convert(path, header, name="pend", vecnormalize=str(stats))
    obs = sample_observations(spec, model.observation_space, 300)
    c_out = run_header(header, spec, "pend", obs, find_compiler())
    truth = sb3_predict(path, obs, str(stats))
    np.testing.assert_allclose(c_out, truth.reshape(c_out.shape), atol=1e-4)
    with open(stats, "rb") as f:
        assert pickle.load(f).clip_obs == 5.0
    assert "pend_obs_mean" in header.read_text()


def test_int8_is_close_and_smaller(tmp_path):
    model = _randomize(PPO("MlpPolicy", "Pendulum-v1", seed=0, policy_kwargs=dict(net_arch=[64, 64])), scale=0.2)
    path = _save(model, tmp_path)
    spec = load_policy(path)
    obs = sample_observations(spec, model.observation_space, 500)
    f32 = forward(spec, obs)
    q8 = forward(spec, obs, quantize_spec(spec))
    span = spec.action_high - spec.action_low
    assert np.max(np.abs(f32 - q8) / span) < 0.02  # within 2% of the action range
    a = convert(path, tmp_path / "a.h")
    convert(path, tmp_path / "b.h", int8=True)
    assert a is not None
    assert (tmp_path / "b.h").stat().st_size < (tmp_path / "a.h").stat().st_size


def test_rejects_image_observations(tmp_path):
    from gymnasium import spaces

    class ImgEnv(gym.Env):
        observation_space = spaces.Box(0, 255, (36, 36, 3), np.uint8)
        action_space = spaces.Discrete(2)

        def reset(self, seed=None, options=None):
            return self.observation_space.sample(), {}

        def step(self, a):
            return self.observation_space.sample(), 0.0, True, False, {}

    model = PPO("CnnPolicy", ImgEnv(), n_steps=8, batch_size=8)
    path = _save(model, tmp_path)
    with pytest.raises(ConversionError):
        load_policy(path)


@needs_cc
def test_cli_verify(tmp_path, capsys):
    model = _randomize(SAC("MlpPolicy", "Pendulum-v1", seed=0, buffer_size=1000))
    path = _save(model, tmp_path)
    out = tmp_path / "sac.h"
    assert main([path, "-o", str(out), "-n", "sac", "--verify", "200"]) == 0
    text = capsys.readouterr().out
    assert "C vs SB3 predict()" in text
    err = float(text.split("C vs SB3 predict()   : max abs error ")[1].split()[0])
    assert err < 1e-4


@pytest.mark.skipif(shutil.which("g++") is None, reason="no C++ compiler")
def test_header_compiles_as_cpp(tmp_path):
    import subprocess

    model = _randomize(TD3("MlpPolicy", "Pendulum-v1", seed=0, buffer_size=1000))
    path = _save(model, tmp_path)
    convert(path, tmp_path / "policy.h", int8=True)
    (tmp_path / "main.cpp").write_text(
        '#include "policy.h"\nint main(){float o[POLICY_OBS_DIM]={0};float a[POLICY_ACT_DIM];policy_act(o,a);return 0;}\n'
    )
    subprocess.run(["g++", "-std=c++11", "-Wall", "-Werror", "-o", str(tmp_path / "m"), str(tmp_path / "main.cpp")],
                   check=True, cwd=tmp_path)
