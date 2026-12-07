"""Train a small PPO policy on Pendulum, export it to C and verify the header.

    pip install git+https://github.com/dev1-2/sb3-to-mcu
    python examples/train_and_export.py
"""

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from sb3_to_mcu.cli import main as sb3_to_mcu

env = VecNormalize(DummyVecEnv([lambda: gym.make("Pendulum-v1")]), norm_reward=False)
model = PPO("MlpPolicy", env, n_steps=1024, batch_size=64, gae_lambda=0.95, gamma=0.9,
            learning_rate=1e-3, use_sde=True, sde_sample_freq=4, verbose=0, seed=0)
model.learn(100_000)

model.save("pendulum_ppo.zip")
env.save("pendulum_vecnormalize.pkl")

# Same as running on the command line:
#   sb3-to-mcu pendulum_ppo.zip --vecnormalize pendulum_vecnormalize.pkl -o policy.h --verify
sb3_to_mcu(["pendulum_ppo.zip", "--vecnormalize", "pendulum_vecnormalize.pkl", "-o", "policy.h", "--verify"])
