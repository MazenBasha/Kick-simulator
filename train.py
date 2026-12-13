"""Train PPO on one scenario level.   python train.py --level 3 --steps 300000 --seeds 0 1 2"""
import argparse, os
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from well_env import WellControlEnv

p = argparse.ArgumentParser()
p.add_argument("--level", type=int, default=1, choices=[1, 2, 3])
p.add_argument("--steps", type=int, default=300_000)
p.add_argument("--seeds", type=int, nargs="+", default=[0])
a = p.parse_args()

os.makedirs("models", exist_ok=True)
for seed in a.seeds:
    env = make_vec_env(lambda: WellControlEnv(level=a.level), n_envs=8, seed=seed)
    model = PPO("MlpPolicy", env, n_steps=256, batch_size=256, learning_rate=3e-4,
                gamma=0.99, ent_coef=0.01, seed=seed, device="cpu", verbose=0)
    model.learn(total_timesteps=a.steps)
    path = f"models/ppo_level{a.level}_seed{seed}"
    model.save(path)
    print("saved", path)
