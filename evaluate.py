"""Compare baselines and trained PPO models.   python evaluate.py --episodes 200"""
import argparse, csv, glob
import numpy as np
from stable_baselines3 import PPO
from well_env import WellControlEnv
from baselines import BASELINES, run_episode, summarize

p = argparse.ArgumentParser()
p.add_argument("--episodes", type=int, default=200)
p.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3])
a = p.parse_args()

rows = []
for level in a.levels:
    env = WellControlEnv(level=level)
    seeds = [10_000 + i for i in range(a.episodes)]      # same episodes for every policy
    policies = dict(BASELINES)
    for path in sorted(glob.glob(f"models/ppo_level{level}_seed*.zip")):
        model = PPO.load(path, device="cpu")
        policies[f"ppo_{path.split('_')[-1][:-4]}"] = (lambda m: lambda o, i: m.predict(o, deterministic=True)[0])(model)
    for name, pol in policies.items():
        s = summarize([run_episode(env, pol, sd) for sd in seeds])
        rows.append(dict(level=level, policy=name, **s))

cols = ["level", "policy", "success", "blowout", "fracture", "timeout", "return_mean", "return_sd", "max_influx", "stuck_steps", "steps"]
print(f"{'lvl':>3} {'policy':<14}{'success':>8}{'blowout':>8}{'fracture':>9}{'return':>16}{'maxInflux':>10}{'stuck':>7}{'steps':>7}")
for r in rows:
    print(f"{r['level']:>3} {r['policy']:<14}{r['success']:>8.0%}{r['blowout']:>8.0%}{r['fracture']:>9.0%}"
          f"{r['return_mean']:>9.1f}±{r['return_sd']:<6.1f}{r['max_influx']:>10.1f}{r['stuck_steps']:>7.1f}{r['steps']:>7.0f}")
with open("results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
print("wrote results.csv")
