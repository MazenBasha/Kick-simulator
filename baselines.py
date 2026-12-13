"""Rule-based policies + a helper to run episodes. Policies only use the noisy observations."""
import numpy as np
from well_env import CONTINUE, MW_UP, MW_DOWN, SHUT_IN, CIRCULATE, WORK_PIPE

KICK_THRESHOLD = 2.5   # bbl pit gain that counts as a kick alarm (noise sd is 0.4)


def do_nothing(obs, info):
    return CONTINUE


def drillers_method(obs, info):
    """Simplified Driller's method: shut in, circulate the influx out first, then weight up."""
    o = info["raw"]
    if not o["shut_in"]:
        if o["pit_gain"] > KICK_THRESHOLD:
            return SHUT_IN
        if o["stuck"]:
            return WORK_PIPE
        return CONTINUE
    if o["pit_gain"] > 1.0:
        return CIRCULATE
    return MW_UP


def wait_and_weight(obs, info):
    """Simplified Wait-and-Weight: shut in, weight up to kill weight first, then circulate once."""
    o = info["raw"]
    if not o["shut_in"]:
        if o["pit_gain"] > KICK_THRESHOLD:
            return SHUT_IN
        if o["stuck"]:
            return WORK_PIPE
        return CONTINUE
    if o["sicp"] > 0.1:
        return MW_UP
    return CIRCULATE


BASELINES = {"do_nothing": do_nothing, "drillers": drillers_method, "wait_weight": wait_and_weight}


def run_episode(env, policy, seed):
    obs, info = env.reset(seed=seed)
    total, done = 0.0, False
    steps = 0
    while not done:
        obs, r, term, trunc, info = env.step(int(policy(obs, info)))
        total += r
        steps += 1
        done = term or trunc
    return dict(ret=total, steps=steps, **{k: info[k] for k in ("outcome", "max_influx", "stuck_steps", "kicked")})


def summarize(results):
    n = len(results)
    out = {o: sum(r["outcome"] == o for r in results) / n for o in ("success", "blowout", "fracture", "timeout")}
    out["return_mean"] = float(np.mean([r["ret"] for r in results]))
    out["return_sd"] = float(np.std([r["ret"] for r in results]))
    out["max_influx"] = float(np.mean([r["max_influx"] for r in results]))
    out["stuck_steps"] = float(np.mean([r["stuck_steps"] for r in results]))
    out["steps"] = float(np.mean([r["steps"] for r in results]))
    return out

DEFAULT_KICK_THRESHOLD = KICK_THRESHOLD
