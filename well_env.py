"""
Toy well-control simulator for the course project (Gymnasium environment).

It is deliberately SIMPLE. Pressures are in "equivalent mud weight" (ppg), so the
agent only has to compare numbers: if the pressure in the well (mud weight + a
little circulation pressure) is lower than the formation pore pressure, fluid
flows in (a KICK). Every number here is a placeholder to be reviewed with your
mentor (see PARAMETERS below).

Levels (the three scenario levels in the proposal):
  1 = prevention : high-pressure zone arrives GRADUALLY (warning signs visible)
  2 = kick       : zone arrives SUDDENLY, you must detect and respond
  3 = combined   : sudden zone + stuck pipe (differential sticking, and the pipe
                   often sticks right when the kick starts)

Actions (discrete):
  0 CONTINUE   keep drilling
  1 MW_UP      raise mud weight by 0.2 ppg
  2 MW_DOWN    lower mud weight by 0.2 ppg
  3 SHUT_IN    close the BOP; the choke holds the well, no new influx
  4 CIRCULATE  circulate the influx out (slower if the pipe is stuck)
  5 WORK_PIPE  jar / work the pipe to try to free it

The agent does NOT see the pore pressure. It sees noisy signals only.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

# ----------------------------- PARAMETERS (ask your mentor) -----------------------------
P_NORMAL = 9.6          # normal pore pressure (ppg)
MW_START = 10.0         # starting mud weight (ppg)
ECD = 0.15              # extra pressure while circulating/drilling (ppg)
MW_STEP = 0.2           # one MW_UP / MW_DOWN changes mud weight by this
FG_BASE, FG_SLOPE = 11.8, 1.0   # fracture gradient = FG_BASE + FG_SLOPE * depth_fraction
INFLUX_GAIN = 4.0       # bbl of influx per step per ppg of underbalance
BLOWOUT_BBL = 50.0      # influx above this = uncontrolled well
GAS_EXPANSION = 0.02    # extra shut-in pressure (ppg) per bbl of influx still in the well
CIRC_RATE, CIRC_RATE_STUCK = 8.0, 4.0   # bbl of influx removed per CIRCULATE step
DRILL_STEPS = 120       # steps needed to reach target depth at full speed
SIGMA_PIT, SIGMA_FLOW, SIGMA_ROP, SIGMA_SICP = 0.4, 0.3, 0.05, 0.03
LOOKAHEAD = 0.04       # how far ahead the "drilling break" signal can see (depth fraction)
STICK_BASE, STICK_OVERBAL_GAIN, STICK_OVERBAL_FREE = 0.002, 0.05, 0.8
P_FORCED_STICK_AT_KICK = 0.7   # level 3: chance the pipe sticks when the kick begins
# ------------------------------------------------------------------------------------------

CONTINUE, MW_UP, MW_DOWN, SHUT_IN, CIRCULATE, WORK_PIPE = range(6)
ACTION_NAMES = ["CONTINUE", "MW_UP", "MW_DOWN", "SHUT_IN", "CIRCULATE", "WORK_PIPE"]


class WellControlEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, level=3, max_steps=300):
        super().__init__()
        assert level in (1, 2, 3)
        self.level = level
        self.max_steps = max_steps
        self.action_space = spaces.Discrete(6)
        self.observation_space = spaces.Box(-10.0, 10.0, shape=(10,), dtype=np.float32)

    # ---------------------------------------------------------------- helpers
    def _pp(self, d):
        """True pore pressure at depth fraction d (hidden from the agent)."""
        f = np.clip((d - (self.zone_start - self.ramp)) / self.ramp, 0.0, 1.0)
        return P_NORMAL + (self.zone_pp - P_NORMAL) * f

    def _fg(self, d):
        return FG_BASE + FG_SLOPE * d

    def _observe(self):
        rng = self.np_random
        pp_ahead = self._pp(self.depth + LOOKAHEAD)
        raw = dict(
            flow_diff=self.kick_rate + rng.normal(0, SIGMA_FLOW),            # flow out - flow in
            pit_gain=self.influx + rng.normal(0, SIGMA_PIT),                 # pit volume gain
            rop=1.0 + 0.5 * max(-0.5, pp_ahead - self.mw) + rng.normal(0, SIGMA_ROP),  # drilling break
            mw=self.mw,
            depth=self.depth,
            stuck=float(self.stuck),
            shut_in=float(self.shut_in),
            sicp=(max(0.0, self._pp(self.depth) - self.mw) + rng.normal(0, SIGMA_SICP)) if self.shut_in else 0.0,
            frac_margin=self._fg(self.depth) - self.mw,                      # from a leak-off test
        )
        vec = np.array([
            raw["flow_diff"] / 2.0, raw["pit_gain"] / 10.0, raw["rop"], (raw["mw"] - 10.0) / 1.5,
            raw["depth"], raw["stuck"], raw["shut_in"], raw["sicp"] * 2.0,
            (raw["frac_margin"] - 1.5) / 1.0, self.t / self.max_steps,
        ], dtype=np.float32)
        return vec, raw

    # ---------------------------------------------------------------- gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        self.zone_start = rng.uniform(0.25, 0.65)
        self.zone_pp = rng.uniform(10.3, 11.0)
        self.ramp = 0.10 if self.level == 1 else 0.005
        self.force_stick = (self.level == 3) and (rng.random() < P_FORCED_STICK_AT_KICK)
        self.depth, self.mw, self.influx = 0.0, MW_START, 0.0
        self.shut_in = False
        self.stuck = False
        self.kick_started = False
        self.kick_rate = 0.0
        self.t = 0
        self.stat = dict(max_influx=0.0, stuck_steps=0, outcome="timeout", kicked=False)
        vec, raw = self._observe()
        return vec, {"raw": raw, **self.stat}

    def step(self, action):
        rng = self.np_random
        self.t += 1
        reward = -0.01
        stick_over = max(0.0, self.mw - P_NORMAL)      # overbalance against normal-pressure zones

        # ---- apply action
        if action == MW_UP:
            self.mw += MW_STEP
        elif action == MW_DOWN:
            self.mw -= MW_STEP
        elif action == SHUT_IN:
            self.shut_in = True
        elif action == CIRCULATE:
            self.influx = max(0.0, self.influx - (CIRC_RATE_STUCK if self.stuck else CIRC_RATE))
        elif action == WORK_PIPE and self.stuck:
            if rng.random() < max(0.05, 0.5 - 0.25 * stick_over):
                self.stuck = False
        self.mw = float(np.clip(self.mw, 9.0, 13.0))

        # ---- physics
        pp = self._pp(self.depth)
        fg = self._fg(self.depth)
        bhp = self.mw + ECD
        self.kick_rate = 0.0
        if not self.shut_in and pp > bhp:
            self.kick_rate = INFLUX_GAIN * (pp - bhp)
            self.influx += self.kick_rate
            if not self.kick_started:
                self.kick_started = True
                self.stat["kicked"] = True
                if self.force_stick:
                    self.stuck = True
            reward -= 1.0 * (pp - bhp)                 # underbalance penalty

        if self.level == 3 and not self.stuck:         # differential sticking
            p = STICK_BASE + STICK_OVERBAL_GAIN * max(0.0, stick_over - STICK_OVERBAL_FREE)
            if self.shut_in:
                p *= 3.0                                # pipe not moving
            if rng.random() < p:
                self.stuck = True

        # well is controlled again -> choke opened automatically
        if self.shut_in and self.influx <= 0.0 and self.mw + ECD >= pp + 0.05:
            self.shut_in = False

        # ---- progress
        if not self.stuck and not self.shut_in:
            speed = (1.0 / DRILL_STEPS) * max(0.2, 1.0 - 0.3 * max(0.0, self.mw - 10.0))
            self.depth += speed
            reward += 10.0 * speed
        if self.stuck:
            reward -= 0.1
            self.stat["stuck_steps"] += 1
        reward -= 0.05 * self.influx
        self.stat["max_influx"] = max(self.stat["max_influx"], self.influx)

        # ---- termination
        terminated = truncated = False
        wellbore = (max(self.mw + ECD, pp + 0.05) + GAS_EXPANSION * self.influx) if self.shut_in else bhp
        if wellbore >= fg:
            reward -= 60.0; terminated = True; self.stat["outcome"] = "fracture"
        elif self.influx > BLOWOUT_BBL:
            reward -= 100.0; terminated = True; self.stat["outcome"] = "blowout"
        elif self.depth >= 1.0:
            reward += 20.0; terminated = True; self.stat["outcome"] = "success"
        elif self.t >= self.max_steps:
            truncated = True

        vec, raw = self._observe()
        return vec, float(reward), terminated, truncated, {"raw": raw, **self.stat}


# Snapshot of the original parameter values, so a UI can offer "reset to defaults".
_PARAM_NAMES = ["INFLUX_GAIN", "FG_BASE", "SIGMA_PIT", "SIGMA_FLOW", "SIGMA_ROP", "SIGMA_SICP",
                "STICK_BASE", "P_FORCED_STICK_AT_KICK", "BLOWOUT_BBL", "LOOKAHEAD"]
DEFAULTS = {k: globals()[k] for k in _PARAM_NAMES}
