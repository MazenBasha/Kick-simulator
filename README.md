# Kick control with RL: starter kit

Simulation only. This is a decision-support study, not a rig controller.

## Setup (once)
    python -m venv venv
    venv\Scripts\activate          (Windows)   or   source venv/bin/activate
    pip install -r requirements.txt

## Run with the UI (easiest)
    streamlit run app.py
Opens in your browser at http://localhost:8501. No extra packages beyond requirements.txt.

### The UI at a glance
The page is written for someone with no drilling or machine-learning background.

- **Hero + "Explain it simply"**: one-sentence purpose, a *Simulation only* badge, and a
  4-step illustrated explanation (the rock pushes, the drilling fluid pushes back, too weak
  = kick, too strong = cracked rock / stuck pipe).
- **Quick demo (one click)**: drills the same well twice, first with *Do nothing*, then with
  the best available method (highest success over 40 test wells, ties go to less fluid),
  side by side, with a one-line conclusion. The best run is also loaded into step 2.
- **1 Pick a scenario**: 1 Warning signs first (prevention), 2 Sudden surprise (kick),
  3 Surprise + stuck pipe (combined). Default: 3.
- **2 Watch it**: pick a method and a well number (same number = same well), then run.
  You get an outcome banner, metric cards, a chart (pressures with the safe zone, fluid in
  the well with the alarm level, what the method did) and a narrated, numbered timeline
  ("Step 57: the system noticed the fluid and closed the well…") matching the numbered
  markers on the chart. CSV download of the run.
- **3 Compare methods**: every method drills the same wells (seeds 10000+, as in
  evaluate.py). An automatic takeaway sentence (safest, fastest of the safe ones, least
  fluid), a chart of how wells ended, a table and a CSV download.
- **4 Train your own AI**: PPO with exactly the settings of train.py, a live progress bar,
  and friendly checks on the seed input. New agents appear in steps 2 and 3 straight away.
- **Help & glossary**: how to use the app in one minute, what each outcome and action means,
  what the methods can see, experiments to try, an 18-term glossary and the limits.

Sidebar: **Simple / Expert mode** (Expert shows the simulator settings, technical names,
noisy gauge readings and every column), an optional **English / Arabic** switch for the main
labels (charts and detailed text stay in English), and the glossary. Settings changed in
Expert mode are kept when you switch back to Simple mode.

Plain wording used in the UI, with the technical term next to it:
kick = unwanted fluid entering the well, blowout = uncontrolled flow, fracture = rock cracked,
pore pressure = pressure pushing from the rock, fracture gradient = pressure limit before the
rock cracks (crack limit), mud weight = weight of the drilling fluid, shut-in = close the well,
circulate = pump the fluid out, policy = method, seed = well number, episode = one well.

Theme: `.streamlit/config.toml` (navy / slate base, one teal accent, green / amber / red only
for status). For dark mode, open the menu at the top right → Settings → Dark; the cards and
charts switch palette by themselves.

Files behind the UI: `app.py` (layout), `ui_text.py` (all wording, glossary, Arabic labels),
`ui_charts.py` (palette, icons, illustration, charts), `ui_story.py` (narrated timeline and
takeaway sentences). The UI does not change the simulator physics, rewards or baselines.

## Run from the command line
    python evaluate.py                         # baselines only, 3 levels
    python train.py --level 3 --steps 300000 --seeds 0 1 2 3 4
    python evaluate.py --episodes 200          # baselines + trained PPO models

Levels: 1 = prevention (gradual zone), 2 = kick (sudden zone), 3 = combined kick + stuck pipe.
Train one model set per level (`--level 1`, `--level 2`, `--level 3`).

## Files
- `well_env.py`  simulator (Gymnasium). All physics numbers are in the PARAMETERS block at the top.
- `baselines.py` do-nothing, simplified Driller's method, simplified Wait-and-Weight.
- `app.py`       Streamlit UI (helpers: `ui_text.py`, `ui_charts.py`, `ui_story.py`; theme in `.streamlit/config.toml`).
- `train.py`     PPO (Stable-Baselines3). `evaluate.py` compares everything, writes `results.csv`.

## First results (200 episodes, one PPO seed, 200k steps)
Rule-based baselines already succeed 97-100% in this toy world, and PPO matches them
(97% on level 3) with a much smaller max influx (0.6 vs 3.4 bbl), because it learns to
raise mud weight before the zone instead of reacting after. So the toy is easy, and a
win over the baselines will not show up unless the problem gets harder.

## Next steps
1. Show the simulator and the PARAMETERS to your mentor; fix unrealistic numbers.
2. Make it harder in ways he confirms are realistic (more noise, hidden pore-pressure
   changes, smaller margin between pore and fracture pressure, delayed detection).
3. Add the early-warning model: generate data from the simulator, train a classifier
   (scikit-learn) on the signals, feed its warning into the agent's state.
4. Run 5 seeds per level, add confidence intervals, then the ablations from the proposal.
5. Plots: success rate per policy and level, influx over time for one episode.
