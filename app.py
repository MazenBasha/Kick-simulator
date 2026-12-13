"""
Streamlit UI for the kick-control project.
Run from this folder:   streamlit run app.py

Layout: hero -> "explain it simply" -> quick demo -> step 1 (pick a scenario) ->
tabs for step 2 (watch one well), step 3 (compare methods), step 4 (train an AI), help.
Wording lives in ui_text.py, charts/icons in ui_charts.py, narration in ui_story.py.
The simulator (well_env.py) and the rule-based methods (baselines.py) are not changed here;
the sidebar only sets the same parameter globals the original UI set.
"""
import glob
import html
import os
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import baselines
import ui_charts as UC
import ui_story as US
import ui_text as UT
import well_env as W
from baselines import BASELINES, run_episode, summarize
from well_env import ACTION_NAMES, WellControlEnv

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models")
COMPARE_SEED0 = 10_000            # comparison wells are seeds 10000, 10001, ... (same as evaluate.py)
DEMO_RANK_WELLS = 40              # wells used to pick the "best method" for the quick demo
TRAIN_LENGTHS = {"Quick": 100_000, "Standard": 200_000, "Thorough": 500_000}

st.set_page_config(page_title="Kick Control with AI · simulator", page_icon="🛢️", layout="wide",
                   initial_sidebar_state="auto")
ss = st.session_state

# ------------------------------------------------------------------ simulator parameters (session state)
D = W.DEFAULTS
PARAM_DEFAULTS = dict(noise=1.0, influx_gain=float(D["INFLUX_GAIN"]), fg_base=float(D["FG_BASE"]),
                      stick_base=float(D["STICK_BASE"]), p_forced=float(D["P_FORCED_STICK_AT_KICK"]),
                      kick_thr=float(baselines.DEFAULT_KICK_THRESHOLD))
ss.setdefault("params", dict(PARAM_DEFAULTS))
ss.setdefault("level", 3)
ss.setdefault("lang", "English")
ss.setdefault("expert", False)
ss.setdefault("watch_seed", 1)


def apply_params(p):
    """Same assignments the original UI made; functions in well_env / baselines read these at call time."""
    W.INFLUX_GAIN = p["influx_gain"]
    W.FG_BASE = p["fg_base"]
    W.STICK_BASE = p["stick_base"]
    W.P_FORCED_STICK_AT_KICK = p["p_forced"]
    W.SIGMA_PIT = D["SIGMA_PIT"] * p["noise"]
    W.SIGMA_FLOW = D["SIGMA_FLOW"] * p["noise"]
    W.SIGMA_ROP = D["SIGMA_ROP"] * p["noise"]
    W.SIGMA_SICP = D["SIGMA_SICP"] * p["noise"]
    baselines.KICK_THRESHOLD = p["kick_thr"]


def _sync_param(name):
    ss.params[name] = ss[f"_w_{name}"]


def _reset_params():
    ss.params = dict(PARAM_DEFAULTS)


def param_slider(name, label, tech, lo, hi, step, help_text, fmt=None):
    """Slider whose value survives Simple mode (where it is not drawn)."""
    ss[f"_w_{name}"] = ss.params[name]
    st.slider(f"{label} :gray[· {tech}]", lo, hi, step=step, key=f"_w_{name}", help=help_text, format=fmt,
              on_change=_sync_param, args=(name,))


# ------------------------------------------------------------------ theme + CSS
def theme_name():
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


THEME = theme_name()
PAL = UC.PALETTES[THEME]


def inject_css(pal, dark):
    soft = (lambda c: f"color-mix(in srgb, {c} 16%, transparent)")
    on_accent = "#042F2E" if dark else "#FFFFFF"
    shadow = ("0 1px 2px rgba(0,0,0,.4), 0 10px 30px rgba(0,0,0,.35)" if dark
              else "0 1px 2px rgba(15,23,42,.04), 0 8px 28px rgba(15,23,42,.07)")
    css = f"""
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root {{
  --kc-card:{pal['card']}; --kc-fg:{pal['fg']}; --kc-muted:{pal['muted']}; --kc-border:{pal['border']};
  --kc-shadow:{shadow}; --kc-accent:{pal['accent']}; --kc-accent-soft:{soft(pal['accent'])};
  --kc-on-accent:{on_accent}; --kc-ink:{pal['ink']};
  --kc-good:{pal['good']}; --kc-warn:{pal['warn']}; --kc-bad:{pal['bad']}; --kc-neutral:{pal['muted']};
}}
.block-container {{ padding-top: 3.2rem; padding-bottom: 3rem; max-width: 1320px; }}
[data-testid="stAppDeployButton"] {{ display: none; }}
.kc-good {{ --c: var(--kc-good); }} .kc-bad {{ --c: var(--kc-bad); }} .kc-warn {{ --c: var(--kc-warn); }}
.kc-neutral {{ --c: var(--kc-neutral); }} .kc-info {{ --c: var(--kc-ink); }} .kc-accent {{ --c: var(--kc-accent); }}

/* hero */
.kc-hero {{ position: relative; overflow: hidden; border-radius: 22px; padding: 30px 34px 26px;
  background: linear-gradient(130deg, #0B1628 0%, #12284A 55%, #0E4249 100%); color: #F8FAFC;
  box-shadow: 0 18px 40px rgba(11,22,40,.28); margin-bottom: 1.1rem; }}
.kc-hero::after {{ content: ""; position: absolute; right: -120px; top: -140px; width: 420px; height: 420px;
  border-radius: 50%; background: radial-gradient(circle, rgba(45,212,191,.30), transparent 65%); }}
.kc-hero .kc-h1 {{ font-size: clamp(1.7rem, 3.2vw, 2.45rem); font-weight: 800; letter-spacing: -.02em;
  line-height: 1.15; margin: 12px 0 8px; color: #FFFFFF; position: relative; z-index: 1; }}
.kc-hero p {{ color: #CBD5E1; font-size: 1.06rem; max-width: 820px; margin: 0; position: relative; z-index: 1; }}
.kc-hero .kc-meta {{ color: #94A3B8; font-size: .82rem; margin-top: 14px; position: relative; z-index: 1; }}
.kc-badges {{ display: flex; gap: 8px; flex-wrap: wrap; position: relative; z-index: 1; }}
.kc-badge {{ display: inline-flex; align-items: center; gap: 6px; padding: 4px 11px; border-radius: 999px;
  font-size: .74rem; font-weight: 700; letter-spacing: .06em; text-transform: uppercase;
  color: #FCD34D; background: rgba(251,191,36,.13); border: 1px solid rgba(251,191,36,.5); }}
.kc-badge.soft {{ color: #E2E8F0; background: rgba(255,255,255,.07); border-color: rgba(255,255,255,.2);
  text-transform: none; letter-spacing: 0; font-weight: 500; }}

/* cards */
.kc-card {{ background: var(--kc-card); color: var(--kc-fg); border: 1px solid var(--kc-border);
  border-radius: 16px; padding: 18px 20px; box-shadow: var(--kc-shadow); }}
.kc-muted {{ color: var(--kc-muted); }}
.kc-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 12px; margin: 6px 0 14px; }}
.kc-metric {{ display: flex; gap: 12px; align-items: center; padding: 14px 16px; }}
.kc-ic {{ flex: 0 0 auto; width: 40px; height: 40px; border-radius: 12px; display: flex; align-items: center;
  justify-content: center; color: var(--c, var(--kc-accent));
  background: color-mix(in srgb, var(--c, var(--kc-accent)) 15%, transparent); }}
.kc-ml {{ font-size: .72rem; text-transform: uppercase; letter-spacing: .06em; font-weight: 600; color: var(--kc-muted); }}
.kc-mv {{ font-size: 1.22rem; font-weight: 700; line-height: 1.25; color: var(--kc-fg); }}
.kc-ms {{ font-size: .78rem; color: var(--kc-muted); }}
.kc-mv, .kc-ms, .kc-outcome-sub, .kc-step-sub {{ unicode-bidi: plaintext; }}
.kc-pill {{ display: inline-block; white-space: nowrap; padding: 2px 10px; border-radius: 999px; font-size: .74rem; font-weight: 600;
  color: var(--c, var(--kc-accent)); background: color-mix(in srgb, var(--c, var(--kc-accent)) 15%, transparent); }}

/* outcome banner */
.kc-outcome {{ display: flex; align-items: center; gap: 14px; border-left: 6px solid var(--c); padding: 14px 18px; }}
.kc-outcome .kc-ic {{ width: 46px; height: 46px; }}
.kc-outcome-title {{ font-size: 1.15rem; font-weight: 700; color: var(--c); }}
.kc-outcome-sub {{ font-size: .86rem; color: var(--kc-muted); }}

/* numbered step headers */
.kc-step {{ display: flex; align-items: center; gap: 12px; margin: 1.5rem 0 .55rem; }}
.kc-num {{ flex: 0 0 auto; width: 28px; height: 28px; border-radius: 50%; display: inline-flex; align-items: center;
  justify-content: center; background: var(--kc-accent); color: var(--kc-on-accent); font-weight: 700; font-size: .9rem; }}
.kc-step-title {{ font-size: 1.32rem; font-weight: 750; letter-spacing: -.01em; line-height: 1.2; }}
.kc-step-sub {{ font-size: .9rem; color: var(--kc-muted); }}

/* explain-it-simply cards */
.kc-explain-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(205px, 1fr)); gap: 14px; margin: 4px 0 10px; }}
.kc-explain {{ background: var(--kc-card); color: var(--kc-fg); border: 1px solid var(--kc-border); border-radius: 16px;
  overflow: hidden; box-shadow: var(--kc-shadow); }}
.kc-explain-art svg {{ display: block; }}
.kc-explain-body {{ padding: 12px 14px 14px; }}
.kc-explain-head {{ display: flex; gap: 8px; align-items: center; }}
.kc-explain-head .kc-num {{ width: 22px; height: 22px; font-size: .78rem; }}
.kc-explain-body p {{ font-size: .88rem; color: var(--kc-muted); margin: 6px 0 8px; }}

/* timeline */
.kc-tl-title {{ font-weight: 700; font-size: 1.02rem; margin-bottom: 8px; }}
.kc-tl {{ list-style: none; margin: 0; padding: 0; display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); column-gap: 28px; }}
.kc-tl li {{ display: grid; grid-template-columns: 26px 1fr; gap: 10px; padding: 8px 0;
  border-bottom: 1px dashed var(--kc-border); font-size: .9rem; line-height: 1.4; }}

.kc-tl-n {{ width: 22px; height: 22px; border-radius: 50%; background: var(--c); color: #fff; font-size: .74rem;
  font-weight: 700; display: inline-flex; align-items: center; justify-content: center; margin-top: 1px; }}
.kc-tl-step {{ font-size: .74rem; font-weight: 700; text-transform: uppercase; letter-spacing: .05em; color: var(--c); }}
.kc-tl-foot {{ font-size: .76rem; color: var(--kc-muted); margin-top: 8px; }}

/* callout + empty state + footer */
.kc-callout {{ display: flex; gap: 12px; align-items: flex-start; border-radius: 14px; padding: 14px 18px;
  background: var(--kc-accent-soft); border: 1px solid color-mix(in srgb, var(--kc-accent) 35%, transparent);
  color: var(--kc-fg); margin: 6px 0 14px; font-size: .97rem; line-height: 1.5; }}
.kc-callout .kc-ic {{ --c: var(--kc-accent); }}
.kc-empty {{ text-align: center; padding: 34px 20px; border: 1.5px dashed var(--kc-border); border-radius: 16px;
  color: var(--kc-muted); margin: 10px 0; }}
.kc-empty .kc-ic {{ margin: 0 auto 10px; width: 52px; height: 52px; }}
.kc-empty b {{ color: var(--kc-fg); font-size: 1.02rem; }}
.kc-footer {{ margin-top: 2.6rem; padding-top: 1.1rem; border-top: 1px solid var(--kc-border); font-size: .84rem;
  color: var(--kc-muted); display: grid; gap: 6px; }}
.kc-footer b {{ color: var(--kc-fg); }}
.kc-scn {{ display: flex; gap: 14px; align-items: flex-start; }}
.kc-chips {{ display: flex; gap: 6px; flex-wrap: wrap; }}

/* buttons + tabs */
[data-testid="stBaseButton-primary"] {{ background: linear-gradient(135deg, var(--kc-accent), color-mix(in srgb, var(--kc-accent) 70%, #0B1628));
  border: none; color: var(--kc-on-accent); font-weight: 600; border-radius: 12px;
  box-shadow: 0 6px 18px color-mix(in srgb, var(--kc-accent) 35%, transparent); transition: transform .12s, filter .12s; }}
[data-testid="stBaseButton-primary"]:hover {{ filter: brightness(1.08); transform: translateY(-1px); color: var(--kc-on-accent); border: none; }}
[data-testid="stBaseButton-primary"] p {{ color: var(--kc-on-accent); }}
[data-testid="stBaseButton-secondary"] {{ border-radius: 12px; font-weight: 500; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid var(--kc-border); }}
.stTabs [data-baseweb="tab"] {{ padding: 10px 16px; }}
.stTabs [data-baseweb="tab"] p {{ font-size: 1rem; font-weight: 600; }}
.stTabs [data-baseweb="tab-highlight"] {{ background-color: var(--kc-accent); }}
.stTabs [aria-selected="true"] p {{ color: var(--kc-accent); }}
[data-testid="stExpander"] details {{ border-radius: 14px; }}
@media (max-width: 640px) {{
  .kc-hero {{ padding: 22px 20px; border-radius: 16px; }}
  .kc-grid {{ grid-template-columns: 1fr 1fr; }}
  .kc-step-title {{ font-size: 1.15rem; }}
}}
"""
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def H(markup):
    """Render custom HTML. Lines are stripped so Markdown never turns indented HTML into a code block."""
    st.markdown("".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


def esc(text):
    return html.escape(str(text))


def md_bold(text):
    """Escape, then turn **x** into <b>x</b> (used for story sentences)."""
    parts = esc(text).split("**")
    return "".join(f"<b>{p}</b>" if i % 2 else p for i, p in enumerate(parts))


def metric_card(icon_name, label, value, sub="", status="accent"):
    return (f'<div class="kc-card kc-metric kc-{status}"><div class="kc-ic">{UC.icon(icon_name, 21)}</div>'
            f'<div><div class="kc-ml">{esc(label)}</div><div class="kc-mv">{esc(value)}</div>'
            f'<div class="kc-ms">{esc(sub)}</div></div></div>')


def metric_grid(cards, rtl=False):
    H(f'<div class="kc-grid" dir="{"rtl" if rtl else "ltr"}">{"".join(cards)}</div>')


def outcome_banner(outcome, subtitle, lang="en"):
    o = UT.OUTCOMES[outcome]
    status = o["status"]
    H(f'<div class="kc-card kc-outcome kc-{status}" dir="{"rtl" if lang == "ar" else "ltr"}">'
      f'<div class="kc-ic">{UC.icon(o["icon"], 26)}</div><div>'
      f'<div class="kc-outcome-title">{esc(UT.tr("out_" + outcome, lang))}</div>'
      f'<div class="kc-outcome-sub">{esc(subtitle)}</div></div></div>')


def step_header(n, title, sub, rtl=False):
    H(f'<div class="kc-step" dir="{"rtl" if rtl else "ltr"}"><span class="kc-num">{n}</span><div>'
      f'<div class="kc-step-title">{esc(title)}</div><div class="kc-step-sub">{esc(sub)}</div></div></div>')


def empty_state(icon_name, title, text):
    H(f'<div class="kc-empty"><div class="kc-ic kc-accent">{UC.icon(icon_name, 26)}</div>'
      f'<b>{esc(title)}</b><div>{esc(text)}</div></div>')


def callout(text_md, icon_name="trophy"):
    H(f'<div class="kc-callout"><div class="kc-ic">{UC.icon(icon_name, 20)}</div><div>{md_bold(text_md)}</div></div>')


def show_fig(fig):
    st.pyplot(fig, clear_figure=True, width="stretch")
    plt.close(fig)


def glossary(expert):
    for plain, tech, text in UT.GLOSSARY:
        st.markdown(f"**{plain}** :gray[· {tech}]  \n{text}")


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    H('<div style="display:flex;align-items:center;gap:10px;margin:4px 0 6px">'
      f'<div style="width:34px;height:34px;border-radius:10px;background:linear-gradient(135deg,#2DD4BF,#0F766E);'
      f'display:flex;align-items:center;justify-content:center;color:#fff">{UC.icon("drop", 19)}</div>'
      '<div><div style="font-weight:700;font-size:1.02rem;line-height:1.1">Kick Control</div>'
      '<div style="font-size:.78rem;opacity:.7">RL decision-support simulator</div></div></div>')
    st.radio("Language · اللغة", ["English", "العربية"], key="lang", horizontal=True,
             help="Switch the main labels to Arabic. Charts, tables and detailed explanations stay in English.")
    LANG = "ar" if ss.lang == "العربية" else "en"
    RTL = LANG == "ar"

    def T(key):
        return UT.tr(key, LANG)

    st.toggle(T("expert"), key="expert",
              help="Simple mode shows plain summaries only. Expert mode adds the simulator settings, technical "
                   "names, the noisy gauge readings and every column of the results.")
    EXPERT = bool(ss.expert)
    st.caption("Expert mode: all settings and technical details." if EXPERT
               else "Simple mode: plain summaries. Turn on Expert mode for all settings.")
    st.divider()

    if EXPERT:
        st.markdown("**Simulator settings**")
        st.caption("These change the virtual well for every step below. The standard values are placeholders "
                   "to be checked with a mentor.")
        param_slider("noise", "How noisy the gauges are", "sensor noise ×", 0.5, 5.0, 0.1,
                     "How much random jitter the gauges have. 1.0 is the standard. Higher values make the warning "
                     "signs harder to read for every method, including the AI.")
        param_slider("influx_gain", "How fast fluid flows in", "influx gain, bbl/step/ppg", 1.0, 10.0, 0.5,
                     "Barrels of fluid that flow in per step for each unit the push-back is too weak. "
                     "Higher means kicks grow faster and there is less time to react.")
        param_slider("fg_base", "Rock strength", "fracture gradient at surface, ppg", 11.0, 13.0, 0.1,
                     "The pressure limit before the rock cracks. Lower means a smaller safe zone, so making the "
                     "drilling fluid heavier cracks the rock sooner.")
        param_slider("stick_base", "Everyday chance the pipe sticks", "base stuck-pipe chance per step",
                     0.0, 0.02, 0.001, "Scenario 3 only. The chance, at every step, that the pipe sticks even "
                                       "when nothing else is wrong.", fmt="%.3f")
        param_slider("p_forced", "Chance the pipe sticks when a kick starts", "scenario 3", 0.0, 1.0, 0.05,
                     "Scenario 3 only. 0 means the pipe never sticks because of the kick; 1 means it always does.")
        param_slider("kick_thr", "Alarm level for the textbook methods", "kick alarm threshold, bbl", 1.0, 8.0, 0.5,
                     "How many extra barrels must show up in the tanks before methods A and B react. Low reacts "
                     "fast but can false-alarm on gauge noise; high reacts late. The AI does not use this.")
        st.button("Reset to standard settings", key="reset_params", on_click=_reset_params,
                  icon=":material/restart_alt:", width="stretch",
                  help="Put every simulator setting back to its standard value.")
    elif ss.params != PARAM_DEFAULTS:
        st.info("Custom simulator settings are active. Turn on Expert mode to see or reset them.",
                icon=":material/tune:")
    else:
        st.caption("Using the standard simulator settings.")

    with st.expander("Glossary", icon=":material/menu_book:"):
        glossary(EXPERT)
    st.divider()
    st.caption("**Simulation only.** A decision-support study with placeholder numbers. It never controls a real rig.")

apply_params(ss.params)
PARAM_KEY = tuple(sorted(ss.params.items()))
inject_css(PAL, THEME == "dark")


# ------------------------------------------------------------------ policies and simulation helpers
def model_paths(lvl):
    paths = glob.glob(os.path.join(MODEL_DIR, f"ppo_level{lvl}_seed*.zip"))

    def seed_of(p):
        s = os.path.basename(p)[len(f"ppo_level{lvl}_seed"):-4]
        return (0, int(s), "") if s.isdigit() else (1, 0, s)
    return sorted(paths, key=seed_of)


def model_key(lvl):
    return tuple((os.path.basename(p), os.path.getmtime(p)) for p in model_paths(lvl))


@st.cache_resource(show_spinner="Loading the trained AI…")
def load_model(path, mtime):
    from stable_baselines3 import PPO
    return PPO.load(path, device="cpu")


def available_policies(lvl):
    pols = {"do_nothing": BASELINES["do_nothing"], "drillers": BASELINES["drillers"],
            "wait_weight": BASELINES["wait_weight"]}
    for path in model_paths(lvl):
        seed = os.path.basename(path)[len(f"ppo_level{lvl}_seed"):-4]
        try:
            model = load_model(path, os.path.getmtime(path))
        except Exception as exc:          # a broken file should not take the page down
            st.warning(f"Could not load the AI model {os.path.basename(path)} ({exc}). It is skipped.")
            continue
        pols[f"ppo_seed{seed}"] = (lambda m: lambda o, i: m.predict(o, deterministic=True)[0])(model)
    return pols


def run_trace(env, policy, seed):
    obs, info = env.reset(seed=seed)
    rows, done = [], False
    while not done:
        a = int(policy(obs, info))
        obs, r, term, trunc, info = env.step(a)
        rows.append(dict(step=env.t, action=ACTION_NAMES[a], action_plain=UT.ACTION_PLAIN[ACTION_NAMES[a]],
                         depth=env.depth, mw=env.mw, bhp=env.mw + W.ECD, pore=env._pp(env.depth),
                         frac=env._fg(env.depth), influx=env.influx, pit_gain=info["raw"]["pit_gain"],
                         stuck=bool(env.stuck), shut_in=bool(env.shut_in), reward=r))
        done = term or trunc
    return pd.DataFrame(rows), info


@st.cache_data(show_spinner=False, max_entries=24)
def rank_methods(lvl, param_key, mkey, n=DEMO_RANK_WELLS):
    """Success rate + mean worst influx of every responding method on n test wells (for the quick demo)."""
    pols = available_policies(lvl)
    env = WellControlEnv(level=lvl)
    out = []
    for pid, pol in pols.items():
        if pid == "do_nothing":
            continue
        s = summarize([run_episode(env, pol, COMPARE_SEED0 + i) for i in range(n)])
        out.append((pid, s["success"], s["max_influx"]))
    out.sort(key=lambda r: (-r[1], r[2]))
    return out


LEVEL = int(ss.level)
policies = available_policies(LEVEL)
PIDS = list(policies)
AI_PIDS = [p for p in PIDS if p.startswith("ppo_")]

# ------------------------------------------------------------------ hero
H(f'<div class="kc-hero" dir="{"rtl" if RTL else "ltr"}"><div class="kc-badges">'
  f'<span class="kc-badge">{UC.icon("shield", 14, 2.2)} {esc(T("badge_sim"))}</span>'
  f'<span class="kc-badge soft">{esc(T("badge_support"))}</span></div>'
  f'<div class="kc-h1">{esc(T("app_title"))}</div><p>{esc(T("app_purpose"))}</p>'
  '<div class="kc-meta">University reinforcement-learning project · physics numbers are placeholders, '
  'to be validated with a mentor</div></div>')

# ------------------------------------------------------------------ explain it simply
with st.expander(T("explain_title"), expanded=not EXPERT, icon=":material/lightbulb:"):
    steps = [(T(f"ex{i}t"), T(f"ex{i}c")) for i in range(1, 5)]
    H(UC.explain_cards_html([(esc(a), esc(b)) for a, b in steps], rtl=RTL))
    st.markdown(
        "**What this app does.** A *method* watches noisy gauges at the surface (mainly extra fluid showing up in "
        "the tanks) and decides at every step what to do: keep drilling, make the drilling fluid heavier, close "
        "the well, pump the unwanted fluid out, or try to free a stuck pipe. We compare **doing nothing**, two "
        "**textbook methods** used by real drilling crews, and an **AI agent** that learned by trial and error. "
        "The best result is reaching the target depth with as little unwanted fluid as possible.")

# ------------------------------------------------------------------ quick demo
with st.container(border=True):
    dc1, dc2 = st.columns([3, 1.15], vertical_alignment="center")
    with dc1:
        H(f'<div><div class="kc-step-title" dir="{"rtl" if RTL else "ltr"}">{esc(T("demo_title"))}</div>'
          '<div class="kc-step-sub" dir="ltr">The same well is drilled twice: first with <b>no response</b>, then with the '
          f'<b>best available method</b>, side by side. Uses scenario {LEVEL}: '
          f'<b>{esc(UT.LEVELS[LEVEL]["name"])}</b> (change it in step 1).</div></div>')
    demo_clicked = dc2.button(T("demo_btn"), type="primary", key="demo_run", icon=":material/play_arrow:",
                              width="stretch", help="Runs a ready-made story in one click. Takes a few seconds.")

    if demo_clicked:
        with st.spinner("Finding the best method and a well that shows the difference…"):
            ranking = rank_methods(LEVEL, PARAM_KEY, model_key(LEVEL))
            best = ranking[0][0]
            env = WellControlEnv(level=LEVEL)
            tg = None
            for sd in range(1, 400):      # first well where doing nothing fails and the best method succeeds
                tb, ib = run_trace(env, policies["do_nothing"], sd)
                if ib["outcome"] == "success":
                    continue
                tg, ig = run_trace(env, policies[best], sd)
                if ig["outcome"] == "success":
                    break
            if tg is None:                # no such well found: still show the comparison on the last one
                tg, ig = run_trace(env, policies[best], sd)
        ss.demo = dict(level=LEVEL, best=best, seed=sd, ranking=ranking,
                       bad=dict(trace=tb, outcome=ib["outcome"], max_influx=ib["max_influx"]),
                       good=dict(trace=tg, outcome=ig["outcome"], max_influx=ig["max_influx"]))
        # hand the good run to step 2 so the full story is one scroll away
        ss.trace = dict(trace=tg, outcome=ig["outcome"], max_influx=ig["max_influx"], pid=best, level=LEVEL,
                        seed=sd, alarm=baselines.KICK_THRESHOLD)
        ss.watch_policy = best
        ss.watch_seed = sd

    if "demo" in ss:
        dm = ss.demo
        bad, good = dm["bad"], dm["good"]
        ymax = max(bad["max_influx"], good["max_influx"], W.BLOWOUT_BBL) * 1.12
        xmax = max(len(bad["trace"]), len(good["trace"])) + 3
        if dm["level"] != LEVEL:
            st.caption(f"Showing the demo from scenario {dm['level']}. Press the button again to run it for "
                       f"scenario {LEVEL}.")
        L, R = st.columns(2, gap="large")
        for col, run, title, pid in ((L, bad, "No response", "do_nothing"),
                                     (R, good, "Best method", dm["best"])):
            with col:
                H(f'<div style="display:flex;gap:8px;align-items:center;margin:4px 0 8px">'
                  f'<span class="kc-pill kc-{"bad" if pid == "do_nothing" else "accent"}">{esc(title)}</span>'
                  f'<b>{esc(UT.policy_label(pid, True))}</b></div>')
                outcome_banner(run["outcome"], f"Well #{dm['seed']} · ended at step {len(run['trace'])}", LANG)
                metric_grid([
                    metric_card("drop", T("m_fluid"), f"{run['max_influx']:.1f} bbl", "blowout at 50 bbl",
                                "good" if run["max_influx"] < 5 else "warn" if run["max_influx"] < 20 else "bad"),
                    metric_card("lock", T("m_stuck"), f"{int(run['trace']['stuck'].sum())} steps", "drilling paused",
                                "neutral"),
                ], RTL)
                show_fig(UC.mini_influx_figure(run["trace"], PAL, "Unwanted fluid inside the well",
                                               run["outcome"], ymax, xmax))
        callout(US.demo_conclusion(bad, good, dm["best"]), "spark")
        rk = ", ".join(f"{UT.policy_label(p, True)} {s:.0%}" for p, s, _ in dm["ranking"])
        st.caption(f"Best method = highest share of safe wells over {DEMO_RANK_WELLS} test wells in this scenario "
                   f"({rk}); ties go to the method that lets in less fluid. The full step-by-step story of the "
                   "best run is now in step 2 below.")

# ------------------------------------------------------------------ step 1: scenario
step_header(1, T("step1"), "Each scenario is a different kind of trouble. Everything below uses the one you pick.", RTL)
st.radio("Scenario", [1, 2, 3], key="level", horizontal=True,
         format_func=lambda lv: f"{lv} · {T(f'lvl{lv}')}",
         captions=["Prevention", "Detect and respond", "Hardest case"],
         help="Scenario 1: pressure rises slowly (prevention). Scenario 2: sudden high pressure (kick). "
              "Scenario 3: sudden high pressure and the pipe often gets stuck (combined).")
info = UT.LEVELS[LEVEL]
ai_note = (f'<span class="kc-pill kc-good">Trained AI available ({len(AI_PIDS)})</span>' if AI_PIDS else
           '<span class="kc-pill kc-warn">No trained AI yet for this scenario: train one in step 4</span>')
H(f'<div class="kc-card kc-scn"><div class="kc-ic kc-accent">{UC.icon("flask", 21)}</div><div>'
  f'<div style="font-weight:700;font-size:1.05rem">{esc(info["name"])}</div>'
  f'<div class="kc-muted" style="font-size:.92rem;margin:2px 0 8px">{esc(info["desc"])}</div>'
  f'<div class="kc-chips">{ai_note}<span class="kc-pill kc-neutral">{esc(info["tech"])}</span></div></div></div>')

st.write("")
tab_watch, tab_compare, tab_train, tab_help = st.tabs(
    [f"2 · {T('step2')}", f"3 · {T('step3')}", f"4 · {T('step4')}", f"? · {T('help_tab')}"])

# ------------------------------------------------------------------ step 2: watch one well
with tab_watch:
    step_header(2, T("step2"), "Drill one well with one method and see exactly what happens.", RTL)
    default_pid = AI_PIDS[0] if AI_PIDS else "drillers"
    if ss.get("watch_policy") not in PIDS:
        ss.watch_policy = default_pid

    def _random_well():
        ss.watch_seed = random.randint(0, 9_999)

    c1, c2, c3, c4 = st.columns([2.6, 1.1, 0.9, 1.3], vertical_alignment="bottom")
    pid = c1.selectbox("Method", PIDS, key="watch_policy", format_func=UT.policy_label,
                       help="Who makes the decisions in this well: nobody, a textbook rule, or a trained AI.")
    c2.number_input("Well number", min_value=0, max_value=1_000_000, step=1, key="watch_seed",
                    help="Each number is a different random well. The same number always gives the same well, "
                         "so you can try several methods on exactly the same well.")
    c3.button("Random", key="watch_random", on_click=_random_well, icon=":material/casino:", width="stretch",
              help="Pick a random well number.")
    run_clicked = c4.button(T("run_episode"), type="primary", key="watch_run", icon=":material/play_arrow:",
                            width="stretch", help="Simulate this well from start to finish.")
    st.caption(UT.policy_desc(pid))

    if run_clicked:
        with st.spinner("Drilling the virtual well step by step…"):
            trace, end = run_trace(WellControlEnv(level=LEVEL), policies[pid], int(ss.watch_seed))
        ss.trace = dict(trace=trace, outcome=end["outcome"], max_influx=end["max_influx"], pid=pid, level=LEVEL,
                        seed=int(ss.watch_seed), alarm=baselines.KICK_THRESHOLD)

    if "trace" in ss:
        d = ss.trace
        tr, out = d["trace"], d["outcome"]
        events = US.find_events(tr, out)
        if d["level"] != LEVEL:
            st.caption(f"This run is from scenario {d['level']}. Press **{T('run_episode')}** to run scenario {LEVEL}.")
        outcome_banner(out, f"{UT.policy_label(d['pid'])} · well #{d['seed']} · scenario {d['level']}: "
                            f"{UT.LEVELS[d['level']]['name']}", LANG)
        mi = d["max_influx"]
        stuck_n = int(tr["stuck"].sum())
        cards = [
            metric_card(UT.OUTCOMES[out]["icon"], T("m_result"), UT.OUTCOMES[out]["short"],
                        UT.OUTCOMES[out]["tech"] if EXPERT else "how the well ended", UT.OUTCOMES[out]["status"]),
            metric_card("clock", T("m_time"), f"{len(tr)} steps", "out of 300 at most", "accent"),
            metric_card("drop", T("m_fluid"), f"{mi:.1f} bbl", f"alarm at {d['alarm']:g}, blowout at {W.BLOWOUT_BBL:.0f}",
                        "good" if mi < d["alarm"] * 2 else "warn" if mi < 20 else "bad"),
            metric_card("lock", T("m_stuck"), f"{stuck_n} steps", "drilling paused while stuck",
                        "neutral" if stuck_n == 0 else "warn"),
            metric_card("depth", T("m_depth"), f"{min(tr['depth'].iloc[-1], 1):.0%}", "of the target depth",
                        "good" if out == "success" else "neutral"),
        ]
        if EXPERT:
            cards.append(metric_card("score", "Score (return)", f"{tr['reward'].sum():.1f}",
                                     "total reward used for training", "accent"))
        metric_grid(cards, RTL)

        show_fig(UC.episode_figure(tr, events, PAL, d["alarm"], UT.ACTION_PLAIN, EXPERT))
        items = "".join(
            f'<li class="kc-{e["kind"]}"><span class="kc-tl-n">{e["n"]}</span>'
            f'<div><div class="kc-tl-step">Step {e["step"]}</div>{esc(e["text"])}</div></li>' for e in events)
        H(f'<div class="kc-card"><div class="kc-tl-title">{esc(T("timeline"))}</div><ol class="kc-tl">{items}</ol>'
          '<div class="kc-tl-foot">The numbers match the “Key moments” markers above the chart. The rock pressure '
          'is shown for explanation only: the methods never see it.</div></div>')

        with st.expander("Step-by-step data", icon=":material/table_chart:"):
            if EXPERT:
                st.dataframe(tr.round(3), width="stretch", hide_index=True)
            else:
                simple = tr[["step", "action_plain", "influx", "shut_in", "stuck"]].rename(columns={
                    "step": "Step", "action_plain": "What it did", "influx": "Unwanted fluid (bbl)",
                    "shut_in": "Well closed", "stuck": "Pipe stuck"}).round(2)
                st.dataframe(simple, width="stretch", hide_index=True)
                st.caption("Turn on Expert mode to see every column (pressures, mud weight, reward…).")
            st.download_button("Download this run (CSV)", tr.to_csv(index=False), "episode.csv", "text/csv",
                               key="dl_episode", icon=":material/download:")
    else:
        empty_state("play", "No well simulated yet",
                    f"Press “{T('run_episode')}” to watch one well being drilled, or run the quick demo above. "
                    "Tip: try “Do nothing” first, then a textbook method on the same well number.")

# ------------------------------------------------------------------ step 3: compare
with tab_compare:
    step_header(3, T("step3"), "Run several methods on exactly the same set of wells and see which is safest.", RTL)
    chosen = st.multiselect("Methods to compare", PIDS, default=PIDS, key=f"cmp_methods_{LEVEL}",
                            format_func=lambda p: UT.policy_label(p, True),
                            help="Every chosen method drills the same wells, so the comparison is fair.")
    if EXPERT:
        n_eps = st.slider("Number of test wells per method", 20, 500, 100, 20, key="cmp_n_expert",
                          help="More wells give more reliable numbers but take longer.")
    else:
        n_eps = st.radio("How many test wells", [50, 100, 200], index=1, horizontal=True, key="cmp_n_simple",
                         format_func=lambda n: {50: "Quick · 50 wells", 100: "Standard · 100 wells",
                                                200: "Thorough · 200 wells"}[n],
                         help="More wells give more reliable numbers but take longer (about 1 second per 100 "
                              "wells for the textbook methods, more for the AI).")
    cmp_clicked = st.button(T("run_compare"), type="primary", key="cmp_run", icon=":material/leaderboard:",
                            disabled=not chosen, help="Test every chosen method on the same wells.")
    if not chosen:
        st.warning("Pick at least one method above to run a comparison.", icon=":material/info:")

    if cmp_clicked and chosen:
        env = WellControlEnv(level=LEVEL)
        seeds = [COMPARE_SEED0 + i for i in range(int(n_eps))]
        total, done, rows = len(chosen) * len(seeds), 0, []
        bar = st.progress(0.0, text="Getting the wells ready…")
        for k, name in enumerate(chosen):
            res = []
            for j, sd in enumerate(seeds, 1):
                res.append(run_episode(env, policies[name], sd))
                done += 1
                if j % 10 == 0 or j == len(seeds):
                    bar.progress(done / total, text=f"Testing {UT.policy_label(name, True)} on well {j} of "
                                                    f"{len(seeds)} (method {k + 1} of {len(chosen)})…")
            rows.append({"pid": name, "policy": UT.policy_label(name), **summarize(res)})
        bar.empty()
        ss.cmp = dict(df=pd.DataFrame(rows), level=LEVEL, n=int(n_eps))

    if "cmp" in ss:
        c = ss.cmp
        df = c["df"]
        st.markdown(f"#### Results · scenario {c['level']}: {UT.LEVELS[c['level']]['name']}")
        st.caption(f"{c['n']} test wells per method, the same wells for every method.")
        if c["level"] != LEVEL:
            st.caption(f"These results are from scenario {c['level']}. Run the comparison again for scenario {LEVEL}.")
        callout(f"{T('takeaway')}: " + US.takeaway(df, c["n"]), "trophy")
        show_fig(UC.comparison_figure(df, PAL, {p: UT.policy_label(p, True) for p in df["pid"]}))

        table = pd.DataFrame({
            "Method": df["policy"],
            "Target reached": df["success"] * 100, "Blowout": df["blowout"] * 100,
            "Rock cracked": df["fracture"] * 100, "Out of time": df["timeout"] * 100,
            "Worst fluid (bbl, avg)": df["max_influx"],
        })
        pct = st.column_config.NumberColumn(format="%.0f%%")
        cfg = {"Target reached": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100,
                                                                 help="Share of wells that reached the target safely"),
               "Blowout": pct, "Rock cracked": pct, "Out of time": pct,
               "Worst fluid (bbl, avg)": st.column_config.NumberColumn(format="%.1f",
                                                                        help="Largest amount of unwanted fluid "
                                                                             "in the well, averaged over wells")}
        if EXPERT:
            table["Steps (avg)"] = df["steps"]
            table["Pipe stuck, steps (avg)"] = df["stuck_steps"]
            table["Score mean"] = df["return_mean"]
            table["Score sd"] = df["return_sd"]
            for k in ("Steps (avg)", "Pipe stuck, steps (avg)", "Score mean", "Score sd"):
                cfg[k] = st.column_config.NumberColumn(format="%.1f")
        st.dataframe(table, width="stretch", hide_index=True, column_config=cfg)
        st.download_button("Download results (CSV)", df.drop(columns=["pid"]).to_csv(index=False), "results.csv",
                           "text/csv", key="dl_results", icon=":material/download:")
        if any(p.startswith("ppo_") for p in df["pid"]):
            st.caption("Each AI row is one training run (one seed). Train several seeds in step 4 before drawing "
                       "firm conclusions.")
    else:
        empty_state("trophy", "No comparison yet",
                    f"Press “{T('run_compare')}”. All methods are tested on the same wells and you get a one-line "
                    "summary of which was safest and which was fastest.")

# ------------------------------------------------------------------ step 4: train
with tab_train:
    step_header(4, T("step4"), f"Teach a new AI agent for scenario {LEVEL}: {UT.LEVELS[LEVEL]['name']}.", RTL)
    metric_grid([
        metric_card("play", "1 · It tries", "Thousands of wells", "starts knowing nothing, acts at random", "accent"),
        metric_card("score", "2 · It gets points", "Progress = +", "fluid entering, cracks, stuck pipe = −", "accent"),
        metric_card("brain", "3 · It improves", "Learns what pays off", "PPO adjusts its choices step by step", "accent"),
    ], RTL)

    used = {int(os.path.basename(p)[len(f"ppo_level{LEVEL}_seed"):-4])
            for p in model_paths(LEVEL) if os.path.basename(p)[len(f"ppo_level{LEVEL}_seed"):-4].isdigit()}
    next_seed = next(i for i in range(10_000) if i not in used)

    seed_list, seed_error, seed_note = [next_seed], None, ""
    if EXPERT:
        t1, t2 = st.columns(2)
        steps = t1.number_input("Training steps", 20_000, 2_000_000, 200_000, 20_000, key="train_steps",
                                help="How many simulated steps the AI practises. More steps usually means a "
                                     "better agent but a longer wait (about 40 s per 200,000 steps per seed).")
        seeds_txt = t2.text_input("Seeds (comma separated)", str(next_seed), key="train_seeds",
                                  help="Each seed is an independent training run, like a different student. "
                                       "Several seeds show how reliable the result is. Example: 0, 1, 2")
        tokens = [t.strip() for t in seeds_txt.replace(";", ",").split(",") if t.strip()]
        if not tokens:
            seed_error = "Please type at least one seed, for example 0 or 0, 1, 2."
        elif any(not t.isdigit() for t in tokens):
            badtok = next(t for t in tokens if not t.isdigit())
            seed_error = (f"“{badtok}” is not a whole number of 0 or more. Use whole numbers separated by commas, "
                          "for example 0, 1, 2.")
        else:
            vals = list(dict.fromkeys(int(t) for t in tokens))
            if any(v > 2**31 - 1 for v in vals):
                seed_error = "That seed is too large. Please use numbers below 2,147,483,647."
            elif len(vals) > 10:
                seed_error = "That is a lot of runs at once. Please train at most 10 seeds at a time."
            else:
                seed_list = vals
                if len(vals) < len(tokens):
                    seed_note = "Repeated seeds are only trained once."
                overwrite = [v for v in vals if v in used]
                if overwrite:
                    seed_note += (" " if seed_note else "") + (
                        f"Seed {', '.join(map(str, overwrite))} already exists for this scenario and will be replaced.")
        if seed_error:
            st.error(seed_error, icon=":material/error:")
        elif seed_note:
            st.info(seed_note, icon=":material/info:")
    else:
        length = st.radio("Training length", list(TRAIN_LENGTHS), index=1, horizontal=True, key="train_len",
                          format_func=lambda k: {"Quick": "Quick · about 20 s", "Standard": "Standard · about 40 s",
                                                 "Thorough": "Thorough · about 2 min"}[k],
                          help="Longer training usually gives a better agent. Times are for a normal laptop.")
        steps = TRAIN_LENGTHS[length]
        st.caption(f"The new agent will be saved as AI agent #{next_seed} and appears in every method list.")

    train_clicked = st.button(T("train_btn"), type="primary", key="train_run", icon=":material/model_training:",
                              disabled=seed_error is not None,
                              help="The page stays busy while training. Keep this tab open.")
    if train_clicked and not seed_error:
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import BaseCallback
        from stable_baselines3.common.env_util import make_vec_env

        class _Progress(BaseCallback):
            def __init__(self, report):
                super().__init__()
                self.report = report

            def _on_step(self):
                return True

            def _on_rollout_end(self):
                self.report(self.num_timesteps)

        os.makedirs(MODEL_DIR, exist_ok=True)
        bar = st.progress(0.0, text="Preparing the training wells…")
        saved = []
        for k, sd in enumerate(seed_list):
            def report(t, k=k, sd=sd):
                f = min(t / steps, 1.0)
                bar.progress((k + f) / len(seed_list),
                             text=f"Training AI agent #{sd} ({k + 1} of {len(seed_list)}): {f:.0%} · "
                                  f"{t:,} practice steps so far")
            lvl = LEVEL
            venv = make_vec_env(lambda: WellControlEnv(level=lvl), n_envs=8, seed=sd)
            model = PPO("MlpPolicy", venv, n_steps=256, batch_size=256, learning_rate=3e-4,
                        gamma=0.99, ent_coef=0.01, seed=sd, device="cpu", verbose=0)
            model.learn(total_timesteps=int(steps), callback=_Progress(report))
            model.save(os.path.join(MODEL_DIR, f"ppo_level{lvl}_seed{sd}"))
            saved.append(f"AI agent #{sd} (models/ppo_level{lvl}_seed{sd}.zip)")
        bar.progress(1.0, text="Training finished")
        load_model.clear()
        rank_methods.clear()
        ss.train_msg = "Saved " + ", ".join(saved) + ". It now appears in steps 2 and 3."
        st.rerun()

    if ss.get("train_msg"):
        st.success(ss.pop("train_msg"), icon=":material/check_circle:")

    st.markdown("**Saved AI agents**")
    chips = []
    for lv in (1, 2, 3):
        for p in model_paths(lv):
            sd = os.path.basename(p)[len(f"ppo_level{lv}_seed"):-4]
            chips.append(f'<span class="kc-pill kc-{"accent" if lv == LEVEL else "neutral"}">'
                         f'Scenario {lv} · AI agent #{esc(sd)}</span>')
    if chips:
        H(f'<div class="kc-chips">{"".join(chips)}</div>')
    else:
        st.caption("None yet. Train one above.")
    if EXPERT:
        st.caption("Same settings as train.py: PPO, MlpPolicy, 8 parallel wells, n_steps 256, batch 256, "
                   "learning rate 3e-4, gamma 0.99, entropy 0.01, CPU. The agent trains with the current "
                   "simulator settings.")

# ------------------------------------------------------------------ help
with tab_help:
    st.markdown("### How to use this app in one minute")
    st.markdown(
        "1. **Press “Run the quick demo”** at the top. You see the same well with no response and with the best "
        "method, plus a one-line conclusion.\n"
        "2. **Pick a scenario** (step 1). Scenario 3 is the hardest.\n"
        "3. **Watch it** (step 2): choose a method and a well number, press run, and read the story next to the "
        "chart.\n"
        "4. **Compare methods** (step 3): every method drills the same wells; read the takeaway sentence.\n"
        "5. **Train your own AI** (step 4), then compare it with the others.\n\n"
        "Turn on **Expert mode** in the sidebar to change the simulator settings and see every technical detail.")

    st.markdown("### How a well can end")
    metric_grid([metric_card(o["icon"], UT.tr("out_" + k), o["short"], o["tech"], o["status"])
                 for k, o in UT.OUTCOMES.items()])

    st.markdown("### What a method can do at each step")
    st.dataframe(pd.DataFrame(UT.ACTION_HELP, columns=["Action", "Technical name", "What it means"]),
                 width="stretch", hide_index=True)

    st.markdown("### What a method can see")
    st.markdown(
        "Only noisy surface gauges, like a real crew: the difference between fluid flowing out and in, the extra "
        "fluid in the tanks (pit gain), how fast the drill is cutting (a sudden speed-up can mean high pressure "
        "ahead), the weight of the drilling fluid, the depth, whether the pipe is stuck or the well is closed, the "
        "pressure on the closed well, and the margin to the crack limit. **No method sees the rock's pressure "
        "directly.**")

    st.markdown("### Good experiments for the discussion")
    st.markdown(
        "- Scenario 3: *Do nothing* vs *Method B (Wait-and-Weight)* vs the *AI agent* in step 3.\n"
        "- Expert mode: make the gauges noisier and lower the rock strength, then compare again.\n"
        "- Expert mode: set “chance the pipe sticks when a kick starts” to 0 and then to 1 and see how the "
        "results change.")

    with st.expander(f"Glossary ({len(UT.GLOSSARY)} terms)", icon=":material/menu_book:"):
        glossary(EXPERT)

    st.markdown("### Limits")
    st.markdown(
        "Toy physics with placeholder numbers, still to be validated with a mentor. Simulation only: this is a "
        "decision-support study and never controls a real rig. AI results come from few training runs.")

# ------------------------------------------------------------------ footer
H('<div class="kc-footer">'
  '<div><b>How it works:</b> a simple simulator drills a virtual well; at every step a method reads noisy gauges '
  'and chooses an action, and we count how often each method reaches the target safely.</div>'
  f'<div><b>{esc(T("footer_title"))}:</b> simulation only · toy physics with placeholder numbers to be validated '
  'with a mentor · decision support, it never controls a real rig · AI results come from few training seeds.</div>'
  '</div>')
