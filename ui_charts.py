"""
Visual building blocks for the UI: colour palettes (light / dark), inline SVG icons, the
"explain it simply" illustration, and all matplotlib charts with one consistent style.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

import well_env as W  # noqa: E402

# ------------------------------------------------------------------ palettes
# One accent (teal), a navy/slate base, and green / amber / red reserved for status.
PALETTES = {
    "light": dict(bg="#FFFFFF", fg="#0F172A", muted="#64748B", grid="#E8EDF3", accent="#0F766E",
                  accent_soft="#CCFBF1", ink="#1E3A5F", good="#15803D", warn="#B45309", bad="#B91C1C",
                  neutral="#94A3B8", card="#FFFFFF", border="#E2E8F0"),
    "dark": dict(bg="#161C29", fg="#E5E7EB", muted="#94A3B8", grid="#263042", accent="#2DD4BF",
                 accent_soft="#134E4A", ink="#A5B4CB", good="#4ADE80", warn="#FBBF24", bad="#F87171",
                 neutral="#64748B", card="#161C29", border="#263042"),
}
STATUS_COLOR = {"good": "good", "bad": "bad", "warn": "warn", "neutral": "neutral", "info": "ink", "accent": "accent"}
OUTCOME_COLOR = {"success": "good", "blowout": "bad", "fracture": "warn", "timeout": "neutral"}
FONT = ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"]


def _style(pal):
    return {
        "font.family": "sans-serif", "font.sans-serif": FONT, "font.size": 10,
        "figure.facecolor": pal["bg"], "axes.facecolor": pal["bg"], "savefig.facecolor": pal["bg"],
        "axes.edgecolor": pal["grid"], "axes.labelcolor": pal["muted"], "axes.titlecolor": pal["fg"],
        "axes.titlesize": 11.5, "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.titlepad": 10,
        "axes.labelsize": 9.5, "axes.grid": True, "grid.color": pal["grid"], "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "xtick.color": pal["muted"], "ytick.color": pal["muted"], "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False, "axes.axisbelow": True,
    }


# ------------------------------------------------------------------ icons (simple hand-drawn line icons)
_ICON_PATHS = {
    "check": '<circle cx="12" cy="12" r="9"/><path d="M8 12.5l2.6 2.6L16 9.5"/>',
    "flame": '<path d="M12 3c1 3.5 5 5.5 5 10a5 5 0 0 1-10 0c0-2.2 1-3.6 2.2-4.8.3 1.6 1 2.6 2 3C11 9 11 6 12 3z"/>',
    "crack": '<path d="M12 3l9 16H3z"/><path d="M12 9v4.5"/><circle cx="12" cy="16.5" r=".6" fill="currentColor"/>',
    "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    "drop": '<path d="M12 3s-6.5 7.2-6.5 11.5a6.5 6.5 0 0 0 13 0C18.5 10.2 12 3 12 3z"/>',
    "steps": '<path d="M3 12h4l2.5-6 5 12 2.5-6h4"/>',
    "lock": '<rect x="5" y="11" width="14" height="9" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/>',
    "depth": '<path d="M12 4v15"/><path d="M6.5 13.5L12 19l5.5-5.5"/><path d="M5 4h14"/>',
    "trophy": '<path d="M8 4h8v5a4 4 0 0 1-8 0z"/><path d="M8 6H5v1a3 3 0 0 0 3 3M16 6h3v1a3 3 0 0 1-3 3"/>'
              '<path d="M12 13v4M9 20h6"/>',
    "shield": '<path d="M12 3l7 3v5c0 4.5-3 8-7 10-4-2-7-5.5-7-10V6z"/><path d="M9 12l2 2 4-4"/>',
    "spark": '<path d="M12 3v4M12 17v4M3 12h4M17 12h4M6 6l2.5 2.5M15.5 15.5L18 18M6 18l2.5-2.5M15.5 8.5L18 6"/>',
    "play": '<circle cx="12" cy="12" r="9"/><path d="M10 8.5v7l6-3.5z"/>',
    "brain": '<path d="M9 4a3 3 0 0 0-3 3 3 3 0 0 0-2 5 3 3 0 0 0 2 5 3 3 0 0 0 3 3V4z"/>'
             '<path d="M15 4a3 3 0 0 1 3 3 3 3 0 0 1 2 5 3 3 0 0 1-2 5 3 3 0 0 1-3 3V4z"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v6"/><circle cx="12" cy="7.8" r=".6" fill="currentColor"/>',
    "flask": '<path d="M9 3h6M10 3v6l-5 9a2 2 0 0 0 1.8 3h10.4a2 2 0 0 0 1.8-3l-5-9V3"/><path d="M7.5 15h9"/>',
    "score": '<path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/>',
}


def icon(name, size=20, stroke=1.9):
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="{stroke}" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            f'{_ICON_PATHS[name]}</svg>')


# ------------------------------------------------------------------ "explain it simply" illustration
ROCK, ROCK_D, ROCK_FLUID = "#B08968", "#8C6A4F", "#E07A1F"     # rock browns + orange for rock fluid
MUD, MUD_D, PIPE = "#5EC8BF", "#0F766E", "#475569"


def _arrow(x1, y, x2, color, w):
    """Horizontal arrow from x1 to x2 at height y (SVG)."""
    d = 1 if x2 > x1 else -1
    head = 3.2 + w * 1.4
    return (f'<line x1="{x1}" y1="{y}" x2="{x2 - d * head * 0.8}" y2="{y}" stroke="{color}" stroke-width="{w}" '
            f'stroke-linecap="round"/><polygon points="{x2},{y} {x2 - d * head},{y - head * 0.75} '
            f'{x2 - d * head},{y + head * 0.75}" fill="{color}"/>')


def _scene(kind):
    """One 200x150 scene: rock on both sides, the well in the middle."""
    s = ['<svg viewBox="0 0 200 150" width="100%" role="img" xmlns="http://www.w3.org/2000/svg">']
    # rock layers
    for x0 in (0, 124):
        s.append(f'<rect x="{x0}" y="0" width="76" height="150" fill="{ROCK}"/>')
        for k in range(5):
            y = 18 + k * 28
            s.append(f'<path d="M{x0} {y} q19 -6 38 0 t38 0" stroke="{ROCK_D}" stroke-width="1.4" fill="none" opacity=".55"/>')
    # well
    fill = {"push": "#EEF2F7", "balance": MUD, "weak": "#BFE9E4", "strong": MUD_D}[kind]
    s.append(f'<rect x="76" y="0" width="48" height="150" fill="{fill}"/>')
    pipe_x = 116 if kind == "strong" else 96
    s.append(f'<rect x="{pipe_x}" y="0" width="8" height="128" fill="{PIPE}" rx="1.5"/>')
    s.append(f'<polygon points="{pipe_x - 2},128 {pipe_x + 10},128 {pipe_x + 4},138" fill="{PIPE}"/>')

    rock_w = {"push": 3.2, "balance": 3.2, "weak": 4.6, "strong": 2.0}[kind]
    mud_w = {"push": 0, "balance": 3.2, "weak": 1.6, "strong": 4.6}[kind]
    for y in (40, 78, 112):
        s.append(_arrow(30, y, 72, ROCK_FLUID, rock_w))
        s.append(_arrow(170, y, 128, ROCK_FLUID, rock_w))
        if mud_w:
            yy = y + 11
            s.append(_arrow(82, yy, 56 if kind == "strong" else 64, "#0B5D57" if kind != "strong" else "#E6FFFB", mud_w))
            s.append(_arrow(118, yy, 144 if kind == "strong" else 136, "#0B5D57" if kind != "strong" else "#E6FFFB", mud_w))
    if kind == "weak":   # bubbles of rock fluid rising in the well
        for (cx, cy, r) in ((84, 120, 4), (89, 96, 3.2), (84, 70, 4.4), (90, 44, 3), (85, 20, 3.8), (88, 132, 2.6)):
            s.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{ROCK_FLUID}" stroke="#fff" stroke-width=".8"/>')
        s.append('<path d="M86 14 l0 -10 M82 8 l4 -5 4 5" stroke="#B91C1C" stroke-width="2.2" fill="none" stroke-linecap="round"/>')
    if kind == "strong":  # cracks in the rock + pipe pressed against the wall
        for path in ("M60 20 l-10 12 8 6 -12 14 6 4 -10 12", "M140 70 l12 10 -8 6 14 12 -6 6 12 10"):
            s.append(f'<path d="{path}" stroke="#B91C1C" stroke-width="2.4" fill="none" stroke-linejoin="round"/>')
        s.append('<g transform="translate(97,58)"><rect x="0" y="6" width="14" height="11" rx="2" fill="#B45309"/>'
                 '<path d="M3 6 V3.5 a4 4 0 0 1 8 0 V6" stroke="#B45309" stroke-width="2" fill="none"/></g>')
    s.append("</svg>")
    return "".join(s)


def explain_cards_html(steps, rtl=False):
    """steps: list of 4 (title, caption). Returns responsive HTML (cards wrap on narrow screens)."""
    kinds = ["push", "balance", "weak", "strong"]
    tags = [("", ""), ("Balanced = safe", "good"), ("Kick", "bad"), ("Cracks / stuck pipe", "warn")]
    cards = []
    for n, ((title, cap), kind, (tag, tcol)) in enumerate(zip(steps, kinds, tags), 1):
        tag_html = f'<span class="kc-pill kc-{tcol}">{tag}</span>' if tag else ""
        cards.append(f'<div class="kc-explain"><div class="kc-explain-art">{_scene(kind)}</div>'
                     f'<div class="kc-explain-body"><div class="kc-explain-head"><span class="kc-num">{n}</span>'
                     f'<b>{title}</b></div><p>{cap}</p>{tag_html}</div></div>')
    return f'<div class="kc-explain-grid" dir="{"rtl" if rtl else "ltr"}">{"".join(cards)}</div>'


# ------------------------------------------------------------------ helpers
def _runs(mask):
    """(start, end) index pairs of consecutive True values."""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return []
    edges = np.diff(np.concatenate([[0], m.astype(int), [0]]))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1))


def _direct_labels(ax, x, items, pal, min_gap_frac=0.075):
    """Place series labels at the right end of their lines, nudged apart so they never overlap."""
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * min_gap_frac
    items = sorted(items, key=lambda it: it[1])
    ys = []
    for _, y, _ in items:
        y = max(y, ys[-1] + gap) if ys else y
        ys.append(y)
    for (text, _, color), y in zip(items, ys):
        ax.annotate(text, xy=(x, y), xytext=(8, 0), textcoords="offset points", va="center", ha="left",
                    color=color, fontsize=9, fontweight="semibold", annotation_clip=False)


def _event_markers(strip, axes, events, pal, levels=4):
    """Numbered circles in their own 'Key moments' strip (stacked so they never overlap)
    + faint vertical guide lines through the chart panels."""
    strip.set_ylim(levels - 0.4, -0.6)
    strip.set_yticks([])
    strip.grid(False)
    strip.spines["bottom"].set_visible(False)
    strip.tick_params(axis="x", labelbottom=False)
    strip.text(-0.01, 0.5, "Key moments", transform=strip.transAxes, ha="right", va="center",
               fontsize=9, fontweight="semibold", color=pal["muted"])
    if not events:
        return
    x0, x1 = strip.get_xlim()
    min_dx = (x1 - x0) * 0.024
    last = [-1e9] * levels
    for e in events:
        col = pal[STATUS_COLOR.get(e["kind"], "ink")]
        free = [k for k in range(levels) if e["step"] - last[k] >= min_dx]
        lv = free[0] if free else int(np.argmin(last))
        last[lv] = e["step"]
        for a in axes:
            a.axvline(e["step"], color=col, lw=0.9, ls=(0, (3, 3)), alpha=0.5, zorder=1)
        strip.plot([e["step"], e["step"]], [lv, levels - 0.4], color=col, lw=0.8, alpha=0.5)
        strip.annotate(str(e["n"]), xy=(e["step"], lv), ha="center", va="center", fontsize=8, fontweight="bold",
                       color="white", annotation_clip=False, bbox=dict(boxstyle="circle,pad=0.28", fc=col, ec="none"))


# ------------------------------------------------------------------ episode chart
ACTION_ROWS = ["CONTINUE", "MW_UP", "MW_DOWN", "SHUT_IN", "CIRCULATE", "WORK_PIPE"]


def episode_figure(tr, events, pal, alarm, plain_actions, expert=False):
    with plt.rc_context(_style(pal)):
        fig, axs = plt.subplots(4, 1, figsize=(11, 9.4), sharex=True,
                                gridspec_kw={"height_ratios": [0.95, 3, 2, 1.7], "hspace": 0.36})
        strip, ax = axs[0], axs[1:]
        x = tr["step"].to_numpy()
        n = int(x[-1]) if len(x) else 1
        xr = (0, max(n, 10) * 1.0)

        # 1 pressures
        a = ax[0]
        a.fill_between(x, tr["pore"], tr["frac"], color=pal["good"], alpha=0.10, lw=0)
        a.plot(x, tr["frac"], color=pal["bad"], lw=2, ls=(0, (5, 2)))
        a.plot(x, tr["pore"], color=pal["ink"], lw=2)
        a.plot(x, tr["bhp"], color=pal["accent"], lw=2.6)
        a.set_xlim(*xr)
        lo = min(tr["pore"].min(), tr["bhp"].min()) - 0.25
        hi = max(tr["frac"].max(), tr["bhp"].max()) + 0.25
        a.set_ylim(lo, hi)
        a.set_title("Pressures in the well")
        a.set_ylabel("Pressure (ppg equivalent)")
        _direct_labels(a, x[-1], [
            ("Crack limit" + (" · frac. gradient" if expert else ""), tr["frac"].iloc[-1], pal["bad"]),
            ("Rock push" + (" · pore pressure" if expert else ""), tr["pore"].iloc[-1], pal["ink"]),
            ("Fluid push-back" + (" · MW+ECD" if expert else ""), tr["bhp"].iloc[-1], pal["accent"]),
        ], pal)
        mid = len(x) // 6
        a.text(x[mid] if len(x) else 0, (tr["pore"].iloc[mid] + tr["frac"].iloc[mid]) / 2 if len(x) else 0,
               "Safe zone", color=pal["good"], fontsize=9, fontweight="semibold", va="center", alpha=0.9)

        # 2 influx
        b = ax[1]
        b.fill_between(x, 0, tr["influx"], color=pal["accent"], alpha=0.16, lw=0)
        b.plot(x, tr["influx"], color=pal["accent"], lw=2.4)
        items = [("Unwanted fluid" + (" · true influx" if expert else ""), tr["influx"].iloc[-1], pal["accent"])]
        if expert:
            b.plot(x, tr["pit_gain"], color=pal["muted"], lw=0.8, alpha=0.75)
            items.append(("Gauge · pit gain (noisy)", tr["pit_gain"].iloc[-1], pal["muted"]))
        b.axhline(alarm, color=pal["warn"], lw=1.2, ls=(0, (2, 2)))
        b.annotate(f"Alarm level ({alarm:g} bbl)", xy=(0.005, alarm), xycoords=("axes fraction", "data"),
                   xytext=(0, 4), textcoords="offset points", color=pal["warn"], fontsize=8.5, fontweight="semibold")
        top = max(tr["influx"].max(), tr["pit_gain"].max() if expert else 0, alarm) * 1.18 + 0.5
        if tr["influx"].max() > 0.4 * W.BLOWOUT_BBL:
            b.axhline(W.BLOWOUT_BBL, color=pal["bad"], lw=1.2, ls=(0, (5, 2)))
            b.annotate(f"Blowout limit ({W.BLOWOUT_BBL:.0f} bbl)", xy=(0.005, W.BLOWOUT_BBL),
                       xycoords=("axes fraction", "data"), xytext=(0, 4), textcoords="offset points",
                       color=pal["bad"], fontsize=8.5, fontweight="semibold")
            top = max(top, W.BLOWOUT_BBL * 1.15)
        b.set_ylim(min(0, tr["pit_gain"].min() if expert else 0) - 0.3, top)
        b.set_title("Unwanted fluid inside the well")
        b.set_ylabel("Volume (barrels)")
        _direct_labels(b, x[-1], items, pal, 0.12)

        # 3 actions + states
        c = ax[2]
        acts = tr["action"].to_numpy()
        used = [r for r in ACTION_ROWS if (acts == r).any()]
        rows = used + [r for r in ("Pipe stuck", "Well closed") if tr[{"Pipe stuck": "stuck", "Well closed": "shut_in"}[r]].any()]
        colors = {"CONTINUE": pal["neutral"], "MW_UP": pal["accent"], "MW_DOWN": pal["accent"], "SHUT_IN": pal["ink"],
                  "CIRCULATE": pal["accent"], "WORK_PIPE": pal["warn"], "Pipe stuck": pal["warn"], "Well closed": pal["ink"]}
        for k, r in enumerate(rows):
            mask = (acts == r) if r in ACTION_ROWS else tr[{"Pipe stuck": "stuck", "Well closed": "shut_in"}[r]].to_numpy()
            for s0, s1 in _runs(mask):
                c.broken_barh([(x[s0] - 0.5, x[s1] - x[s0] + 1)], (k - 0.34, 0.68), color=colors[r],
                              alpha=0.9 if r in ACTION_ROWS else 0.45, lw=0)
        c.set_yticks(range(len(rows)))
        c.set_yticklabels([plain_actions.get(r, r) + (f" · {r}" if expert and r in ACTION_ROWS else "") for r in rows])
        c.set_ylim(len(rows) - 0.5, -0.5)
        c.grid(axis="y", visible=False)
        c.set_title("What the method did at each step")
        c.set_xlabel("Time (simulation steps)")

        _event_markers(strip, ax, events, pal)
        longest = max(len(t.get_text()) for t in c.get_yticklabels())
        fig.subplots_adjust(left=min(0.34, 0.045 + 0.0066 * longest), right=0.8, top=0.97, bottom=0.06)
        return fig


# ------------------------------------------------------------------ quick-demo mini chart
def mini_influx_figure(tr, pal, title, outcome, ymax, xmax):
    with plt.rc_context(_style(pal)):
        fig, a = plt.subplots(figsize=(5.6, 2.7))
        x, y = tr["step"].to_numpy(), tr["influx"].to_numpy()
        col = pal[OUTCOME_COLOR[outcome]]
        a.fill_between(x, 0, y, color=col, alpha=0.18, lw=0)
        a.plot(x, y, color=col, lw=2.4)
        a.axhline(W.BLOWOUT_BBL, color=pal["bad"], lw=1, ls=(0, (5, 2)))
        a.annotate("Blowout limit", xy=(0.01, W.BLOWOUT_BBL), xycoords=("axes fraction", "data"), xytext=(0, 4),
                   textcoords="offset points", color=pal["bad"], fontsize=8)
        a.plot([x[-1]], [y[-1]], marker="X" if outcome != "success" else "o", ms=9, color=col, zorder=5)
        a.set_xlim(0, xmax)
        a.set_ylim(0, ymax)
        a.set_title(title, fontsize=10.5)
        a.set_xlabel("Time (simulation steps)")
        a.set_ylabel("Unwanted fluid (bbl)")
        fig.tight_layout()
        return fig


# ------------------------------------------------------------------ comparison charts
def comparison_figure(df, pal, labels):
    """Left: how every run ended (100% stacked bars). Right: average worst fluid entry."""
    cats = [("success", "Target reached", pal["good"]), ("blowout", "Blowout", pal["bad"]),
            ("fracture", "Rock cracked", pal["warn"]), ("timeout", "Out of time", pal["neutral"])]
    names = [labels[p] for p in df["pid"]]
    n = len(df)
    with plt.rc_context(_style(pal)):
        fig, (a, b) = plt.subplots(1, 2, figsize=(11, 1.25 + 0.62 * n), gridspec_kw={"width_ratios": [2.2, 1], "wspace": 0.08})
        yy = np.arange(n)
        left = np.zeros(n)
        on_bar = "#0B1220" if pal is PALETTES["dark"] else "white"
        for key, lab, col in cats:
            v = df[key].to_numpy() * 100
            a.barh(yy, v, left=left, color=col, height=0.62, lw=0)
            for i in range(n):
                if v[i] >= 9:
                    a.text(left[i] + v[i] / 2, yy[i], f"{v[i]:.0f}%", ha="center", va="center", fontsize=9,
                           color=on_bar if key != "timeout" else pal["fg"], fontweight="semibold")
            left += v
        a.set_yticks(yy)
        a.set_yticklabels(names, fontsize=9.5, color=pal["fg"])
        a.set_ylim(n - 0.5, -0.5)
        a.set_xlim(0, 100)
        a.set_xlabel("Share of wells (%)")
        a.grid(axis="y", visible=False)
        a.set_title("How each well ended", pad=26)
        # compact key directly under the title, instead of a legend box
        xk = 0.0
        for key, lab, col in cats:
            a.annotate("■ " + lab, xy=(xk, 1.02), xycoords="axes fraction", color=col, fontsize=8.8,
                       fontweight="semibold", va="bottom")
            xk += 0.06 + 0.0125 * len(lab)

        v = df["max_influx"].to_numpy()
        b.barh(yy, v, color=pal["accent"], height=0.62, lw=0)
        for i in range(n):
            b.annotate(f"{v[i]:.1f}", xy=(v[i], yy[i]), xytext=(4, 0), textcoords="offset points", va="center",
                       fontsize=9, color=pal["fg"], fontweight="semibold")
        b.set_yticks(yy)
        b.set_yticklabels([])
        b.set_ylim(n - 0.5, -0.5)
        b.set_xlim(0, max(v.max(), 1) * 1.25)
        b.set_xlabel("Barrels (bbl), lower is better")
        b.grid(axis="y", visible=False)
        b.set_title("Worst fluid entry per well", pad=26)
        fig.subplots_adjust(left=0.22, right=0.98, top=1 - 0.75 / (1.25 + 0.62 * n), bottom=0.55 / (1.25 + 0.62 * n) + 0.08)
        return fig
