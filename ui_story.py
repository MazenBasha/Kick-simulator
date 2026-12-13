"""
Turns simulator data into plain-English stories for the UI:
  find_events()      -> key moments of one episode (used for the timeline and chart markers)
  takeaway()         -> one-sentence summary of a comparison table
  demo_conclusion()  -> one-line conclusion of the quick demo
Reads data only; it never changes the simulator.
"""
import numpy as np

import well_env as W
from ui_text import policy_label

# kind -> colour role used by the UI (good / bad / warn / info / accent)
MAX_EVENTS = 9


def _rises(flags):
    """Indices where a boolean array switches False -> True (index 0 counts if it starts True)."""
    f = np.asarray(flags, dtype=bool)
    prev = np.concatenate([[False], f[:-1]])
    return np.flatnonzero(f & ~prev)


def _falls(flags):
    f = np.asarray(flags, dtype=bool)
    prev = np.concatenate([[False], f[:-1]])
    return np.flatnonzero(~f & prev)


def find_events(tr, outcome):
    """Return a list of dicts {step, kind, text} describing the key moments of one episode."""
    if len(tr) == 0:
        return []
    steps = tr["step"].to_numpy()
    acts = tr["action"].to_numpy()
    infl = tr["influx"].to_numpy()
    pit = tr["pit_gain"].to_numpy()
    shut = tr["shut_in"].to_numpy(dtype=bool)
    stuck = tr["stuck"].to_numpy(dtype=bool)
    pore = tr["pore"].to_numpy()
    ev = []

    def add(i, kind, text, order):
        ev.append(dict(step=int(steps[i]), kind=kind, text=text, order=order, i=int(i)))

    kick_idx = np.flatnonzero(infl > 0)
    first_kick = int(kick_idx[0]) if len(kick_idx) else None
    shut_idx = np.flatnonzero(shut)
    first_shut = int(shut_idx[0]) if len(shut_idx) else None

    # the drill reaches the high-pressure rock (hidden from the methods)
    hp = np.flatnonzero(pore > W.P_NORMAL + 0.05)
    if len(hp):
        add(hp[0], "info", "The drill reached a layer of rock with higher pressure. "
                           "The methods cannot see this directly, only its effects.", 0)

    # prevention: heavier fluid before any fluid entered and before the well was closed
    ups = np.flatnonzero(acts == "MW_UP")
    pre = [i for i in ups if (first_kick is None or i < first_kick) and not shut[: i + 1].any()]
    if pre:
        n = len(pre)
        add(pre[0], "good", "It started making the drilling fluid heavier before any trouble, "
                            f"to hold the rock back ({n} time{'s' if n > 1 else ''} in total).", 1)

    # kick starts
    if first_kick is not None:
        reacted = first_shut is not None or any(i >= first_kick for i in ups)
        text = "Unwanted fluid started entering the well (a kick)."
        if not reacted:
            text += " Nothing was done to stop it, so it kept flowing in."
        add(first_kick, "bad", text, 2)

    # detection + closing the well (the moment the well is actually closed; a "close" request on a
    # well with no fluid in it is reopened by the simulator in the same step, so it is not an event)
    closes = _rises(shut)
    if len(closes):
        i = int(closes[0])
        if first_kick is not None and i >= first_kick:
            add(i, "accent", f"The system noticed the fluid (the tank gauge showed about {max(pit[i], 0):.1f} "
                             "extra barrels) and closed the well.", 3)
        else:
            add(i, "accent", "It closed the well as a precaution, before any fluid had entered.", 3)

    # heavier fluid while the well is closed
    ups_closed = [i for i in ups if shut[i]]
    if ups_closed:
        n = len(ups_closed)
        add(ups_closed[0], "accent", f"With the well closed, it made the drilling fluid heavier "
                                     f"({n} time{'s' if n > 1 else ''}) so the rock can no longer push fluid in.", 4)

    # stuck pipe
    rises, falls = _rises(stuck), _falls(stuck)
    for k, i in enumerate(rises[:2]):
        add(i, "warn", "The drill pipe got stuck against the rock wall." if k == 0 else "The pipe got stuck again.", 5)
    if len(rises) > 2:
        add(rises[2], "warn", f"The pipe kept getting stuck ({len(rises)} times in total).", 5)
    for k, i in enumerate(falls[:2]):
        add(i, "good", "The pipe was freed." if k == 0 else "The pipe was freed again.", 6)

    # fluid removed
    if first_kick is not None:
        gone = [i for i in np.flatnonzero(infl <= 0) if i > first_kick]
        if gone:
            add(gone[0], "good", "The unwanted fluid was pumped out of the well.", 7)

    # reopened
    for i in _falls(shut)[:1]:
        add(i, "good", "The well was safe again, so it was reopened and drilling resumed.", 8)

    # the end
    last = len(tr) - 1
    depth = float(tr["depth"].iloc[-1])
    end_text = {
        "success": "Target depth reached with the well under control.",
        "blowout": f"More than {W.BLOWOUT_BBL:.0f} barrels had entered: uncontrolled flow (blowout).",
        "fracture": "The pressure in the well went above the rock's limit and the rock cracked (fracture).",
        "timeout": f"Time ran out before reaching the target depth ({depth:.0%} of the way).",
    }[outcome]
    add(last, {"success": "good", "blowout": "bad", "fracture": "warn", "timeout": "info"}[outcome], end_text, 99)

    ev.sort(key=lambda e: (e["step"], e["order"]))
    if len(ev) > MAX_EVENTS:                      # keep the first ones and the ending
        ev = ev[: MAX_EVENTS - 1] + [ev[-1]]
    for n, e in enumerate(ev, 1):
        e["n"] = n
    return ev


def _names(ids):
    names = [f"**{policy_label(p)}**" for p in ids]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def takeaway(df, n_wells):
    """One or two plain sentences about a comparison table (columns: pid, success, blowout, ...)."""
    if df.empty:
        return ""
    best_succ = df["success"].max()
    if best_succ == 0:
        return (f"None of the methods reached the target depth in any of the {n_wells} wells. "
                "Try an easier scenario or the standard settings.")
    top = df[df["success"] >= best_succ - 1e-9]
    top = top.assign(bad=top["blowout"] + top["fracture"]).sort_values(["bad", "max_influx"])
    safest_ids = list(top["pid"])
    if len(safest_ids) == 1:
        s = f"{_names(safest_ids)} was the safest, reaching the target in {best_succ:.0%} of the {n_wells} wells"
    else:
        s = f"{_names(safest_ids)} tied as the safest, each reaching the target in {best_succ:.0%} of the {n_wells} wells"

    safe = df[df["success"] >= best_succ - 0.05]      # "safe" = within 5 points of the best
    fastest = safe.sort_values("steps").iloc[0]
    cleanest = safe.sort_values("max_influx").iloc[0]
    extras = []
    if len(safe) > 1:
        extras.append(f"**{policy_label(fastest['pid'])}** was the fastest of the safe methods "
                      f"(about {fastest['steps']:.0f} steps per well)")
        extras.append(f"**{policy_label(cleanest['pid'])}** let in the least unwanted fluid "
                      f"({cleanest['max_influx']:.1f} barrels at most, on average)")
    sentence = s + ("; " + ", and ".join(extras) if extras else "") + "."
    if "do_nothing" in set(df["pid"]) and "do_nothing" not in safest_ids:
        dn = df[df["pid"] == "do_nothing"].iloc[0]
        sentence += f" Doing nothing succeeded in only {dn['success']:.0%} of them."
    return sentence


def demo_conclusion(bad, good, best_pid):
    """bad / good: dict(trace, outcome, max_influx). Returns one plain sentence."""
    bt, gt = bad["trace"], good["trace"]
    bad_end = {"blowout": "an uncontrolled flow (blowout)", "fracture": "cracked rock (fracture)",
               "timeout": "running out of time", "success": "reaching the target anyway"}[bad["outcome"]]
    acts = gt["action"].to_numpy()
    shut = list(np.flatnonzero(gt["shut_in"].to_numpy(dtype=bool)))
    ups = list(np.flatnonzero(acts == "MW_UP"))
    kick = list(np.flatnonzero(gt["influx"].to_numpy() > 0))
    if ups and (not kick or ups[0] < kick[0]) and (not shut or ups[0] < shut[0]):
        how = f"made the drilling fluid heavier ahead of time (from step {int(gt['step'].iloc[ups[0]])})"
    elif shut:
        how = f"noticed the fluid and closed the well at step {int(gt['step'].iloc[shut[0]])}"
    else:
        how = "kept the well under control"
    good_end = {"success": "reached the target depth", "blowout": "still ended in a blowout",
                "fracture": "ended with the rock cracking", "timeout": "ran out of time"}[good["outcome"]]
    return (f"Same well, two choices: doing nothing let {bad['max_influx']:.0f} barrels of fluid in and ended in "
            f"{bad_end} at step {len(bt)}, while {policy_label(best_pid)} {how} and {good_end} "
            f"with at most {good['max_influx']:.1f} barrels inside.")
