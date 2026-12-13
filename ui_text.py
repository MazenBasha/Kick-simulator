"""
Plain-language text for the Streamlit UI: scenario names, method names, outcomes,
glossary, and the optional Arabic labels. No logic here, only words.
"""

# ------------------------------------------------------------------ scenarios (levels)
LEVELS = {
    1: dict(name="Warning signs first", tech="Level 1 · prevention, gradual high-pressure zone",
            desc="The pressure in the rock rises slowly as the drill goes deeper, so there are early "
                 "warning signs. The goal is to stop fluid from ever entering the well."),
    2: dict(name="Sudden surprise", tech="Level 2 · kick, sudden high-pressure zone",
            desc="A high-pressure rock layer appears without warning. Fluid starts entering the well, "
                 "and the method has to notice it and respond."),
    3: dict(name="Surprise + stuck pipe", tech="Level 3 · combined kick and stuck pipe",
            desc="The same sudden surprise, but the drill pipe often gets stuck at the same moment, "
                 "which makes the response harder. This is the hardest case."),
}

# ------------------------------------------------------------------ methods (policies)
POLICY_INFO = {
    "do_nothing": dict(label="Do nothing", short="Do nothing",
                       desc="Keeps drilling no matter what happens. Shows what happens with no response at all."),
    "drillers": dict(label="Textbook method A (Driller's method)", short="Method A (Driller's)",
                     desc="When the alarm goes off: close the well, pump the unwanted fluid out first, "
                          "then make the drilling fluid heavier."),
    "wait_weight": dict(label="Textbook method B (Wait-and-Weight)", short="Method B (Wait & Weight)",
                        desc="When the alarm goes off: close the well, make the drilling fluid heavier first, "
                             "then pump the unwanted fluid out."),
}
PPO_DESC = ("An AI that learned by trial and error inside this simulator (reinforcement learning, PPO). "
            "It sees the same noisy gauges as the textbook methods.")


def policy_label(pid, short=False):
    if pid in POLICY_INFO:
        return POLICY_INFO[pid]["short" if short else "label"]
    seed = pid.replace("ppo_seed", "")
    return f"AI agent #{seed}" + ("" if short else " (trained, PPO)")


def policy_desc(pid):
    return POLICY_INFO[pid]["desc"] if pid in POLICY_INFO else PPO_DESC


# ------------------------------------------------------------------ actions
ACTION_PLAIN = {
    "CONTINUE": "Keep drilling",
    "MW_UP": "Make fluid heavier",
    "MW_DOWN": "Make fluid lighter",
    "SHUT_IN": "Close the well",
    "CIRCULATE": "Pump fluid out",
    "WORK_PIPE": "Try to free the pipe",
}
ACTION_HELP = [
    ("Keep drilling", "CONTINUE", "Carry on drilling deeper. Only makes progress if the pipe is free and the well is open."),
    ("Make fluid heavier", "MW_UP (+0.2 ppg mud weight)", "Push back harder on the rock. Stops fluid entering, but too "
     "heavy slows drilling, can crack the rock and makes the pipe more likely to stick."),
    ("Make fluid lighter", "MW_DOWN (-0.2 ppg mud weight)", "Push back less. Drills faster, but risks letting fluid in."),
    ("Close the well", "SHUT_IN (close the BOP)", "Seal the top of the well with the safety valves. No new fluid can "
     "enter, but drilling stops until it is reopened."),
    ("Pump fluid out", "CIRCULATE", "Pump the unwanted fluid up and out of the well (slower if the pipe is stuck)."),
    ("Try to free the pipe", "WORK_PIPE (jarring)", "Pull and jolt the pipe to free it when it is stuck."),
]

# ------------------------------------------------------------------ outcomes
OUTCOMES = {
    "success": dict(label="Well controlled, target reached", short="Target reached", icon="check", status="good",
                    tech="success: reached the target depth"),
    "blowout": dict(label="Uncontrolled flow (blowout)", short="Blowout", icon="flame", status="bad",
                    tech="blowout: more than 50 bbl of fluid entered the well"),
    "fracture": dict(label="Rock cracked (fracture)", short="Rock cracked", icon="crack", status="warn",
                     tech="fracture: well pressure went above the fracture gradient"),
    "timeout": dict(label="Ran out of time", short="Out of time", icon="clock", status="neutral",
                    tech="timeout: 300 steps without reaching the target depth"),
}

# ------------------------------------------------------------------ glossary: (plain term, technical term, explanation)
GLOSSARY = [
    ("Unwanted fluid entering the well", "Kick",
     "Water, oil or gas from the rock flowing into the well because the drilling fluid is not pushing back hard enough."),
    ("Uncontrolled flow", "Blowout",
     "A kick that grows out of control. In this simulator: more than 50 barrels have entered."),
    ("Drilling fluid", "Drilling mud",
     "A heavy liquid pumped down the pipe. Its weight pushes back on the rock and keeps fluid out."),
    ("Weight of the drilling fluid", "Mud weight (MW), in ppg",
     "How heavy the drilling fluid is, in pounds per gallon. Heavier fluid pushes back harder."),
    ("Pressure pushing from the rock", "Pore pressure",
     "How hard the fluid trapped in the rock pushes toward the well. The methods cannot see it directly."),
    ("Pressure limit before the rock cracks", "Fracture gradient",
     "If the well pushes harder than this, the rock cracks and drilling fluid is lost into it."),
    ("Safe zone", "Mud-weight window",
     "The gap between the rock's push and its cracking limit. The well pressure should stay inside it."),
    ("Close the well", "Shut-in / BOP",
     "Seal the top of the well with the blowout preventer (big safety valves) so no more fluid comes in."),
    ("Pump the fluid out", "Circulate",
     "Pump drilling fluid down so the unwanted fluid is carried up and removed at the surface."),
    ("Stuck pipe", "Differential sticking",
     "The drill pipe is pressed against the rock wall and cannot move. Drilling stops until it is freed."),
    ("Extra fluid in the tanks", "Pit gain",
     "Fluid that appears in the surface tanks. The main warning sign of a kick. The gauge is noisy."),
    ("Barrel", "bbl", "A unit of volume, about 159 litres."),
    ("Pressure as fluid weight", "ppg equivalent",
     "Pressures are shown as the fluid weight (pounds per gallon) that would produce them, so all of them can be "
     "compared on one scale."),
    ("Well / run", "Episode", "One simulated well, from the start of drilling until it ends."),
    ("Well number", "Seed",
     "Picks one particular random well. The same number always gives the same well, so methods can be compared fairly."),
    ("Method", "Policy", "The rule that decides what to do at each step: a textbook rule or the trained AI."),
    ("Learning by trial and error", "Reinforcement learning (RL), PPO",
     "The AI drills thousands of simulated wells. It gains points for progress and loses points for danger, and "
     "slowly learns what to do. PPO is the learning algorithm used."),
    ("Score", "Reward / return",
     "The points the AI collects in one well. Used for training; higher is better."),
]

# ------------------------------------------------------------------ explain-it-simply panel
EXPLAIN_STEPS = [
    ("The rock pushes", "Fluid trapped deep in the rock pushes toward the well."),
    ("The drilling fluid pushes back", "A heavy fluid fills the well and holds the rock's fluid back."),
    ("Push-back too weak: a kick", "Rock fluid flows into the well. If nobody reacts, it becomes a blowout."),
    ("Push-back too strong: trouble too", "The rock can crack, and the pipe can get pressed against the wall and stick."),
]

# ------------------------------------------------------------------ optional Arabic labels for the main UI
AR = {
    "app_title": "التحكم في تدفق البئر بالذكاء الاصطناعي",
    "app_purpose": "محاكاة لبئر حفر تُظهر كيف يمكن لوكيل ذكاء اصطناعي أن يمنع دخول السوائل غير المرغوب فيها إلى البئر، ويكتشفها، ويتعامل معها.",
    "badge_sim": "محاكاة فقط",
    "badge_support": "دعم القرار · لا يتحكم في أي جهاز حفر حقيقي",
    "explain_title": "اشرحها ببساطة",
    "demo_title": "عرض سريع: ضغطة واحدة تحكي القصة كاملة",
    "demo_btn": "تشغيل العرض السريع",
    "step1": "اختر سيناريو",
    "step2": "شاهده",
    "step3": "قارن الطرق",
    "step4": "درّب ذكاءك الاصطناعي",
    "help_tab": "مساعدة ومصطلحات",
    "run_episode": "شغّل هذا البئر",
    "run_compare": "شغّل المقارنة",
    "train_btn": "ابدأ التدريب",
    "m_result": "النتيجة",
    "m_time": "الوقت المستغرق",
    "m_fluid": "أكبر كمية سائل دخلت",
    "m_stuck": "مدة انحشار الأنبوب",
    "m_depth": "العمق الذي تم الوصول إليه",
    "out_success": "البئر تحت السيطرة، تم الوصول للهدف",
    "out_blowout": "تدفق خارج عن السيطرة (انفجار)",
    "out_fracture": "تشقق الصخر",
    "out_timeout": "انتهى الوقت",
    "expert": "وضع الخبير",
    "language": "اللغة",
    "timeline": "ماذا حدث، خطوة بخطوة",
    "takeaway": "الخلاصة",
    "footer_title": "الحدود",
    "lvl1": "علامات تحذير أولاً",
    "lvl2": "مفاجأة مفاجئة",
    "lvl3": "مفاجأة + أنبوب عالق",
    "ex1t": "الصخر يدفع", "ex1c": "السائل المحبوس في الصخر يدفع نحو البئر.",
    "ex2t": "سائل الحفر يدفع للخلف", "ex2c": "سائل ثقيل يملأ البئر ويمنع سائل الصخر من الدخول.",
    "ex3t": "الدفع ضعيف جداً: تدفق", "ex3c": "يدخل سائل الصخر إلى البئر، وإذا لم يتصرف أحد يصبح انفجاراً.",
    "ex4t": "الدفع قوي جداً: مشكلة أيضاً", "ex4c": "قد يتشقق الصخر، وقد ينضغط الأنبوب على الجدار ويعلق.",
}

EN = {
    "app_title": "Kick Control with AI",
    "app_purpose": "A simulated drilling well that shows how an AI agent can prevent, detect and respond to "
                   "unwanted fluid entering the well, and how it compares with textbook methods.",
    "badge_sim": "Simulation only",
    "badge_support": "Decision support · never controls a real rig",
    "explain_title": "Explain it simply: what is a kick?",
    "demo_title": "Quick demo: one click, the whole story",
    "demo_btn": "Run the quick demo",
    "step1": "Pick a scenario",
    "step2": "Watch it",
    "step3": "Compare methods",
    "step4": "Train your own AI",
    "help_tab": "Help & glossary",
    "run_episode": "Run this well",
    "run_compare": "Run the comparison",
    "train_btn": "Start training",
    "m_result": "Result",
    "m_time": "Time taken",
    "m_fluid": "Most fluid inside",
    "m_stuck": "Pipe stuck",
    "m_depth": "Depth reached",
    "out_success": OUTCOMES["success"]["label"],
    "out_blowout": OUTCOMES["blowout"]["label"],
    "out_fracture": OUTCOMES["fracture"]["label"],
    "out_timeout": OUTCOMES["timeout"]["label"],
    "expert": "Expert mode",
    "language": "Language",
    "timeline": "What happened, step by step",
    "takeaway": "Takeaway",
    "footer_title": "Limits",
    "lvl1": LEVELS[1]["name"], "lvl2": LEVELS[2]["name"], "lvl3": LEVELS[3]["name"],
    "ex1t": EXPLAIN_STEPS[0][0], "ex1c": EXPLAIN_STEPS[0][1],
    "ex2t": EXPLAIN_STEPS[1][0], "ex2c": EXPLAIN_STEPS[1][1],
    "ex3t": EXPLAIN_STEPS[2][0], "ex3c": EXPLAIN_STEPS[2][1],
    "ex4t": EXPLAIN_STEPS[3][0], "ex4c": EXPLAIN_STEPS[3][1],
}


def tr(key, lang="en"):
    """Main-label translation. Falls back to English for anything not translated."""
    if lang == "ar" and key in AR:
        return AR[key]
    return EN.get(key, key)
