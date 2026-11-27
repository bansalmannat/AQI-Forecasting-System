"""Plain-language health advice.

Rule used (kept simple and transparent): children, older adults, pregnant women and people with
asthma / heart / lung conditions get the advice of the NEXT worse category, because they feel
pollution earlier.  General guidance only, not medical advice.
"""
from __future__ import annotations

from src.aqi import CATEGORIES

GROUPS = {
    "general": "Healthy adult",
    "children": "Child or school-going",
    "elderly": "Senior (60+)",
    "pregnant": "Pregnant",
    "heart_lung": "Asthma, heart or lung condition",
    "outdoor": "Outdoor worker or athlete",
}
SENSITIVE = {"children", "elderly", "pregnant", "heart_lung"}

EMOJI = ["😊", "🙂", "😐", "😷", "🤧", "🚨"]
HEADLINE = [
    "The air is clean", "The air is acceptable", "The air is moderately polluted",
    "The air is poor", "The air is very poor", "The air is severely polluted",
]
GO_OUT = ["Yes, enjoy it", "Yes", "Yes, with care", "Limit your time outside", "Avoid going out", "Please stay indoors"]
GO_OUT_ICON = ["✅", "✅", "⚠️", "⚠️", "⛔", "⛔"]
MEANING = [
    "Little or no risk to health.",
    "Sensitive people may feel minor breathing discomfort.",
    "People with asthma, heart or lung disease may feel breathing discomfort.",
    "Most people may feel discomfort if they stay outside for long.",
    "Long exposure can cause breathing illness, especially in sensitive people.",
    "Can affect even healthy people and seriously harms those who are already unwell.",
]

_TOPICS = {  # topic -> advice for each of the 6 levels
    "Going outside": [
        "Great day to be outside. Enjoy parks, walks and outdoor play.",
        "Fine for most people. Very sensitive people may notice slight discomfort.",
        "Fine for short outings. Cut down on long or heavy outdoor activity.",
        "Keep outdoor time short and stay away from heavy traffic.",
        "Avoid unnecessary outdoor time. Go out only when you must.",
        "Stay indoors. Postpone non-essential trips and outdoor plans.",
    ],
    "Exercise": [
        "Exercise outdoors as usual.",
        "Normal exercise is fine.",
        "Choose lighter workouts and rest if you cough or feel breathless.",
        "Move workouts indoors. Avoid running or cycling outside.",
        "Exercise indoors only, and keep it gentle.",
        "No outdoor exercise. Light indoor activity only.",
    ],
    "Mask": [
        "No mask needed.",
        "No mask needed.",
        "Optional. A mask helps in heavy traffic or dust.",
        "Wear a well-fitted N95 mask outdoors. Cloth and surgical masks stop very little fine dust.",
        "Wear a well-fitted N95 mask whenever you step out.",
        "Wear a well-fitted N95 mask even for short trips outside.",
    ],
    "At home": [
        "Open windows to let fresh air in.",
        "Ventilate your home as usual.",
        "Air your rooms briefly and avoid busy-traffic hours.",
        "Keep windows mostly closed. Use an air purifier if you have one and avoid burning anything indoors.",
        "Keep windows and doors closed, use a HEPA air purifier if you can, and clean with a damp cloth instead of sweeping.",
        "Seal gaps, keep windows closed and run a HEPA purifier. Avoid smoking, frying and burning incense or garbage.",
    ],
    "Getting around": [
        "Walking or cycling is fine.",
        "Walking or cycling is fine.",
        "Walk or cycle on quieter streets when you can.",
        "Prefer the metro or a car with windows closed over open walking or cycling.",
        "Use closed transport and keep trips short.",
        "Avoid travel unless essential. Wear an N95 mask if you must go.",
    ],
}
_ICONS = {"Going outside": "🚶", "Exercise": "🏃", "Mask": "😷", "At home": "🏠", "Getting around": "🚌"}

# (minimum level, text) per group: extra tips that appear from that level upwards
_GROUP_NOTES = {
    "general": [(3, "Even healthy people can feel a sore throat or tiredness. Take it easy and drink plenty of water.")],
    "children": [(2, "Limit outdoor play and school sports. Prefer indoor activities."),
                 (4, "Keep children indoors and watch for cough, wheezing or fast breathing.")],
    "elderly": [(2, "Avoid long walks outdoors and rest more."),
                (4, "Stay in, keep regular medicines handy and call your doctor if breathing feels harder.")],
    "pregnant": [(2, "Limit time near traffic and dust."),
                 (3, "Prefer to stay indoors and talk to your doctor if you feel unwell.")],
    "heart_lung": [(1, "Keep your inhaler and regular medicines within reach."),
                   (3, "Avoid going out, follow your doctor's advice and get help early if symptoms worsen.")],
    "outdoor": [(2, "Take regular breaks in cleaner air and use a proper N95 mask for long shifts."),
                (4, "Reduce heavy outdoor work if you can.")],
}
HELP_NOTE = "Get medical help if you have chest pain, a severe cough, wheezing or trouble breathing."

POLLUTANT_INFO = {
    "PM2.5": ("Fine dust", "Tiny particles from vehicles, burning and industry. They go deep into the lungs."),
    "PM10": ("Coarse dust", "Road and construction dust. Irritates the nose, throat and eyes."),
    "NO2": ("Vehicle fumes", "Gas from traffic and power plants. Can trigger asthma."),
    "SO2": ("Industrial gas", "Gas from coal burning and factories. Irritates the airways."),
    "CO": ("Carbon monoxide", "Gas from incomplete burning. Reduces oxygen in the blood."),
    "O3": ("Ozone (smog gas)", "Forms in sunlight from traffic fumes. Irritates the lungs on hot days."),
}


def friendly_name(pollutant: str) -> str:
    return POLLUTANT_INFO.get(pollutant, (pollutant, ""))[0]


def effective_level(level: int, group: str) -> int:
    """Sensitive groups follow the advice of the next worse category."""
    return min(5, level + (1 if group in SENSITIVE else 0))


def get_advice(level: int, group: str = "general") -> dict:
    """Everything the dashboard needs to explain a category to a person in `group`."""
    level = int(max(0, min(5, level)))
    eff = effective_level(level, group)
    cards = [(_ICONS[t], t, _TOPICS[t][eff]) for t in _TOPICS]
    notes = [txt for lvl, txt in _GROUP_NOTES.get(group, []) if level >= lvl]
    if level >= 3:
        notes.append(HELP_NOTE)
    return {
        "level": level, "category": CATEGORIES[level], "emoji": EMOJI[level], "headline": HEADLINE[level],
        "go_out": GO_OUT[eff], "go_out_icon": GO_OUT_ICON[eff], "meaning": MEANING[level],
        "cards": cards, "notes": notes, "adjusted": eff != level,
        "group_label": GROUPS.get(group, group),
    }
