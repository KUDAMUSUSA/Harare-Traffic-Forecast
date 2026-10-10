"""Turn forecasts into actions for each stakeholder (Chapter 1, objective 5)."""
from __future__ import annotations

from typing import Dict, List

import pandas as pd

BANDS = [(0, 25, "Free flow"), (25, 50, "Moderate"), (50, 70, "Heavy"), (70, 101, "Severe")]


def band(ci: float) -> str:
    for lo, hi, name in BANDS:
        if lo <= ci < hi:
            return name
    return "Severe"


def _window(hours: List[int]) -> str:
    """Continuous runs of hours, e.g. [7, 8, 16, 17] -> '07:00-09:00 and 16:00-18:00'."""
    hours = sorted(hours)
    runs, start = [], hours[0]
    for a, b in zip(hours, hours[1:] + [None]):
        if b != a + 1:
            runs.append(f"{start:02d}:00-{a + 1:02d}:00")
            start = b
    return " and ".join(runs)


def actions(next_day: pd.DataFrame, next_hour: pd.DataFrame, rain_tomorrow: float) -> List[Dict]:
    """next_day: corridor, hour, ci (forecast for tomorrow); next_hour: corridor, ci (t+1)."""
    out: List[Dict] = []
    date = next_day["date"].iloc[0] if len(next_day) else ""

    for _, r in next_hour.iterrows():
        if r["ci"] >= 70:
            out.append({"stakeholder": "ZRP Traffic", "urgency": "now",
                        "action": f"Dispatch an officer to {r['corridor']}: severe congestion expected "
                                  f"at {r['hour']:02d}:00 (index {r['ci']:.0f})."})
            out.append({"stakeholder": "Traffic system operators", "urgency": "now",
                        "action": f"Check the cameras on {r['corridor']} for a stalled vehicle or "
                                  f"signal fault."})

    severe, heavy = [], []
    for corr, d in next_day.groupby("corridor"):
        sev_h = d.loc[d["ci"] >= 70, "hour"].tolist()
        hv_h = d.loc[(d["ci"] >= 50), "hour"].tolist()
        if sev_h:
            severe.append((corr, sev_h))
        elif hv_h:
            heavy.append((corr, hv_h))

    for corr, hrs in severe:
        out.append({"stakeholder": "ZRP Traffic", "urgency": "tomorrow",
                    "action": f"Roster points duty on {corr}, {_window(hrs)} on {date}."})
        out.append({"stakeholder": "City of Harare", "urgency": "tomorrow",
                    "action": f"Do not schedule roadworks or lane closures on {corr} on {date}; "
                              f"confirm signals on the corridor are working before {min(hrs):02d}:00."})
    for corr, hrs in heavy:
        out.append({"stakeholder": "ZRP Traffic", "urgency": "tomorrow",
                    "action": f"Monitor {corr}, {_window(hrs)}; heavy congestion expected."})
    hot = severe + heavy
    if hot:
        names = ", ".join(c for c, _ in hot[:4])
        out.append({"stakeholder": "Commuters and motorists", "urgency": "tomorrow",
                    "action": f"Travel advisory for {date}: expect delays on {names}. "
                              f"Travel before or after the peak where possible."})
        out.append({"stakeholder": "ZUPCO and kombi operators", "urgency": "tomorrow",
                    "action": f"Add buffer time to trips using {names} during the peaks and "
                              f"consider extra departures before them."})
        out.append({"stakeholder": "Ministry of Transport / ZINARA", "urgency": "planning",
                    "action": f"Corridors repeatedly forecast as congested ({names}) are candidates "
                              f"for capacity or junction improvements."})
    if rain_tomorrow >= 2.5:
        out.append({"stakeholder": "Commuters and motorists", "urgency": "tomorrow",
                    "action": f"Rain is forecast ({rain_tomorrow:.1f} mm in operating hours); "
                              f"allow extra time and reduce speed."})
    if not out:
        out.append({"stakeholder": "All", "urgency": "info",
                    "action": "No heavy congestion forecast; normal operations."})
    return out
