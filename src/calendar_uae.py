"""UAE retail calendar used by the simulator.

Ramadan and Eid dates are the dates observed in the UAE:
- Ramadan 2023: 23 Mar - 20 Apr; Eid al-Fitr 21 Apr 2023
- Ramadan 2024: 11 Mar - 9 Apr;  Eid al-Fitr 10 Apr 2024
- Ramadan 2025: 1 Mar - 29 Mar;  Eid al-Fitr 30 Mar 2025
- Eid al-Adha: 28 Jun 2023, 16 Jun 2024, 6 Jun 2025
White Friday follows Black Friday (the Friday after the fourth Thursday of November).
DSF uses a stylised window (15 Dec - 31 Jan), back-to-school 15 Aug - 7 Sep, and the
summer dip is July and August.

Each weekly feature is the share of the 7 days (Monday-Sunday) that fall inside the event.
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

RAMADAN = {
    2023: (date(2023, 3, 23), date(2023, 4, 20)),
    2024: (date(2024, 3, 11), date(2024, 4, 9)),
    2025: (date(2025, 3, 1), date(2025, 3, 29)),
}
EID_AL_FITR = {2023: date(2023, 4, 21), 2024: date(2024, 4, 10), 2025: date(2025, 3, 30)}
EID_AL_ADHA = {2023: date(2023, 6, 28), 2024: date(2024, 6, 16), 2025: date(2025, 6, 6)}

EVENT_COLUMNS = [
    "ramadan",
    "eid_al_fitr",
    "eid_al_adha",
    "white_friday",
    "dsf",
    "back_to_school",
    "summer_dip",
]


def black_friday(year: int) -> date:
    nov1 = date(year, 11, 1)
    first_thu = nov1 + timedelta(days=(3 - nov1.weekday()) % 7)
    return first_thu + timedelta(days=21 + 1)


def _windows(years: list[int]) -> dict[str, list[tuple[date, date]]]:
    w: dict[str, list[tuple[date, date]]] = {c: [] for c in EVENT_COLUMNS}
    for y in years:
        if y in RAMADAN:
            w["ramadan"].append(RAMADAN[y])
        # Eid shopping peaks in the days before Eid: 4 days before up to Eid day itself.
        if y in EID_AL_FITR:
            e = EID_AL_FITR[y]
            w["eid_al_fitr"].append((e - timedelta(days=4), e))
        if y in EID_AL_ADHA:
            e = EID_AL_ADHA[y]
            w["eid_al_adha"].append((e - timedelta(days=4), e))
        bf = black_friday(y)
        w["white_friday"].append((bf - timedelta(days=4), bf + timedelta(days=2)))
        w["dsf"].append((date(y, 1, 1), date(y, 1, 31)))
        w["dsf"].append((date(y, 12, 15), date(y, 12, 31)))
        w["back_to_school"].append((date(y, 8, 15), date(y, 9, 7)))
        w["summer_dip"].append((date(y, 7, 1), date(y, 8, 31)))
    return w


def weekly_calendar(week_starts: pd.DatetimeIndex) -> pd.DataFrame:
    """Share of days in each event for each week (rows indexed like week_starts)."""
    years = sorted({d.year for d in week_starts} | {d.year + 1 for d in week_starts})
    windows = _windows(years)
    out = pd.DataFrame(0.0, index=week_starts, columns=EVENT_COLUMNS)
    for ws in week_starts:
        days = [ws.date() + timedelta(days=i) for i in range(7)]
        for col, spans in windows.items():
            n = sum(any(a <= d <= b for a, b in spans) for d in days)
            out.loc[ws, col] = n / 7.0
    return out
