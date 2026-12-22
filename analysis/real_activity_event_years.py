#!/usr/bin/env python3
"""
real_activity_event_years.py

Year-by-year coefficients behind the sentence on real activity in Section 3.2.3 of
draft 6 ("In the event-study regression results (not shown here) ..."): log capital
expenditures, R&D, sales and employment, 2013-2022, reference 2016, firm and
industry-by-year effects, clustered by firm, exposure construction A.
Prints coefficients x 100 with t-statistics and writes
paper/Inputs/tables/real_activity_event_years.csv.
"""
import contextlib
import io
from pathlib import Path

import numpy as np
import pandas as pd

import build_real_activity_dynamics as M

OUT = Path(__file__).resolve().parents[1] / "paper" / "Inputs" / "tables" / "real_activity_event_years.csv"

with contextlib.redirect_stdout(io.StringIO()):
    combined, long_df, extra = M.load_data()
    panel = M.build_panel(combined, extra, M.build_intl_pre(long_df))
M.EVENT_YEARS = list(range(2013, 2023))
rows = []
for name in ("capx", "xrd", "sale", "emp"):
    src = panel["comp_" + name]
    panel["log_" + name] = np.where(src > 0, np.log(src), np.nan)
    es = M.run_event_study(panel, "log_" + name, spec="ind_yr")
    for r in es[es["se"] > 0].itertuples():
        rows.append({"outcome": "log_" + name, "year": int(r.year), "coef": round(100 * r.beta, 6),
                     "se": round(100 * r.se, 6), "t": round(r.beta / r.se, 3)})
df = pd.DataFrame(rows)
df.to_csv(OUT, index=False)
print(df.pivot(index="outcome", columns="year", values="t").to_string())
