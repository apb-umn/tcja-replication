#!/usr/bin/env python3
"""
build_mean_reversion_table.py -- inputs for the mean-reversion and placebo-reform results.

The 60-minute deck shows these on its backup slides "Fake Reforms Built Like TCJA",
"Exposure Measured in 2010--12, and as an Instrument", "The Same Fix at Fake Dates" and
"How Much Could a Trend Matter?" (paper/slides_long.tex, labels bkmrfake ... bkmrsize).
This script writes the same numbers in the key,value form the draft reads with datatool.
Vault note: "Issue 1 - Mean reversion and pre-trends".

Source: data/analysis/output/foreign_share_drift.csv and foreign_share_pretrend.csv,
written by analysis/foreign_share_drift.py and analysis/foreign_share_pretrend.py (exposure
construction A, the paper's since 2026-11-29). Run those first.

Specification throughout: pooled DiD with firm and industry-by-year effects, standard errors
clustered by firm; four pre years, two skipped, four post.

Keys (digit-free, for LaTeX). <Out> is Intl, Etr or Share; each estimate has four keys:
  <name><Out>            coefficient
  <name><Out>Se          standard error
  <name><Out>Stars       *, **, *** at 10, 5, 1 percent (empty if none)
  <name><Out>Firms       firms
  TCJA (pre 2013-16, post 2019-22):
    mrTcjaBase   exposure 2013-16 (= Table 7)
    mrTcjaEarly  exposure 2010-12, used directly
    mrTcjaIv     2013-16 exposure instrumented with 2010-12 exposure       (-0.80, -0.62, 0.75)
  Placebo reforms dated 2008, 2009, 2010, 2011 (<Yr> = Eight, Nine, Ten, Eleven):
    mrFake<Yr>Base   exposure = the placebo's own pre window
    mrFake<Yr>Iv     pre-window exposure instrumented with exposure three to five years earlier
  Averages of the four instrumented placebos and the TCJA estimate net of them (coefficient only):
    mrFakeAvgIv<Out>     (-0.14, 0.00, 0.19)
    mrNet<Out>           mrTcjaIv<Out> - mrFakeAvgIv<Out>   (share: 0.56)
  Pre-trend in the foreign share with exposure measured 2010-12 (event study, 2010-16):
    mrPreSlopeEarly, mrPreSlopeEarlySe (per year), mrPreJointPEarly (joint test, p-value)

Writes  tables/mean_reversion.csv   key,value
"""

from __future__ import annotations

import csv
from pathlib import Path

TABLES = Path(__file__).resolve().parent
OUTPUT = TABLES.parents[2] / "data" / "analysis" / "output"
OUTCOMES = {"International": "Intl", "etr_w": "Etr", "foreign_share": "Share"}
YEARS = {"2008": "Eight", "2009": "Nine", "2010": "Ten", "2011": "Eleven"}
VARIANTS = {"in-window": "Base", "stale": "Early", "IV": "Iv"}


def stars(coef: float, se: float) -> str:
    t = abs(coef / se) if se else 0.0
    return "***" if t >= 2.576 else "**" if t >= 1.96 else "*" if t >= 1.645 else ""


def main() -> None:
    drift = list(csv.DictReader(open(OUTPUT / "foreign_share_drift.csv")))
    est: dict[str, tuple[float, float, int]] = {}
    for r in drift:
        if r["sample"] != "all" or r["outcome"] not in OUTCOMES or r["variant"] not in VARIANTS:
            continue
        if r["window"] == "TCJA":
            name = "mrTcja" + VARIANTS[r["variant"]]
        else:
            yr = r["window"].split()[-1]
            if yr not in YEARS or r["variant"] == "stale":
                continue
            name = "mrFake" + YEARS[yr] + VARIANTS[r["variant"]]
        est[name + OUTCOMES[r["outcome"]]] = (float(r["coef"]), float(r["se"]), int(r["firms"]))

    out: list[tuple[str, str]] = []
    for key, (b, se, firms) in est.items():
        out += [(key, f"{b:.6f}"), (key + "Se", f"{se:.6f}"), (key + "Stars", stars(b, se)),
                (key + "Firms", str(firms))]
    for o in OUTCOMES.values():
        avg = sum(est[f"mrFake{y}Iv{o}"][0] for y in YEARS.values()) / len(YEARS)
        out += [(f"mrFakeAvgIv{o}", f"{avg:.6f}"), (f"mrNet{o}", f"{est[f'mrTcjaIv{o}'][0] - avg:.6f}")]

    pre = {r["design"]: r for r in csv.DictReader(open(OUTPUT / "foreign_share_pretrend.csv"))}
    p = pre["exposure 2010-12"]
    out += [("mrPreSlopeEarly", f"{float(p['pre_slope']):.6f}"), ("mrPreSlopeEarlySe", f"{float(p['pre_slope_se']):.6f}"),
            ("mrPreJointPEarly", f"{float(p['p_joint_pre']):.6f}")]

    with open(TABLES / "mean_reversion.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["key", "value"])
        w.writerows(out)
    print(f"wrote mean_reversion.csv ({len(out)} keys)")


if __name__ == "__main__":
    main()
