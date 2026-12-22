#!/usr/bin/env python3
"""
foreign_share_drift.py

Exploratory (not used by the paper). Matched-horizon placebo reforms for the
drift in the foreign profit share (vault note TCJA/TCJA identification, 6.1, 7.1).

The TCJA design compares 2013-16 with 2019-22 and skips 2017-18. Earlier fake
reforms put the post window right after the pre window, so drift had two fewer
years to accumulate. Here every fake reform at year T uses the TCJA timing:

    pre = T-4..T-1,   skipped = T, T+1,   post = T+2..T+5      (T = 2005..2011)

Variants per T:
  in-window   exposure = pre-window mean of the International line (as the paper)
  stale       exposure = T-7..T-5
  IV          pre-window exposure instrumented with the stale one
  no gap      post = T..T+3 (the earlier placebo timing), for comparison
Each also on the firms of the TCJA foreign-share sample only ("common firms"),
to hold composition fixed. Coverage of reconciliation tables is thin before the
mid-2000s (8% of Compustat firm-years in 1998, 68% in 2004, 80% from 2008), so
firm counts and the overlap with the TCJA sample are reported for every row.

Panel, estimator and treatment construction A as in identification_checks.py.
Writes data/analysis/output/foreign_share_drift.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import build_pre_tcja_placebo_windows as plc
import identification_checks as ic

OUT = ic.OUTDIR / "foreign_share_drift.csv"
OUTCOMES = [("International", 1.0), ("etr_w", 1.0), ("foreign_share", 100.0),
            ("log_pifo", 100.0), ("log_pidom", 100.0)]
r = lambda a, b: list(range(a, b + 1))  # noqa: E731


def main() -> None:
    combined, long_df, pi = plc.load_inputs()
    wide = plc.build_channels(long_df)
    T = lambda yrs: plc.build_treatment(wide, yrs)  # noqa: E731

    def P(tr, pre, post):
        p = plc.build_panel(combined, pi, wide, tr, pre, post)
        for c in ("pifo", "pidom"):
            p[f"log_{c}"] = np.where(p[f"comp_{c}"] > 0, np.log(p[f"comp_{c}"]), np.nan)
        return p

    base = P(T(r(2013, 2016)), r(2013, 2016), r(2019, 2022))
    tcja_share_firms = set(base.loc[base["foreign_share"].notna(), "gvkey"].unique())

    # coverage by year: firms in the panel with a foreign share
    allp = combined[combined["recon_year"].between(2001, 2022)].merge(pi, on=["gvkey", "recon_year"], how="left")
    tot = allp["comp_pidom"].fillna(0) + allp["comp_pifo"].fillna(0)
    allp["has_share"] = allp["comp_pidom"].notna() & allp["comp_pifo"].notna() & (tot.abs() > 0.5)
    cov = allp.groupby("recon_year").agg(firms=("gvkey", "nunique"), with_share=("has_share", "sum"))
    print("Firm-years in the reconciliation panel, and with a foreign share, by year")
    print(cov.T.to_string())

    rows = []

    def run(label, variant, panel, years, post, firms=None, z=None):
        sub = panel if firms is None else panel[panel["gvkey"].isin(firms)]
        line = []
        for y, sc in OUTCOMES:
            if z is None:
                res, n, g = ic.did(sub, y, years, post)
                b, se = res["_D"]
            else:
                b, se, fs, n, g = ic.iv(sub, y, years, post, z=z)
            rows.append({"window": label, "variant": variant, "sample": "all" if firms is None else "common",
                         "outcome": y, "coef": sc * b, "se": sc * se, "n": n, "firms": g})
            line.append(f"{y.replace('foreign_share','share').replace('International','intl')} {sc*b:+.2f} ({sc*se:.2f}) [{g}]")
        print(f"  {label:<10s} {variant:<10s} {'common' if firms else 'all':<6s} " + "  ".join(line), flush=True)

    print("\nMatched-horizon placebos (pre T-4..T-1, skip T,T+1, post T+2..T+5)")
    for t in range(2005, 2012):
        pre, post, nogap, stale = r(t - 4, t - 1), r(t + 2, t + 5), r(t, t + 3), r(t - 7, t - 5)
        lab = f"fake {t}"
        p_in = P(T(pre), pre, post)
        run(lab, "in-window", p_in, pre + post, post)
        run(lab, "in-window", p_in, pre + post, post, firms=tcja_share_firms)
        p_ng = P(T(pre), pre, nogap)
        run(lab, "no gap", p_ng, pre + nogap, nogap)
        if t - 7 >= 2001:
            tr_s = T(stale)
            p_st = P(tr_s, pre, post)
            run(lab, "stale", p_st, pre + post, post)
            p_iv = p_in.merge(tr_s.rename("z_pre").reset_index(), on="gvkey", how="left")
            run(lab, "IV", p_iv, pre + post, post, z="z_pre")

    print("\nTCJA with the same variants")
    pre, post = r(2013, 2016), r(2019, 2022)
    run("TCJA", "in-window", base, pre + post, post)
    tr_s = T(r(2010, 2012))
    run("TCJA", "stale", P(tr_s, pre, post), pre + post, post)
    run("TCJA", "IV", base.merge(tr_s.rename("z_pre").reset_index(), on="gvkey", how="left"), pre + post, post, z="z_pre")

    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
