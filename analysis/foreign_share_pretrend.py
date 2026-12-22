#!/usr/bin/env python3
"""
foreign_share_pretrend.py

Exploratory (not used by the paper). Pre-trend tests for the foreign profit
share with exposure measured BEFORE the pre-period, so that mean reversion in
the pre-period cannot hide or create a trend.

For each exposure window: event study of the foreign share (pp) on
exposure x year (reference 2016), a joint test of the pre-coefficients, a
linear pre-trend slope (pre years only), the pooled DiD, and the pooled DiD
net of the extrapolated linear pre-trend.
Panel, estimator and construction A as identification_checks.py.
Writes data/analysis/output/foreign_share_pretrend.csv and, year by year,
foreign_share_pretrend_es.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import build_pre_tcja_placebo_windows as plc
import identification_checks as ic

OUT = ic.OUTDIR / "foreign_share_pretrend.csv"
OUT_ES = ic.OUTDIR / "foreign_share_pretrend_es.csv"  # event-study coefficients by year
r = lambda a, b: list(range(a, b + 1))  # noqa: E731
POST = r(2019, 2022)


def est(sub, y, X):
    dm = plc.demean_ind_yr(sub, [y] + X)
    yv, Xv = dm[y].values, dm[X].values
    A = np.linalg.inv(Xv.T @ Xv)
    b = A @ (Xv.T @ yv)
    u = yv - Xv @ b
    S = np.zeros((len(X), len(X)))
    for _, idx in pd.Series(np.arange(len(sub))).groupby(sub["gvkey"].values):
        s = Xv[idx.values].T @ u[idx.values]
        S += np.outer(s, s)
    return b, A @ S @ A.T


def main() -> None:
    combined, long_df, pi = plc.load_inputs()
    wide = plc.build_channels(long_df)
    rows, es_rows = [], []
    designs = [("paper: exposure 2013-16", r(2013, 2016), r(2013, 2016)),
               ("exposure 2010-12", r(2010, 2012), r(2013, 2016)),
               ("exposure 2009-12", r(2009, 2012), r(2013, 2016)),
               ("exposure 2007-10, pre 2011-16", r(2007, 2010), r(2011, 2016)),
               ("exposure 2005-08, pre 2009-16", r(2005, 2008), r(2009, 2016))]
    for label, expw, pre in designs:
        panel = plc.build_panel(combined, pi, wide, plc.build_treatment(wide, expw), pre, POST)
        panel["y"] = 100 * panel["foreign_share"]
        sub = panel[panel["recon_year"].isin(pre + POST) & panel["y"].notna()].copy()
        g = sub["gvkey"].nunique()
        # event study
        yrs = [t for t in pre + POST if t != 2016]
        X = []
        for t in yrs:
            sub[f"d{t}"] = sub["intl_pre"] * (sub["recon_year"] == t)
            X.append(f"d{t}")
        b, V = est(sub, "y", X)
        k = [i for i, t in enumerate(yrs) if t < 2016]
        bp, Vp = b[k], V[np.ix_(k, k)]
        wald = float(bp @ np.linalg.inv(Vp) @ bp)
        p_joint = 1 - stats.chi2.cdf(wald, len(k))
        es = "  ".join(f"{t}:{b[i]:+.2f}({np.sqrt(V[i,i]):.2f})" for i, t in enumerate(yrs))
        # linear pre-trend, pre years only
        sp = sub[sub["recon_year"].isin(pre)].copy()
        sp["tr"] = sp["intl_pre"] * (sp["recon_year"] - 2016)
        bt, Vt = est(sp, "y", ["tr"])
        slope, se_s = float(bt[0]), float(np.sqrt(Vt[0, 0]))
        # pooled DiD, and DiD with an exposure-specific linear trend
        sub["D"] = sub["intl_pre"] * sub["recon_year"].isin(POST)
        bd, Vd = est(sub, "y", ["D"])
        sub["T"] = sub["intl_pre"] * (sub["recon_year"] - 2016)
        b2, V2 = est(sub, "y", ["D", "T"])
        print(f"\n{label}  [{g} firms]")
        print(f"  event study: {es}")
        print(f"  joint test of pre-coefficients: chi2({len(k)}) = {wald:.2f}, p = {p_joint:.2f}")
        print(f"  linear pre-trend per year: {slope:+.3f} ({se_s:.3f}), t = {slope/se_s:.2f}")
        print(f"  pooled DiD: {bd[0]:+.3f} ({np.sqrt(Vd[0,0]):.3f});  with exposure-specific trend: "
              f"{b2[0]:+.3f} ({np.sqrt(V2[0,0]):.3f}), trend {b2[1]:+.3f} ({np.sqrt(V2[1,1]):.3f})")
        for i, t in enumerate(yrs):
            es_rows.append({"design": label, "year": t, "coef": b[i], "se": float(np.sqrt(V[i, i])), "firms": g})
        rows.append({"design": label, "firms": g, "p_joint_pre": p_joint, "pre_slope": slope, "pre_slope_se": se_s,
                     "did": bd[0], "did_se": np.sqrt(Vd[0, 0]), "did_trend_adj": b2[0], "did_trend_adj_se": np.sqrt(V2[0, 0])})
    pd.DataFrame(rows).to_csv(OUT, index=False)
    pd.DataFrame(es_rows).to_csv(OUT_ES, index=False)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
