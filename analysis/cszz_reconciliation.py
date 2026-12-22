#!/usr/bin/env python3
"""
cszz_reconciliation.py

Exploratory (not used by the paper). Reconciles our beta_Real = 0 with
Chodorow-Reich, Smith, Zidar and Zwick (2024), who find large investment
responses to firm-level changes in the user cost of capital.

Adds CSZZ-style user-cost exposures, each interacted with post, to the paper's
pooled real-activity DiD (same panel and estimator as
paper/Inputs/tables/build_real_activity_log_table.py, "all" sample):

    y_it = a_i + l_{j(i)t} + b (xbar_i x post_t) + sum_k g_k (Z_ki x post_t) + e_it

Pre-TCJA (2013-16 firm averages) exposures Z_k, from Compustat:
  equip_share   machinery & equipment / (M&E + buildings): fatp / (fatp + fatb).
                Bonus depreciation favoured equipment, so equipment-heavy firms
                got a larger cut in the user cost (CSZZ's main source of variation).
  loss_share    share of pre years with a tax-loss carryforward (tlcf > 0).
                Loss firms gained less from the rate cut.
  gilti_exp     1 if the firm's pre-TCJA foreign income was low-taxed
                (txfo/pifo < 13.125%) and exceeded a 10% return on foreign
                tangible capital (pifo > 0.1 x foreign PP&E from geographic
                segments; rate condition only when segment PP&E is missing).
                Proxy for exposure to GILTI's QBAI incentive.

Outcomes: logs (x100) of capex, R&D, sales, employment (as in Table 9); log
foreign PP&E and the foreign PP&E share from geographic segments, to look for
CSZZ's foreign-capital response.

Every specification for an outcome is run on the same firm-years: firms with
all three exposures and the treatment observed.

Writes data/analysis/output/cszz_reconciliation.csv
"""

from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import build_real_activity_dynamics as M  # noqa: E402

PANEL_BASE = ROOT / "data" / "analysis" / "output" / "tax_reconciliation_panel_base.csv"
COMPUSTAT = ROOT / "data" / "original" / "compustat_data.csv"
CAPLOC = ROOT / "data" / "analysis" / "output" / "capital_location_panel.csv"
OUT = ROOT / "data" / "analysis" / "output" / "cszz_reconciliation.csv"
PRE = list(range(2013, 2017))


def exposures() -> pd.DataFrame:
    c = pd.read_csv(COMPUSTAT, usecols=["gvkey", "fyear", "fatp", "fatb", "tlcf", "txfo", "pifo"],
                    low_memory=False).dropna(subset=["fyear"])
    c["fyear"] = c["fyear"].astype(int)
    c = c[c["fyear"].isin(PRE)].drop_duplicates(["gvkey", "fyear"])
    tot = c["fatp"] + c["fatb"]
    c["eq"] = np.where((c["fatp"] >= 0) & (c["fatb"] >= 0) & (tot > 0), c["fatp"] / tot, np.nan)
    c["loss"] = np.where(c["tlcf"].notna(), (c["tlcf"] > 0).astype(float), np.nan)
    g = c.groupby("gvkey").agg(equip_share=("eq", "mean"), loss_share=("loss", "mean"),
                               txfo=("txfo", "sum"), pifo=("pifo", "sum"))
    loc = pd.read_csv(CAPLOC, usecols=["gvkey", "recon_year", "foreign_geo_ppents"])
    fppe = loc[loc["recon_year"].isin(PRE)].groupby("gvkey")["foreign_geo_ppents"].mean()
    g = g.join(fppe.rename("fppe"))
    rate = np.where(g["pifo"] > 0, g["txfo"] / g["pifo"], np.nan)
    low = rate < 0.13125
    above_qbai = np.where(g["fppe"].notna() & (g["fppe"] > 0), g["pifo"] > 0.1 * 4 * g["fppe"], True)
    # pifo, txfo are 4-year sums; fppe is a mean, so compare with 4 x 10% of it
    g["gilti_exp"] = np.where(np.isnan(rate), 0.0, (low & above_qbai).astype(float))
    # firms with no foreign income: not GILTI-exposed
    g["equip_share"] = (g["equip_share"] - g["equip_share"].mean()) / g["equip_share"].std()
    return g[["equip_share", "loss_share", "gilti_exp"]]


def fit(sub: pd.DataFrame, outcome: str, regs: list[str]) -> dict[str, tuple[float, float]]:
    dm = M.demean_ind_yr(sub, [outcome] + regs)
    mod, se = M._fit_cluster(dm[outcome].values, dm[regs].values, sub["gvkey"].values)
    return {r: (float(mod.params[i]), float(se[i])) for i, r in enumerate(regs)}


def main() -> None:
    with contextlib.redirect_stdout(io.StringIO()):
        combined, long_df, extra = M.load_data()
        intl_pre = M.build_intl_pre(long_df)
        panel = M.build_panel(combined, extra, intl_pre)
    for col, src in [("log_capx", "comp_capx"), ("log_xrd", "comp_xrd"),
                     ("log_sale", "comp_sale"), ("log_emp", "comp_emp")]:
        panel[col] = np.where(panel[src] > 0, np.log(panel[src]), np.nan)
    loc = pd.read_csv(CAPLOC, usecols=["gvkey", "recon_year", "foreign_geo_ppents", "foreign_ppe_share"])
    panel = panel.merge(loc, on=["gvkey", "recon_year"], how="left")
    panel["log_fppe"] = np.where(panel["foreign_geo_ppents"] > 0, np.log(panel["foreign_geo_ppents"]), np.nan)
    panel["fppe_share"] = panel["foreign_ppe_share"]

    Z = exposures()
    panel = panel.merge(Z.reset_index(), on="gvkey", how="left")
    print("Exposure coverage among panel firms:")
    firms = panel.drop_duplicates("gvkey")
    for z in Z.columns:
        print(f"  {z:12s} {firms[z].notna().mean():.0%} of {len(firms):,} firms;"
              f" corr with intl_pre {firms[[z, 'intl_pre']].corr().iloc[0, 1]:+.2f}")

    outcomes = [("log_capx", 100), ("log_xrd", 100), ("log_sale", 100), ("log_emp", 100),
                ("log_fppe", 100), ("fppe_share", 100)]
    zs = ["equip_share", "loss_share", "gilti_exp"]
    rows = []
    for y, sc in outcomes:
        sub = panel[panel["recon_year"].isin(M.POOLED_YEARS) & panel[y].notna()
                    & panel["intl_pre"].notna() & panel[zs].notna().all(axis=1)].copy()
        post = sub["recon_year"].isin(M.POST_YEARS).astype(float)
        sub["D_intl"] = sub["intl_pre"] * post
        for z in zs:
            sub[f"D_{z}"] = sub[z] * post
        specs = {"intl only": ["D_intl"],
                 "CSZZ only": [f"D_{z}" for z in zs],
                 "joint": ["D_intl"] + [f"D_{z}" for z in zs]}
        print(f"\n{y}: {len(sub):,} firm-years, {sub['gvkey'].nunique():,} firms")
        for name, regs in specs.items():
            res = fit(sub, y, regs)
            line = []
            for r, (b, s) in res.items():
                rows.append({"outcome": y, "spec": name, "term": r, "coef": sc * b, "se": sc * s,
                             "n": len(sub), "firms": sub["gvkey"].nunique()})
                line.append(f"{r[2:]} {sc*b:+.3f} ({sc*s:.3f})")
            print(f"  {name:10s} " + "  ".join(line))
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
