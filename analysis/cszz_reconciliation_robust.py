#!/usr/bin/env python3
"""
cszz_reconciliation_robust.py

Robustness for cszz_reconciliation.py. Since 2026-12-27 the paper uses it: the
text under Appendix Table tab:UserCost quotes the GILTI-exposure estimates
(build_draft_extras.py reads the copy written to paper/Inputs/tables).
Mirrors the checks in CSZZ (2026), Table 4:

  * finer industry x year effects: 2- and 3-digit SIC instead of the paper's
    7 industry groups;
  * drop likely profit shifters (CSZZ: >= 50% of foreign income in havens;
    we have no firm-level haven income, so two proxies):
      A. pre-TCJA foreign tax rate txfo/pifo below 5% (havens' effective rate
         is about 5% in CbCR, so most foreign income must sit in havens);
      B. any classic-haven subsidiary in Exhibit 21 (2013-15) and a pre-TCJA
         foreign rate below 13.125%;
  * drop utilities (SIC 49), per Gravelle and Marples.

Specification: the pooled real-activity DiD with our exposure and the CSZZ-style
loss-share and GILTI-exposure terms, each x post (the larger sample, without the
equipment share). Also an event study of GILTI exposure for log capex with
3-digit SIC x year effects, to see whether the pre-trend survives.

Writes data/analysis/output/cszz_reconciliation_robust.csv and the same file to
paper/Inputs/tables/cszz_reconciliation_robust.csv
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
import cszz_reconciliation as R  # noqa: E402

SUBS = ROOT / "data" / "analysis" / "output" / "subsidiary_footprint_panel.csv"
OUT = ROOT / "data" / "analysis" / "output" / "cszz_reconciliation_robust.csv"
PAPER_OUT = ROOT / "paper" / "Inputs" / "tables" / "cszz_reconciliation_robust.csv"


def fit(sub: pd.DataFrame, y: str, regs: list[str], ind_col: str) -> dict[str, tuple[float, float]]:
    dm = M.demean_ind_yr(sub, [y] + regs, ind_col=ind_col)
    mod, se = M._fit_cluster(dm[y].values, dm[regs].values, sub["gvkey"].values)
    return {r: (float(mod.params[i]), float(se[i])) for i, r in enumerate(regs)}


def foreign_rate() -> pd.Series:
    c = pd.read_csv(R.COMPUSTAT, usecols=["gvkey", "fyear", "txfo", "pifo"], low_memory=False).dropna(subset=["fyear"])
    c = c[c["fyear"].astype(int).isin(R.PRE)].drop_duplicates(["gvkey", "fyear"])
    g = c.groupby("gvkey")[["txfo", "pifo"]].sum()
    return pd.Series(np.where(g["pifo"] > 0, g["txfo"] / g["pifo"], np.nan), index=g.index, name="frate")


def classic_haven() -> pd.Series:
    s = pd.read_csv(SUBS, usecols=["gvkey", "report_year", "has_classic_haven_sub"], low_memory=False)
    s = s[s["report_year"].isin([2013, 2014, 2015])]
    s["gvkey"] = pd.to_numeric(s["gvkey"], errors="coerce")
    return s.groupby("gvkey")["has_classic_haven_sub"].max().rename("classic_haven")


def main() -> None:
    with contextlib.redirect_stdout(io.StringIO()):
        combined, long_df, extra = M.load_data()
        intl_pre = M.build_intl_pre(long_df)
        panel = M.build_panel(combined, extra, intl_pre)
    for col, src in [("log_capx", "comp_capx"), ("log_xrd", "comp_xrd"),
                     ("log_sale", "comp_sale"), ("log_emp", "comp_emp")]:
        panel[col] = np.where(panel[src] > 0, np.log(panel[src]), np.nan)
    sic = pd.to_numeric(panel["comp_sic"], errors="coerce")
    panel["sic2"] = (sic // 100).astype("Int64").astype(str)
    panel["sic3"] = (sic // 10).astype("Int64").astype(str)
    panel["sic2num"] = sic // 100

    Z = R.exposures()
    panel = panel.merge(Z.reset_index(), on="gvkey", how="left")
    panel = panel.merge(foreign_rate().reset_index(), on="gvkey", how="left")
    panel = panel.merge(classic_haven().reset_index(), on="gvkey", how="left")
    panel["shifter_A"] = (panel["frate"] < 0.05).fillna(False)
    panel["shifter_B"] = ((panel["classic_haven"] == 1) & (panel["frate"] < 0.13125)).fillna(False)

    firms = panel.drop_duplicates("gvkey")
    print(f"Firms {len(firms):,}; GILTI-exposed {int(firms.gilti_exp.sum())}")
    for s in ["shifter_A", "shifter_B"]:
        print(f"  {s}: {int(firms[s].sum())} firms; of GILTI-exposed: {int((firms[s] & (firms.gilti_exp == 1)).sum())}")
    print(f"  utilities (SIC 49): {int((firms.sic2num == 49).sum())} firms")

    variants = {
        "baseline (7 industries)": ("industry", lambda d: d),
        "SIC 2-digit x year": ("sic2", lambda d: d),
        "SIC 3-digit x year": ("sic3", lambda d: d),
        "drop shifters A (foreign rate < 5%)": ("industry", lambda d: d[~d["shifter_A"]]),
        "drop shifters B (classic haven + rate < 13.1%)": ("industry", lambda d: d[~d["shifter_B"]]),
        "drop utilities (SIC 49)": ("industry", lambda d: d[d["sic2num"] != 49]),
    }
    zs = ["loss_share", "gilti_exp"]
    rows = []
    for y in ["log_capx", "log_xrd", "log_sale", "log_emp"]:
        print(f"\n{y}")
        for name, (ind, filt) in variants.items():
            sub = panel[panel["recon_year"].isin(M.POOLED_YEARS) & panel[y].notna()
                        & panel["intl_pre"].notna() & panel[zs].notna().all(axis=1)
                        & panel[ind].notna()].copy()
            sub = filt(sub)
            post = sub["recon_year"].isin(M.POST_YEARS).astype(float)
            sub["D_intl"] = sub["intl_pre"] * post
            for z in zs:
                sub[f"D_{z}"] = sub[z] * post
            r = fit(sub, y, ["D_intl"] + [f"D_{z}" for z in zs], ind)
            n_g = int(sub.drop_duplicates("gvkey")["gilti_exp"].sum())
            for term, (b, s) in r.items():
                rows.append({"outcome": y, "variant": name, "term": term[2:], "coef": 100 * b, "se": 100 * s,
                             "n": len(sub), "firms": sub["gvkey"].nunique(), "gilti_firms": n_g})
            print(f"  {name:46s} firms {sub.gvkey.nunique():5d} (GILTI {n_g:3d})  "
                  f"intl {100*r['D_intl'][0]:+.2f} ({100*r['D_intl'][1]:.2f})  "
                  f"gilti {100*r['D_gilti_exp'][0]:+.1f} ({100*r['D_gilti_exp'][1]:.1f})  "
                  f"loss {100*r['D_loss_share'][0]:+.1f} ({100*r['D_loss_share'][1]:.1f})")

    # event study of GILTI exposure, log capex and log employment, 3-digit SIC x year
    yrs = [t for t in M.EVENT_YEARS if t != 2016]
    for y in ["log_capx", "log_emp"]:
        for ind in ["industry", "sic3"]:
            sub = panel[panel["recon_year"].isin(M.EVENT_YEARS) & panel[y].notna() & panel["intl_pre"].notna()
                        & panel["gilti_exp"].notna() & panel[ind].notna()].copy()
            regs = []
            for t in yrs:
                sub[f"g{t}"] = sub["gilti_exp"] * (sub["recon_year"] == t)
                sub[f"x{t}"] = sub["intl_pre"] * (sub["recon_year"] == t)
                regs += [f"g{t}", f"x{t}"]
            r = fit(sub, y, regs, ind)
            for t in yrs:
                rows.append({"outcome": y, "variant": f"event study, {ind} x year", "term": f"gilti_{t}",
                             "coef": 100 * r[f"g{t}"][0], "se": 100 * r[f"g{t}"][1],
                             "n": len(sub), "firms": sub["gvkey"].nunique(), "gilti_firms": np.nan})
            print(f"\nevent study {y}, {ind}:", "  ".join(f"{t}:{100*r[f'g{t}'][0]:+.0f}({100*r[f'g{t}'][1]:.0f})" for t in yrs))
    pd.DataFrame(rows).to_csv(OUT, index=False)
    pd.DataFrame(rows).to_csv(PAPER_OUT, index=False)
    print(f"\nwrote {OUT}\nwrote {PAPER_OUT}")


if __name__ == "__main__":
    main()
