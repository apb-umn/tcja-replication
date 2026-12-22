#!/usr/bin/env python3
"""
identification_checks.py

Exploratory (not used by the paper). Runs the open identification checks listed
in the vault note "TCJA identification":

  1. exposure measured outside the pre-period (and an IV version), with the
     same construction at a fake reform date;
  2. finer industry-by-year effects (2- and 3-digit SIC);
  3. balanced panel and attrition by exposure;
  4. firms with Irish / double-Irish structures (Exhibit 21), and timing;
  5. influence of the most exposed firms, largest firms, and single industries;
  6. real activity in logs on the 2019-2024 window and without 2020.

Tax and profit-location outcomes reuse the panel and estimator of
build_pre_tcja_placebo_windows.py (treatment construction A). Real-activity
outcomes reuse build_real_activity_dynamics.py as in Table 9 ("all" sample).

Writes data/analysis/output/identification_checks.csv
"""

from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_cluster

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import build_pre_tcja_placebo_windows as plc  # noqa: E402
import build_real_activity_dynamics as M  # noqa: E402

OUTDIR = ROOT / "data" / "analysis" / "output"
OUT = OUTDIR / "identification_checks.csv"
SUBS = OUTDIR / "subsidiary_footprint_panel.csv"
COMPUSTAT = ROOT / "data" / "original" / "compustat_data.csv"
PANEL_BASE = OUTDIR / "tax_reconciliation_panel_base.csv"

PRE = list(range(2013, 2017))
POST = list(range(2019, 2023))
TAX = [("International", 1.0), ("etr_w", 1.0), ("foreign_share", 100.0)]
REAL = ["log_capx", "log_xrd", "log_sale", "log_emp", "log_pi", "log_pifo", "log_pidom"]

ROWS: list[dict] = []


def gv(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").astype("Int64")


def reg(sub: pd.DataFrame, y: str, regs: list[str], ind_col: str = "industry"):
    dm = plc.demean_ind_yr(sub, [y] + regs, ind_col=ind_col)
    mod = OLS(dm[y].values, dm[regs].values).fit()
    se = np.sqrt(np.diag(np.atleast_2d(cov_cluster(mod, sub["gvkey"].values))))
    return mod.params, se


def did(panel, y, years, post, ind_col="industry", extra=None, treat="intl_pre"):
    """Pooled DiD; `extra` maps a name to a firm-level column interacted with
    post (and, if listed in `triple`, with exposure x post)."""
    sub = panel[panel["recon_year"].isin(years) & panel[y].notna() & panel[treat].notna()].copy()
    p = sub["recon_year"].isin(post).astype(float)
    sub["_D"] = sub[treat] * p
    regs = ["_D"]
    for name, col in (extra or {}).items():
        sub[name] = col(sub, p)
        regs.append(name)
    sub = sub.dropna(subset=regs)
    b, se = reg(sub, y, regs, ind_col)
    return dict(zip(regs, zip(b, se))), len(sub), sub["gvkey"].nunique()


def add(check, spec, outcome, term, b, se, n, g, scale=1.0, note=""):
    ROWS.append({"check": check, "spec": spec, "outcome": outcome, "term": term,
                 "coef": scale * b, "se": scale * se, "n": n, "firms": g, "note": note})


def tax_block(check, spec, panel, years=PRE + POST, post=POST, ind_col="industry", show=True):
    line = []
    for y, sc in TAX:
        res, n, g = did(panel, y, years, post, ind_col)
        b, se = res["_D"]
        add(check, spec, y, "exposure x post", b, se, n, g, sc)
        line.append(f"{y} {sc*b:+.3f} ({sc*se:.3f}) [{g}]")
    if show:
        print(f"  {spec:<44s} " + "   ".join(line), flush=True)


def iv(panel, y, years, post, z="z_pre", d="intl_pre"):
    sub = panel[panel["recon_year"].isin(years) & panel[y].notna()
                & panel[d].notna() & panel[z].notna()].copy()
    p = sub["recon_year"].isin(post).astype(float)
    sub["_D"], sub["_Z"] = sub[d] * p, sub[z] * p
    dm = plc.demean_ind_yr(sub, [y, "_D", "_Z"])
    yv, dv, zv = dm[y].values, dm["_D"].values, dm["_Z"].values
    fs = (zv @ dv) / (zv @ zv)
    b = (zv @ yv) / (zv @ dv)
    u = yv - b * dv
    s = pd.Series(zv * u).groupby(sub["gvkey"].values).sum()
    se = np.sqrt((s ** 2).sum()) / abs(zv @ dv)
    return b, se, fs, len(sub), sub["gvkey"].nunique()


# ───────────────────────────────────────────────────────── tax and location
def tax_checks() -> None:
    combined, long_df, pi = plc.load_inputs()
    wide = plc.build_channels(long_df)
    T = lambda yrs: plc.build_treatment(wide, yrs)  # noqa: E731
    P = lambda tr, pre, post: plc.build_panel(combined, pi, wide, tr, pre, post)  # noqa: E731

    base = P(T(PRE), PRE, POST)
    print("\n0. Baseline (exposure 2013-16, pre 2013-16, post 2019-22)")
    tax_block("0 baseline", "baseline", base)

    # 1. exposure outside the pre-period
    print("\n1. Exposure measured outside the pre-period")
    r3 = lambda a, b: list(range(a, b + 1))  # noqa: E731
    tax_block("1 out-of-window", "exp 2011-13, pre 2014-16, post 2019-22",
              P(T(r3(2011, 2013)), r3(2014, 2016), POST), r3(2014, 2016) + POST)
    tax_block("1 out-of-window", "exp 2009-12, pre 2013-16, post 2019-22",
              P(T(r3(2009, 2012)), PRE, POST))
    tax_block("1 out-of-window", "FAKE: exp 2007-09, pre 2010-12, post 2013-16",
              P(T(r3(2007, 2009)), r3(2010, 2012), PRE), r3(2010, 2012) + PRE, PRE)
    tax_block("1 out-of-window", "FAKE: exp 2005-08, pre 2009-12, post 2013-16",
              P(T(r3(2005, 2008)), r3(2009, 2012), PRE), r3(2009, 2012) + PRE, PRE)
    tax_block("1 out-of-window", "FAKE in-window: exp=pre 2009-12, post 2013-16",
              P(T(r3(2009, 2012)), r3(2009, 2012), PRE), r3(2009, 2012) + PRE, PRE)

    z = T(r3(2009, 2012)).rename("z_pre")
    pz = base.merge(z.reset_index(), on="gvkey", how="left")
    print("  IV: exposure 2013-16 instrumented with exposure 2009-12 (same firms: OLS, then IV)")
    tax_block("1 IV", "OLS on IV sample", pz[pz["z_pre"].notna()])
    line = []
    for y, sc in TAX:
        b, se, fs, n, g = iv(pz, y, PRE + POST, POST)
        add("1 IV", "IV, instrument = exposure 2009-12", y, "exposure x post", b, se, n, g, sc,
            note=f"first stage {fs:.3f}")
        line.append(f"{y} {sc*b:+.3f} ({sc*se:.3f}) [{g}] fs={fs:.2f}")
    print(f"  {'IV':<44s} " + "   ".join(line))
    # fake-date IV: exposure 2009-12 instrumented with 2005-08, post 2013-16
    fk = P(T(r3(2009, 2012)), r3(2009, 2012), PRE).merge(
        T(r3(2005, 2008)).rename("z_pre").reset_index(), on="gvkey", how="left")
    line = []
    for y, sc in TAX:
        b, se, fs, n, g = iv(fk, y, r3(2009, 2012) + PRE, PRE)
        add("1 IV", "FAKE IV: exp 2009-12 by 2005-08, post 2013-16", y, "exposure x post",
            b, se, n, g, sc, note=f"first stage {fs:.3f}")
        line.append(f"{y} {sc*b:+.3f} ({sc*se:.3f}) [{g}] fs={fs:.2f}")
    print(f"  {'FAKE IV (reform 2013)':<44s} " + "   ".join(line))

    # 2. finer industries
    print("\n2. Finer industry-by-year effects")
    sic = pd.to_numeric(base["comp_sic"], errors="coerce")
    base["sic2"] = (sic // 100).astype("Int64").astype(str)
    base["sic3"] = (sic // 10).astype("Int64").astype(str)
    for col in ("sic2", "sic3"):
        cells = base.drop_duplicates("gvkey")[col].value_counts()
        multi = base[base[col].map(cells) >= 2]
        print(f"  {col}: {len(cells)} industries, {int((cells >= 2).sum())} with 2+ firms,"
              f" {multi['gvkey'].nunique()} firms in them")
        tax_block("2 finer industries", f"{col} x year", multi, ind_col=col)

    # 3. balanced panel and attrition
    print("\n3. Balanced panel and attrition")
    cnt = base[base["recon_year"].isin(PRE + POST)].groupby("gvkey")["recon_year"].nunique()
    tax_block("3 balance", "all 8 years present", base[base["gvkey"].isin(cnt[cnt == 8].index)])
    attrition(combined, T(PRE))

    # 4. Irish structures
    print("\n4. Irish structures (Exhibit 21, 2013-16)")
    s = pd.read_csv(SUBS, usecols=["gvkey", "report_year", "has_country_ireland",
                                   "has_country_bermuda", "has_country_cayman",
                                   "has_country_netherlands"], low_memory=False)
    s = s[s["report_year"].isin(PRE)]
    f = s.groupby("gvkey").max()
    f["irish"] = f["has_country_ireland"].astype(float)
    f["dbl_irish"] = ((f["has_country_ireland"] == 1)
                      & ((f["has_country_bermuda"] == 1) | (f["has_country_cayman"] == 1))).astype(float)
    f.index = gv(pd.Series(f.index)).values
    b4 = base.copy()
    b4["_g"] = gv(b4["gvkey"])
    b4 = b4.merge(f[["irish", "dbl_irish"]], left_on="_g", right_index=True, how="left")
    firms = b4.drop_duplicates("gvkey")
    print(f"  Exhibit 21 matched for {firms['irish'].notna().sum()} of {len(firms)} firms;"
          f" Irish subsidiary {int(firms['irish'].sum())}, Irish + Bermuda/Cayman {int(firms['dbl_irish'].sum())}")
    for flag in ("irish", "dbl_irish"):
        e = firms[firms[flag].notna()]
        print(f"    mean exposure: {flag}=1 {e.loc[e[flag]==1,'intl_pre'].mean():+.2f},"
              f" {flag}=0 {e.loc[e[flag]==0,'intl_pre'].mean():+.2f}")
    m = b4[b4["irish"].notna()]
    tax_block("4 Irish", "Exhibit 21 sample", m)
    tax_block("4 Irish", "drop firms with an Irish subsidiary", m[m["irish"] == 0])
    tax_block("4 Irish", "drop Irish + Bermuda/Cayman firms", m[m["dbl_irish"] == 0])
    long = P(T(PRE), PRE, list(range(2019, 2025)))
    long["_g"] = gv(long["gvkey"])
    long = long.merge(f[["irish", "dbl_irish"]], left_on="_g", right_index=True, how="left")
    long = long[long["irish"].notna()]
    yrs = PRE + list(range(2019, 2025))
    for flag in ("irish", "dbl_irish"):
        for y, sc in TAX:
            sub = long[long["recon_year"].isin(yrs) & long[y].notna()].copy()
            e = sub["recon_year"].isin([2019, 2020]).astype(float)
            l = sub["recon_year"].isin([2021, 2022, 2023, 2024]).astype(float)
            sub["D_early"], sub["D_late"] = sub["intl_pre"] * e, sub["intl_pre"] * l
            sub["F_early"], sub["F_late"] = sub[flag] * e, sub[flag] * l
            sub["DF_early"], sub["DF_late"] = sub["D_early"] * sub[flag], sub["D_late"] * sub[flag]
            regs = ["D_early", "D_late", "DF_early", "DF_late", "F_early", "F_late"]
            b, se = reg(sub, y, regs)
            for i, r in enumerate(regs[:4]):
                add("4 Irish timing", f"flag = {flag}", y, r, b[i], se[i], len(sub),
                    sub["gvkey"].nunique(), sc)
            print(f"  {flag:<9s} {y:<14s} others 2019-20 {sc*b[0]:+.3f} ({sc*se[0]:.3f}),"
                  f" 2021-24 {sc*b[1]:+.3f} ({sc*se[1]:.3f}); extra for flagged:"
                  f" 2019-20 {sc*b[2]:+.3f} ({sc*se[2]:.3f}), 2021-24 {sc*b[3]:+.3f} ({sc*se[3]:.3f})")

    # 5. influence
    print("\n5. Influence")
    firms = base.drop_duplicates("gvkey").set_index("gvkey")
    order = firms["intl_pre"].sort_values()
    for k in (10, 25, 50):
        tax_block("5 influence", f"drop {k} most exposed firms", base[~base["gvkey"].isin(order.index[:k])])
    p5, p95 = order.quantile([0.05, 0.95])
    tax_block("5 influence", f"exposure within p5-p95 [{p5:.1f}, {p95:.1f}]",
              base[base["intl_pre"].between(p5, p95)])
    tax_block("5 influence", "exposed firms only (exposure < 0)", base[base["intl_pre"] < 0])
    size = base[base["recon_year"].isin(PRE)].groupby("gvkey")["comp_sale"].mean().sort_values(ascending=False)
    for k in (25, 100):
        tax_block("5 influence", f"drop {k} largest firms by pre sales", base[~base["gvkey"].isin(size.index[:k])])
    for ind in sorted(base["industry"].unique()):
        tax_block("5 leave one industry out", f"without {ind}", base[base["industry"] != ind])
    # leave one firm out, among the 40 most exposed and the 40 largest
    cand = list(dict.fromkeys(list(order.index[:40]) + list(size.index[:40])))
    for y, sc in TAX:
        full = did(base, y, PRE + POST, POST)[0]["_D"][0]
        vals = []
        for g in cand:
            vals.append(did(base[base["gvkey"] != g], y, PRE + POST, POST)[0]["_D"][0])
        vals = sc * np.array(vals)
        add("5 leave one firm out", f"{len(cand)} candidate firms", y, "min", vals.min(), np.nan, 0, 0)
        add("5 leave one firm out", f"{len(cand)} candidate firms", y, "max", vals.max(), np.nan, 0, 0)
        print(f"  leave-one-firm-out ({len(cand)} firms) {y:<14s} full {sc*full:+.3f},"
              f" range [{vals.min():+.3f}, {vals.max():+.3f}]")

    # 6a. COVID year
    print("\n6a. Without 2020")
    tax_block("6 no 2020", "post 2019, 2021, 2022", base, years=PRE + [2019, 2021, 2022], post=[2019, 2021, 2022])


def attrition(combined: pd.DataFrame, tr: pd.Series) -> None:
    c = combined.copy()
    c["industry"] = c["comp_sic"].apply(plc.industry)
    c = c[(c["industry"] != "Finance")]
    prof = c[c["comp_pi"] > 1]
    npre = prof[prof["recon_year"].isin(PRE)].groupby("gvkey")["recon_year"].nunique()
    npost = prof[prof["recon_year"].isin(POST)].groupby("gvkey")["recon_year"].nunique()
    anypost = c[c["recon_year"].isin(POST)].groupby("gvkey")["recon_year"].nunique()
    d = pd.DataFrame({"intl_pre": tr}).join(npre.rename("npre"), how="inner")
    d = d[d["npre"] >= 2]
    d["in_sample"] = (npost.reindex(d.index).fillna(0) >= 2).astype(float)
    d["has_table"] = (anypost.reindex(d.index).fillna(0) >= 1).astype(float)
    comp = pd.read_csv(COMPUSTAT, usecols=["gvkey", "fyear"], low_memory=False).dropna()
    alive = set(comp.loc[comp["fyear"].between(2019, 2022), "gvkey"].map(lambda x: int(x)))
    d["in_compustat"] = [float(int(g) in alive) for g in d.index]
    d["industry"] = c.drop_duplicates("gvkey").set_index("gvkey")["industry"].reindex(d.index)
    print(f"  {len(d)} firms eligible in 2013-16; in estimation sample {d['in_sample'].mean():.1%};"
          f" any table 2019-22 {d['has_table'].mean():.1%}; in Compustat 2019-22 {d['in_compustat'].mean():.1%}")
    d["exposed"] = d["intl_pre"] < 0
    print("  survival by exposure group (in sample / in Compustat):")
    bins = pd.cut(d["intl_pre"], [-np.inf, -5, -1, -1e-9, np.inf], labels=["<= -5", "-5 to -1", "-1 to 0", ">= 0"])
    for k, g in d.groupby(bins, observed=True):
        print(f"    {k:<9s} n={len(g):>5}  {g['in_sample'].mean():.1%} / {g['in_compustat'].mean():.1%}")
    for y in ("in_sample", "in_compustat"):
        dm = d[[y, "intl_pre"]] - d.groupby("industry")[[y, "intl_pre"]].transform("mean")
        mod = OLS(dm[y].values, dm[["intl_pre"]].values).fit(cov_type="HC1")
        add("3 attrition", "LPM, industry effects", y, "exposure (per pp)", mod.params[0], mod.bse[0],
            len(d), len(d), 100.0)
        print(f"  P({y}) on exposure, industry effects: {100*mod.params[0]:+.3f} pp per pp ({100*mod.bse[0]:.3f})")


# ───────────────────────────────────────────────────────────── real activity
def real_checks() -> None:
    M.EVENT_YEARS = list(range(2011, 2025))
    with contextlib.redirect_stdout(io.StringIO()):
        combined, long_df, extra = M.load_data()
        intl_pre = M.build_intl_pre(long_df)
        panel = M.build_panel(combined, extra, intl_pre)
    pi = pd.read_csv(PANEL_BASE, usecols=["gvkey", "recon_year", "comp_pidom", "comp_pifo"],
                     low_memory=False).drop_duplicates(["gvkey", "recon_year"])
    panel = panel.merge(pi, on=["gvkey", "recon_year"], how="left")
    for col in REAL:
        src = "comp_" + col[4:]
        panel[col] = np.where(panel[src] > 0, np.log(panel[src]), np.nan)
    sic = pd.to_numeric(panel["comp_sic"], errors="coerce")
    panel["sic2"] = (sic // 100).astype("Int64").astype(str)
    panel["sic3"] = (sic // 10).astype("Int64").astype(str)
    prof = panel[panel.assign(ok=panel["comp_pi"] > 1).groupby("gvkey")["ok"].transform("all")]
    order = panel.drop_duplicates("gvkey").set_index("gvkey")["intl_pre"].sort_values()

    specs = [
        ("baseline 2019-22", panel, PRE + POST, POST, "industry"),
        ("post 2019-24", panel, PRE + list(range(2019, 2025)), list(range(2019, 2025)), "industry"),
        ("post 2022-24", panel, PRE + [2022, 2023, 2024], [2022, 2023, 2024], "industry"),
        ("post 2019, 2021, 2022 (no 2020)", panel, PRE + [2019, 2021, 2022], [2019, 2021, 2022], "industry"),
        ("sic2 x year", panel, PRE + POST, POST, "sic2"),
        ("sic3 x year", panel, PRE + POST, POST, "sic3"),
        ("drop 25 most exposed", panel[~panel["gvkey"].isin(order.index[:25])], PRE + POST, POST, "industry"),
        ("always-profitable firms, 2019-24", prof, PRE + list(range(2019, 2025)), list(range(2019, 2025)), "industry"),
    ]
    print("\n6b. Real activity, logs x 100 per pp of exposure")
    print(f"  {'spec':<34s}" + "".join(f"{c[4:]:>16s}" for c in REAL))
    for name, frame, years, post, ind in specs:
        line = []
        for y in REAL:
            res, n, g = did(frame, y, years, post, ind)
            b, se = res["_D"]
            add("6 real activity", name, y, "exposure x post", b, se, n, g, 100.0)
            line.append(f"{100*b:+.2f} ({100*se:.2f})")
        print(f"  {name:<34s}" + "".join(f"{s:>16s}" for s in line), flush=True)


if __name__ == "__main__":
    tax_checks()
    real_checks()
    pd.DataFrame(ROWS).to_csv(OUT, index=False)
    print(f"\nwrote {OUT}")
