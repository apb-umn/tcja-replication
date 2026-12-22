#!/usr/bin/env python3
"""
build_gilti_elasticity.py

Exploratory (not used by the paper). Backs out the elasticity of shifted
profit with respect to the U.S.-haven tax gap, eta, from the GILTI line of
the reconciliation. Notes: vault TCJA/TCJA shifting elasticity.md.

Model. Concealment cost proportional to S^eps gives S ~ gap^eta with
eta = 1/(eps-1); the paper's quadratic cost is eta = 1. With R the
post-to-pre ratio of haven gaps, a fraction R^eta of shifted profit stays
abroad. Per unit of pre-TCJA exposure:

    beta_Share = (1 - R^eta) S_pre          shifted profit that came home
    beta_GILTI = -addon * R^eta S_pre       GILTI paid on profit that stayed

so |beta_GILTI| / (addon * beta_Share) = R^eta / (1 - R^eta), which pins
eta without knowing S_pre. Statutory GILTI: addon = max(0, .105 - .8 tau_h).

Sample and regression are the Section 4 baseline (foreign-profit-share
sample, pooled DiD with firm and industry-year FE), built with the same
code as build_section4_same_sample.py. Fine reconciliation categories from
long.pkl enter as outcomes; missing lines are zero; values clipped at
+/-WIN_CH like the channels.

Outcome variants for the GILTI line:
  gilti        GILTI rows only (gross for most filers; ~18% say "net").
  gilti_ftc    GILTI plus post-TCJA foreign-tax-credit rows. Pre-TCJA FTC
               rows are set to zero: they are credits on repatriated
               dividends under the old regime, and a DiD on them mixes the
               end of that regime into the GILTI offset.
  us_on_for    GILTI plus "U.S. tax on foreign earnings"-type rows that the
               classifier files under the foreign rate differential or
               OTHER (GILTI reported without the word). DiD, so pre-TCJA
               Subpart F-type rows are differenced out.
Subsamples: all share-sample firms; firms that report a GILTI line at least
once post-TCJA (selected on the outcome: read as a bound, and as the firms
for which statutory GILTI binds); and the complement.

Writes data/analysis/output/gilti_elasticity.csv
"""

import os
import re
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import brentq

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import build_substitution_real_outcomes as real                    # noqa: E402
import capex_location_test as clt                                   # noqa: E402
from build_section4_same_sample import did_slopes, resample         # noqa: E402

warnings.filterwarnings("ignore")

ROOT_DIR = os.path.dirname(SCRIPT_DIR)
COMPUSTAT = os.path.join(ROOT_DIR, "data", "original", "compustat_data.csv")
OUT_CSV = os.path.join(ROOT_DIR, "data", "analysis", "output", "gilti_elasticity.csv")
B_BOOT = 299
SEED = 20261109

TAU_D_PRE, TAU_D_POST = 0.35, 0.21
TAU_H_GRID = (0.00, 0.05, 0.10)

BURIED = re.compile(
    r"u\.?\s?s\.?\s+(minimum\s+)?tax(es)?\s+on\s+(foreign|non[- ]?u|international)|"
    r"federal\s+tax\s+on\s+foreign|foreign\s+income\s+taxed\s+in\s+the\s+u|"
    r"foreign\s+income\s+inclusions?|taxable\s+foreign\s+inclusions?|"
    r"global\s+minimum\s+tax|foreign\s+minimum\s+tax|minimum\s+tax\s+on\s+foreign",
    re.I)
# Hand-read Nov 9: labels BURIED matches that are not GILTI -- the excess-
# credit limitation, deferred tax on unremitted earnings, branch-basket income,
# dividends/remittances/Subpart F/withholding, and aggregates that bundle the
# rate differential or other reform effects (e.g., the transition tax).
BURIED_EXCLUDE = re.compile(
    r"excess\s+of|unremitted|branch|remittance|dividend|subpart|withholding|"
    r"tax\s+impact\s+of\s+foreign\s+operations|other\s+tax\s+reform",
    re.I)


def build():
    combined, long_df, pi = real.load_data()
    intl_pre = real.build_channels_and_treatment(long_df)
    panel = real.build_panel(combined, pi, intl_pre, real.build_intl_yearly(long_df))
    d = panel.dropna(subset=["foreign_share"]).copy()

    L = long_df[long_df["gvkey"].isin(set(d["gvkey"]))].copy()
    post = L["recon_year"].isin(real.POST_YEARS)
    L["gilti"] = np.where(L["category"] == "GILTI", L["cat_val"], 0.0)
    L["ftc_post"] = np.where((L["category"] == "Foreign tax credit") & post, L["cat_val"], 0.0)
    lab = L["raw_label"].fillna("")
    buried = lab.str.contains(BURIED) & ~lab.str.contains(BURIED_EXCLUDE) & (L["category"] != "GILTI")
    L["buried"] = np.where(buried, L["cat_val"], 0.0)
    fy = L.groupby(["gvkey", "recon_year"])[["gilti", "ftc_post", "buried"]].sum().reset_index()

    d = d.merge(fy, on=["gvkey", "recon_year"], how="left")
    clip = lambda s: s.fillna(0.0).clip(-real.WIN_CH, real.WIN_CH)
    d["gilti_ftc"] = clip(d["gilti"] + d["ftc_post"])
    d["us_on_for"] = clip(d["gilti"] + d["buried"])
    d["gilti"] = clip(d["gilti"])

    rep = d[d["recon_year"].isin(real.POST_YEARS)].groupby("gvkey")["gilti"].apply(lambda s: (s != 0).any())
    d["reporter"] = d["gvkey"].map(rep).fillna(False)

    nb = L[buried & post]
    print(f"share sample: {d.gvkey.nunique()} firms; GILTI reporters {int(rep.sum())}; "
          f"buried-GILTI rows post {len(nb)} in {nb.gvkey.nunique()} firms "
          f"(pre: {int((buried & ~post & L.recon_year.isin(real.PRE_YEARS)).sum())} rows)")
    return d


def eta_from(beta_g, beta_s, tau_h):
    addon = max(0.0, 0.105 - 0.8 * tau_h)
    R = (TAU_D_POST - tau_h - addon) / (TAU_D_PRE - tau_h)
    ratio = np.abs(beta_g) / (addon * beta_s)
    q = ratio / (1.0 + ratio)
    return np.log(q) / np.log(R), q


def add_qbai(d):
    """QBAI shield per unit of profit, in points: 100 * 0.10 * 0.105 * Q / pi,
    Q = foreign geographic-segment net PP&E (the QBAI proxy). Zero pre-TCJA
    (no GILTI), NaN where Q is missing, so its DiD slope is the shield's
    projection on exposure, on the firms with segment PP&E."""
    seg = clt.load_geoseg_rows(d)
    q = clt.build_shares(d[["gvkey", "recon_year"]].drop_duplicates(), seg)
    d = d.merge(q[["gvkey", "recon_year", "foreign_geo_ppents"]], on=["gvkey", "recon_year"], how="left")
    post = d["recon_year"].isin(real.POST_YEARS)
    shield = 100 * 0.0105 * d["foreign_geo_ppents"] / d["comp_pi"]
    d["qbai_shield"] = np.where(post, shield.clip(0, real.WIN_CH), 0.0)
    d.loc[post & d["foreign_geo_ppents"].isna(), "qbai_shield"] = np.nan
    return d


def foreign_etr_pre(d):
    """Pre-TCJA current foreign tax / foreign pretax income, firm-level."""
    c = pd.read_csv(COMPUSTAT, usecols=["gvkey", "fyear", "pifo", "txfo"], low_memory=False)
    c = c[c["fyear"].isin(real.PRE_YEARS) & c["gvkey"].isin(set(d["gvkey"]))]
    g = c.groupby("gvkey")[["pifo", "txfo"]].sum()
    return (g["txfo"] / g["pifo"]).where(g["pifo"] > 0)


def implied(eta, bI, bS, tau_h):
    """Model objects per unit of exposure given eta (statutory GILTI)."""
    addon = max(0.0, 0.105 - 0.8 * tau_h)
    G = TAU_D_PRE - tau_h
    g = TAU_D_POST - tau_h - addon
    q = (g / G) ** eta
    S = bS / (1 - q)
    pif = (abs(bI) - S * (G - g * q)) / (TAU_D_PRE - TAU_D_POST)
    psi = G * S
    tau_f = TAU_D_PRE - (1 - psi) / pif
    return dict(addon=addon, q=q, S=S, pif=pif, psi=psi, tau_f=tau_f,
                sigma=S / (S + pif))


def solve_eta(bG, bI, bS, tau_h, ops=False, shield=0.0):
    """|beta_GILTI| = addon*S_post + [ops] max(0,.105-.8 tau_f)*pi_f - shield."""
    def gap(eta):
        m = implied(eta, bI, bS, tau_h)
        pred = m["addon"] * m["q"] * m["S"] - shield
        if ops:
            pred += max(0.0, 0.105 - 0.8 * m["tau_f"]) * m["pif"]
        return pred - abs(bG)
    try:
        return brentq(gap, 0.02, 20.0)
    except ValueError:
        return np.nan


def operating_income_correction(d, pt):
    """Strip GILTI on operating income and add back the QBAI shield."""
    print("\n[operating income / QBAI]")
    etr = foreign_etr_pre(d)
    e = etr[d["gvkey"].unique()].dropna().clip(0, 1)
    print(f"  pre-TCJA foreign current ETR (txfo/pifo): {len(e)} firms, median {e.median():.3f}, "
          f"share below 13.125%: {(e < 0.13125).mean():.2f}")
    if not os.path.exists(os.path.join(ROOT_DIR, "data", "original", "compustat_segments.csv")):
        # [replication package] the tangible-asset correction needs Compustat Segments; the paper does not print it
        print("  NOTE: compustat_segments.csv not present; tangible-asset correction skipped")
        return []
    d = add_qbai(d)
    r = real.run_pooled_did(d, "qbai_shield", ind_yr_fe=True)
    cov = d.loc[d["recon_year"].isin(real.POST_YEARS) & d["qbai_shield"].notna(), "gvkey"].nunique()
    print(f"  beta[qbai_shield] {r['coef']:+.4f} ({r['se']:.4f}) n={r['n']} G={r['G']} "
          f"(firms with post-TCJA segment PP&E: {cov})")
    shield = abs(r["coef"])
    rows = []
    for col in ["gilti", "us_on_for"]:
        for th in TAU_H_GRID:
            base = solve_eta(pt[col], pt["International"], pt["foreign_share"], th)
            m = implied(base, pt["International"], pt["foreign_share"], th)
            ops = solve_eta(pt[col], pt["International"], pt["foreign_share"], th, ops=True)
            both = solve_eta(pt[col], pt["International"], pt["foreign_share"], th, ops=True, shield=shield)
            hi = solve_eta(pt[col], pt["International"], pt["foreign_share"], th, ops=True,
                           shield=shield + 2 * r["se"])
            lo = solve_eta(pt[col], pt["International"], pt["foreign_share"], th, ops=True,
                           shield=max(0.0, shield - 2 * r["se"]))
            ops_pts = max(0.0, 0.105 - 0.8 * m["tau_f"]) * m["pif"]
            print(f"  {col:9s} tau_h={th:.2f}: eta base {base:.2f} | tau_f {m['tau_f']:.3f}, "
                  f"ops GILTI {ops_pts:.4f} vs |beta| {abs(pt[col]):.4f} | "
                  f"-ops {ops:.2f} | -ops +shield {both:.2f} [shield +/-2se: {lo:.2f}, {hi:.2f}]")
            rows += [dict(sample="all", item=f"eta_{k}", outcome=col, tau_h=th, value=v,
                          se=np.nan, lo=np.nan, hi=np.nan)
                     for k, v in (("base", base), ("ops", ops), ("ops_shield", both))]
    rows.append(dict(sample="all", item="beta", outcome="qbai_shield", tau_h=np.nan,
                     value=r["coef"], se=r["se"], lo=np.nan, hi=np.nan))
    return rows


def main():
    d = build()
    gcols = ["gilti", "gilti_ftc", "us_on_for"]
    samples = {"all": d, "reporters": d[d["reporter"]], "nonreporters": d[~d["reporter"]]}
    rows = []
    rng = np.random.default_rng(SEED)
    for sname, sub in samples.items():
        print(f"\n[{sname}] {sub.gvkey.nunique()} firms")
        pt = {}
        for col in ["International", "foreign_share"] + gcols:
            r = real.run_pooled_did(sub, col, ind_yr_fe=True)
            sc = 100.0 if col == "foreign_share" else 1.0
            pt[col] = r["coef"] * sc
            print(f"  beta[{col:13s}] {r['coef']*sc:+.4f} ({r['se']*sc:.4f}) n={r['n']} G={r['G']}")
            rows.append(dict(sample=sname, item="beta", outcome=col, tau_h=np.nan,
                             value=r["coef"] * sc, se=r["se"] * sc, lo=np.nan, hi=np.nan))
        if sname == "nonreporters":
            continue
        firms = np.array(sorted(set(sub["gvkey"])))
        idx = sub.groupby("gvkey").indices
        bd = pd.DataFrame([did_slopes(resample(sub, idx, rng.choice(firms, len(firms))),
                                      ["foreign_share"] + gcols) for _ in range(B_BOOT)])
        bd["foreign_share"] *= 100.0
        for col in gcols:
            for th in TAU_H_GRID:
                e, q = eta_from(pt[col], pt["foreign_share"], th)
                eb, _ = eta_from(bd[col].to_numpy(), bd["foreign_share"].to_numpy(), th)
                eb = eb[np.isfinite(eb)]
                lo, hi = np.percentile(eb, [2.5, 97.5])
                print(f"  eta[{col:9s}, tau_h={th:.2f}] {e:5.2f} [{lo:.2f}, {hi:.2f}]  stayed {q:.2f}")
                rows.append(dict(sample=sname, item="eta", outcome=col, tau_h=th,
                                 value=e, se=np.nan, lo=lo, hi=hi))
    pt_all = {c: real.run_pooled_did(d, c, ind_yr_fe=True)["coef"] for c in
              ["International", "foreign_share"] + gcols}
    pt_all["foreign_share"] *= 100.0
    rows += operating_income_correction(d, pt_all)
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False, float_format="%.6f")
    print(f"\nwrote {OUT_CSV}")


if __name__ == "__main__":
    main()
