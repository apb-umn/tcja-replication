#!/usr/bin/env python3
"""
build_case_study_samples.py -- Section 3.3 robustness on the paper's 876-firm benchmark.

Ellen's request (2026-12-06): the case-study section should compare everything with one
sample, the 876 firms with a foreign share, on which Section 4 estimates
beta_Intl = -0.740, beta_ETR = -0.599 and beta_Share = 0.778. This script drops groups of
firms from that sample and re-estimates all three coefficients on the firms that remain.
(The deck's backup slides use other samples: the 1,307-firm panel for the line and the ETR,
and firms matched to Exhibit 21 for the Irish rows.)

Samples
  All        the 876 firms (= betaIntlSame, betaEtrSame and betaShare in theory_calibration.csv)
  NoDblIrish without firms whose 2013-16 Exhibit 21 lists an Irish subsidiary and a Bermuda
             or Cayman Islands subsidiary (the double-Irish proxy)
  NoIrish    without any firm with an Irish subsidiary in 2013-16
  NoLitig    without the transfer-pricing litigants of build_case_study_table.py (LITIGANTS)
  NoBoth     without double-Irish firms and litigants
Firms without an Exhibit 21 match stay in every sample.

Estimator: pooled DiD with firm and industry-by-year effects, pre 2013-16, post 2019-22,
clustered by firm (build_substitution_real_outcomes.run_pooled_did, ind_yr_fe=True), with
exposure construction A, as for the paper's Section 4 inputs.

For each sample, also the Section 4 inversion with statutory GILTI and a 5% haven:
psi and the pre- and post-TCJA haven share at eps = 2 and eps = 3.

Keys: cs<Sample><Intl|Etr|Share>[Se|Stars], cs<Sample>Firms, cs<Sample>Dropped,
      cs<Sample>Psi<EpsTwo|EpsThree>, cs<Sample>ShiftedPre<...>, cs<Sample>ShiftedPost<...>
      (percent), and csDblIrishFirms, csIrishFirms, csLitigFirms (flagged firms in the 876).
Writes tables/case_study_samples.csv   key,value
"""

from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TABLES = Path(__file__).resolve().parent
ROOT = TABLES.parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(TABLES))

import build_substitution_real_outcomes as real  # noqa: E402
from build_case_study_table import LITIGANTS  # noqa: E402

SUBS = ROOT / "data" / "analysis" / "output" / "subsidiary_footprint_panel.csv"
OUTCOMES = (("Intl", "International", 1.0), ("Etr", "etr_w", 1.0), ("Share", "foreign_share", 100.0))
TAU_H, ADDON = 0.05, 0.105 - 0.8 * 0.05


def stars(b: float, se: float) -> str:
    t = abs(b / se) if se else 0.0
    return "***" if t >= 2.576 else "**" if t >= 1.96 else "*" if t >= 1.645 else ""


def invert(beta_share: float, beta_intl: float, eps: float):
    """Section 4 inversion, statutory GILTI at a 5% haven; returns psi, pre and post haven share."""
    omega = 0.35 - TAU_H
    th = (0.21 - TAU_H - ADDON) / omega
    q = th ** (1 / (eps - 1))
    psi = beta_share * omega / (1 - q)
    x = beta_intl - (1 - th * q) * psi
    s, so = psi / omega, x / 0.14
    return psi, s / (s + so), q * s / (q * s + so)


def flags() -> pd.DataFrame:
    s = pd.read_csv(SUBS, usecols=["gvkey", "report_year", "has_country_ireland", "has_country_bermuda",
                                   "has_country_cayman"], low_memory=False)
    f = s[s["report_year"].between(2013, 2016)].groupby("gvkey").max()
    f["irish"] = f["has_country_ireland"] == 1
    f["dbl"] = f["irish"] & ((f["has_country_bermuda"] == 1) | (f["has_country_cayman"] == 1))
    f.index = pd.to_numeric(pd.Series(f.index), errors="coerce").astype("Int64").values
    return f[["irish", "dbl"]]


def main() -> None:
    with contextlib.redirect_stdout(io.StringIO()):
        combined, long_df, pi = real.load_data()
        panel = real.build_panel(combined, pi, real.build_channels_and_treatment(long_df),
                                 real.build_intl_yearly(long_df))
    share = panel.dropna(subset=["foreign_share"]).copy()
    share["_g"] = pd.to_numeric(share["gvkey"], errors="coerce").astype("Int64")
    have_subs = SUBS.exists()                  # [replication package] Exhibit 21 is an optional input
    f = flags() if have_subs else pd.DataFrame({"irish": [], "dbl": []}, dtype=bool)
    firms = pd.Index(share["_g"].unique())
    dbl = set(firms[firms.isin(f.index[f["dbl"]])])
    irish = set(firms[firms.isin(f.index[f["irish"]])])
    litig = set(firms[firms.isin(list(LITIGANTS))])
    samples = {"All": set(), "NoDblIrish": dbl, "NoIrish": irish, "NoLitig": litig, "NoBoth": dbl | litig}

    out: list[tuple[str, str]] = [("csDblIrishFirms", str(len(dbl))), ("csIrishFirms", str(len(irish))),
                                  ("csLitigFirms", str(len(litig)))]
    for name, drop in samples.items():
        sub = share[~share["_g"].isin(drop)]
        coef, nfirms = {}, 0
        for o, col, sc in OUTCOMES:
            with contextlib.redirect_stdout(io.StringIO()):
                r = real.run_pooled_did(sub, col, ind_yr_fe=True)
            b, se = sc * r["coef"], sc * r["se"]
            coef[o] = b
            if o == "Share":
                nfirms = r["G"]                     # firms in the regression, as betaIntlSameG
            out += [(f"cs{name}{o}", f"{b:.6f}"), (f"cs{name}{o}Se", f"{se:.6f}"), (f"cs{name}{o}Stars", stars(b, se))]
        out += [(f"cs{name}Firms", str(nfirms)), (f"cs{name}Dropped", str(len(drop)))]
        for tag, eps in (("EpsTwo", 2.0), ("EpsThree", 3.0)):
            psi, pre, post = invert(coef["Share"], abs(coef["Intl"]), eps)
            out += [(f"cs{name}Psi{tag}", f"{100 * psi:.6f}"), (f"cs{name}ShiftedPre{tag}", f"{100 * pre:.6f}"),
                    (f"cs{name}ShiftedPost{tag}", f"{100 * post:.6f}")]
        print(f"{name:<11s} firms {nfirms:>4d}  Intl {coef['Intl']:+.3f}  ETR {coef['Etr']:+.3f}"
              f"  Share {coef['Share']:+.3f}")

    if not have_subs:                          # [replication package] rows that need Exhibit 21: authors' results
        pre = pd.read_csv(ROOT / "data" / "precomputed" / "case_study_samples.csv", dtype=str, keep_default_na=False)
        pre = dict(zip(pre["key"], pre["value"]))
        needs = ("csNoDblIrish", "csNoIrish", "csNoBoth", "csDblIrishFirms", "csIrishFirms")
        out = [(k, pre[k] if k.startswith(needs) else v) for k, v in out]
        print("NOTE: subsidiary_footprint_panel.csv not present; Irish-structure rows taken from data/precomputed")

    with open(TABLES / "case_study_samples.csv", "w") as fh:
        fh.write("key,value\n")
        for k, v in out:
            fh.write(f"{k},{v}\n")
    print(f"wrote case_study_samples.csv ({len(out)} keys)")


if __name__ == "__main__":
    main()
