#!/usr/bin/env python3
"""
build_cbcr_havens.py

Exploratory (not used by the paper). Route 3a of vault note
TCJA/TCJA shifting elasticity.md: profit booked in tax havens by U.S.-parented
multinationals, from the IRS SOI country-by-country report tables (Form 8975),
tax years 2016-2023, as a direct measure of shifted profit S.

Input   data/original/irs_soi_cbcr/{yy}it01{a,b}cbc.xlsx
          Table 1A all sub-groups, 1B sub-groups with positive profit.
          Figures in dollars. Rows are jurisdictions plus region totals,
          "<region>, other countries" (suppressed jurisdictions), "United
          States" and "Stateless entities and other country".
Output  data/analysis/output/cbcr_long.csv     one row per year x table x row
        data/analysis/output/cbcr_havens.csv   yearly aggregates

Haven list: Torslov-Wier-Zucman (2023) main list, as far as SOI shows the
jurisdiction separately in a given year. Haven jurisdictions that SOI
suppresses fall into the regional "other countries" rows; the script reports
how much profit sits there so the composition drift is visible.
"""

import os
import re

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
RAW = os.path.join(ROOT_DIR, "data", "original", "irs_soi_cbcr")
OUT = os.path.join(ROOT_DIR, "data", "analysis", "output")
YEARS = range(2016, 2024)
COLS = ["n_mne", "rev_unrel", "rev_rel", "rev", "pbt", "tax_paid", "tax_accr",
        "capital", "accum", "emp", "tangible"]

HAVENS = ["Bermuda", "Cayman Islands", "British Virgin Islands", "Virgin Islands",
          "Barbados", "Bahamas", "Jersey", "Guernsey", "Isle of Man", "Gibraltar",
          "Ireland", "Luxembourg", "Netherlands", "Switzerland", "Belgium",
          "Cyprus", "Malta", "Singapore", "Hong Kong", "Macau", "Puerto Rico",
          "Mauritius", "Panama", "Bahrain", "Lebanon"]
CARIBBEAN = ["Bermuda", "Cayman Islands", "British Virgin Islands", "Virgin Islands",
             "Barbados", "Bahamas"]


def read_table(path):
    x = pd.read_excel(path, header=None)
    lab = x[0].astype(str).str.strip()
    start = lab[lab.str.startswith("All jurisdictions")].index[0]
    rows = []
    for i in range(start, len(x)):
        name = lab[i]
        if name.startswith(("*", "[", "NOTE", "SOURCE", "Source", "nan")):
            continue
        vals = pd.to_numeric(x.iloc[i, 1:12], errors="coerce").to_numpy()
        if np.isnan(vals).all():
            continue
        rows.append([re.sub(r"\s+", " ", name).rstrip("*").strip()] + list(vals))
    return pd.DataFrame(rows, columns=["jurisdiction"] + COLS)


def build_long():
    out = []
    for y in YEARS:
        for t in ("a", "b"):
            f = os.path.join(RAW, f"{y % 100:02d}it01{t}cbc.xlsx")
            d = read_table(f)
            d["year"], d["table"] = y, "1" + t.upper()
            out.append(d)
    return pd.concat(out, ignore_index=True)


def yearly(long, table):
    d = long[long["table"] == table]
    rows = []
    for y, g in d.groupby("year"):
        g = g.set_index("jurisdiction")
        tot = g.loc["All jurisdictions"]
        us = g.loc["United States"]
        stl = g.loc[[i for i in g.index if i.startswith("Stateless")][0]]
        hv = g.loc[[h for h in HAVENS if h in g.index]]
        car = g.loc[[h for h in CARIBBEAN if h in g.index]]
        oth = g.loc[[i for i in g.index if i.endswith("other countries")]]
        foreign = tot["pbt"] - us["pbt"] - stl["pbt"]
        rows.append(dict(
            year=y, n_mne=tot["n_mne"], pbt_total=tot["pbt"], pbt_us=us["pbt"],
            pbt_stateless=stl["pbt"], pbt_foreign=foreign, pbt_haven=hv["pbt"].sum(),
            pbt_caribbean=car["pbt"].sum(), pbt_ireland=g.loc["Ireland", "pbt"],
            pbt_other_rows=oth["pbt"].sum(), havens_shown=len(hv),
            tax_haven=hv["tax_accr"].sum(),
            tangible_haven=hv["tangible"].sum(), emp_haven=hv["emp"].sum()))
    r = pd.DataFrame(rows)
    r["haven_share_foreign"] = r["pbt_haven"] / r["pbt_foreign"]
    r["haven_share_total"] = r["pbt_haven"] / r["pbt_total"]
    r["foreign_share_total"] = r["pbt_foreign"] / r["pbt_total"]
    r["haven_etr"] = r["tax_haven"] / r["pbt_haven"]
    # excess profit: haven profit less a 10% routine return on tangible assets
    r["haven_excess_share_total"] = (r["pbt_haven"] - 0.10 * r["tangible_haven"]) / r["pbt_total"]
    r["table"] = table
    return r


def main():
    long = build_long()
    long.to_csv(os.path.join(OUT, "cbcr_long.csv"), index=False)
    res = pd.concat([yearly(long, "1B"), yearly(long, "1A")], ignore_index=True)
    res.to_csv(os.path.join(OUT, "cbcr_havens.csv"), index=False, float_format="%.6f")
    pd.set_option("display.width", 220)
    for t in ("1B", "1A"):
        r = res[res["table"] == t].copy()
        bn = 1e9
        show = r[["year", "n_mne", "havens_shown"]].copy()
        for c in ("pbt_total", "pbt_us", "pbt_foreign", "pbt_haven", "pbt_caribbean",
                  "pbt_ireland", "pbt_other_rows", "pbt_stateless"):
            show[c.replace("pbt_", "") + "_bn"] = (r[c] / bn).round(0)
        for c in ("foreign_share_total", "haven_share_foreign", "haven_share_total",
                  "haven_excess_share_total", "haven_etr"):
            show[c] = r[c].round(3)
        print(f"\nTable {t} ({'profitable sub-groups' if t == '1B' else 'all sub-groups'})")
        print(show.to_string(index=False))


if __name__ == "__main__":
    main()
