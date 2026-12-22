#!/usr/bin/env python3
"""
build_draft_robustness_inputs.py  [replication package]

Collects the robustness estimates that paper/Inputs/tables/build_draft_extras.py turns into
draft_extras.csv, and writes them to paper/Inputs/slides_long/slides_long.csv. The authors'
repository builds that file with a longer script that also feeds their slides; this one
keeps only the keys the paper uses, under the same names.

  rabase_ rasic_ ralong_ ralate_   real activity: baseline, 3-digit SIC, post 2019-24, post 2022-24
                                   (estimated here with identification_checks.real_checks)
  cszz*                            user-cost exposures (cszz_reconciliation.csv)
  elbeta_ eleta_                   GILTI regressions and implied elasticity (gilti_elasticity.csv)
  elC_                             the same without firms that report GILTI within other lines
                                   (precomputed: needs the authors' text extraction)
  cbcr_etr_ cbcr_share_            IRS country-by-country reports (precomputed from public IRS tables)
"""
import csv
from pathlib import Path

import identification_checks as ic

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "analysis" / "output"
PRE = ROOT / "data" / "precomputed"
DEST = ROOT / "paper" / "Inputs" / "slides_long"
OUT = {"log_capx": "capx", "log_xrd": "rd", "log_sale": "sales", "log_emp": "emp"}
SPECS = {"baseline 2019-22": "rabase", "sic3 x year": "rasic", "post 2019-24": "ralong", "post 2022-24": "ralate"}
rows = []


def add(key, coef, se="", lo="", hi="", firms=""):
    rows.append({"key": key, "coef": coef, "se": se, "lo": lo, "hi": hi, "firms": firms})


def read(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


ic.real_checks()
for r in ic.ROWS:
    if r["check"] == "6 real activity" and r["spec"] in SPECS and r["outcome"] in OUT:
        add(f"{SPECS[r['spec']]}_{OUT[r['outcome']]}", r["coef"], r["se"], firms=r["firms"])

for r in read(OUT_DIR / "cszz_reconciliation.csv"):
    if r["outcome"] not in OUT:
        continue
    o = OUT[r["outcome"]]
    if r["term"] == "D_intl":
        add(f"cszz{'alone' if r['spec'] == 'intl only' else 'joint'}_{o}", r["coef"], r["se"], firms=r["firms"])
    elif r["spec"] == "joint":
        add(f"cszz{r['term'].split('_')[1]}_{o}", r["coef"], r["se"], firms=r["firms"])

for r in read(OUT_DIR / "gilti_elasticity.csv"):
    if r["sample"] == "all" and r["item"] == "beta":
        add(f"elbeta_{r['outcome'].replace('_', '')}", r["value"], r["se"])
    if r["sample"] == "all" and r["item"] == "eta" and r["tau_h"] and abs(float(r["tau_h"]) - 0.05) < 1e-9:
        add(f"eleta_{r['outcome'].replace('_', '')}", r["value"], lo=r["lo"], hi=r["hi"])

for r in read(PRE / "gilti_drop_netters.csv"):
    add("elC_eta", r["eta5"], lo=r["eta5_lo"], hi=r["eta5_hi"], firms=r["firms"])
    add("elC_beta", r["beta_gilti"], r["se"], firms=r["firms"])

for r in read(PRE / "cbcr_havens.csv"):
    if r["table"] == "1B":
        add(f"cbcr_share_{r['year']}", r["haven_share_foreign"])
        add(f"cbcr_etr_{r['year']}", r["haven_etr"])

DEST.mkdir(parents=True, exist_ok=True)
with open(DEST / "slides_long.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["key", "coef", "se", "lo", "hi", "firms"], lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
print(f"wrote {len(rows)} keys to {DEST / 'slides_long.csv'}")
