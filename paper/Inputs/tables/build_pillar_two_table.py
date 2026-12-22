#!/usr/bin/env python3
"""
build_pillar_two_table.py -- inputs for the Pillar Two counterfactual (15% global minimum tax).

The 60-minute deck computes these numbers inside LaTeX (\\PtwoCompute, \\PtwoBreak in
paper/slides_long.tex). This script computes the same formulas from the Section 4 inputs in
theory_calibration.csv, so the draft can read them through datatool. Vault note:
"Model 3 - Pillar Two counterfactual".

Setting: a haven taxing at tau_h = 5% adopts a creditable 15% minimum tax (QDMTT). A
representative firm has 10 points of pre-TCJA exposure; revenue is in percent of its pretax
income; static (real activity fixed). Concealment cost C(S) ~ S^eps, eta = 1/(eps - 1).

  Stock left in the haven after TCJA:  S0 = 10 * beta_Share * q_TCJA / (1 - q_TCJA),
      q_TCJA = (gap after TCJA / gap before)^eta, gap before = 0.35 - tau_h.
  Three cases for the firm:
    Gilti   GILTI binds (2018-25 law): add-on A = max(0, 0.105 - 0.8 tau_h)
    Ncti    2026 law: A = max(0, 0.126 - 0.9 tau_h); the stock first adjusts from GILTI to NCTI
    Excess  excess foreign tax credits: no add-on (the no-GILTI inversion)
  With the QDMTT the gap is 0.21 - 0.15 = 0.06 and a share q = (0.06 / gap)^eta stays:
    Home    = 100 (1 - q)                       share of the stock that comes home, %
    Us      = (0.21 (1 - q) - A) S0             change in U.S. revenue
    Haven   = (0.15 q - tau_h) S0               change in haven revenue
    UsMin   = Us + (0.15 - tau_h) q S0          U.S. revenue if the U.S. collected the 15% itself
  Break-even curvature: the U.S. gains on a GILTI-binding firm only if eps < EpsStar,
    EpsStar = 1 + ln(0.06 / gap) / ln(1 - A / 0.21), at tau_h = 0, 5, 10%.

Keys (digit-free, for LaTeX): pt<Outcome><Case>Eps<Two|Three|Four>, e.g. ptHomeGiltiEpsThree
(= 20.5, the "21%" on the slides), ptUsGiltiEpsThree, ptHavenNctiEpsFour, ptSzeroExcessEpsThree;
ptEpsStarGilti<Zero|Five|Ten>, ptEpsStarNcti<...>; ptDollar* for the one-dollar table (ptDollarUsNcti, ptDollarGainNcti: the same under the 2026 law).
NA marks a cell with no solution (the no-GILTI inversion at eps = 4 and a 5% haven).

Reads   tables/theory_calibration.csv  (betaShare, betaIntlAbs)
Writes  tables/pillar_two.csv          key,value
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

TABLES = Path(__file__).resolve().parent
TAU_D_PRE, TAU_D_POST, MIN_RATE, TAU_H, EXPOSURE = 0.35, 0.21, 0.15, 0.05, 10.0
EPS = (("Two", 2.0), ("Three", 3.0), ("Four", 4.0))
NAN = float("nan")


def addon(tau_h: float, law: str) -> float:
    if law == "Gilti":
        return max(0.0, 0.105 - 0.8 * tau_h)
    if law == "Ncti":
        return max(0.0, 0.126 - 0.9 * tau_h)
    return 0.0


def stock(beta_share: float, beta_intl: float, tau_h: float, add: float, eta: float):
    """Post-TCJA stock S0 for EXPOSURE points, and whether the Section 4 inversion has a solution."""
    omega = TAU_D_PRE - tau_h
    th = (TAU_D_POST - tau_h - add) / omega
    q = th ** eta
    psi = beta_share * omega / (1 - q)
    x = beta_intl - (1 - th * q) * psi        # closure left for real foreign operations
    return EXPOSURE * beta_share * q / (1 - q), (psi < 1 and x > 0)


def main() -> None:
    calib = {r["key"]: r["value"] for r in csv.DictReader(open(TABLES / "theory_calibration.csv"))}
    beta_share = float(calib["betaShare"])             # pp of foreign share per pp of exposure
    beta_intl = float(calib["betaIntlAbs"])
    out: list[tuple[str, float]] = []

    for name, eps in EPS:
        eta = 1.0 / (eps - 1.0)
        sfx = "Eps" + name
        a_g = addon(TAU_H, "Gilti")
        s_g, ok_g = stock(beta_share, beta_intl, TAU_H, a_g, eta)
        a_n = addon(TAU_H, "Ncti")
        gap_g, gap_n = TAU_D_POST - TAU_H - a_g, TAU_D_POST - TAU_H - a_n
        s_n = s_g * (gap_n / gap_g) ** eta
        s_x, ok_x = stock(beta_share, beta_intl, TAU_H, 0.0, eta)
        for case, s0, add, gap, ok in (("Gilti", s_g, a_g, gap_g, ok_g), ("Ncti", s_n, a_n, gap_n, ok_g),
                                       ("Excess", s_x, 0.0, TAU_D_POST - TAU_H, ok_x)):
            q = ((TAU_D_POST - MIN_RATE) / gap) ** eta
            us = (TAU_D_POST * (1 - q) - add) * s0
            hav = (MIN_RATE * q - TAU_H) * s0
            vals = {"Szero": s0, "Us": us, "Haven": hav}
            if case == "Gilti":
                vals["UsMin"] = us + (MIN_RATE - TAU_H) * q * s0
            for k, v in vals.items():
                out.append((f"pt{k}{case}{sfx}", v if ok else NAN))
            out.append((f"ptHome{case}{sfx}", 100 * (1 - q)))

    for law in ("Gilti", "Ncti"):
        for tag, tau_h in (("Zero", 0.0), ("Five", 0.05), ("Ten", 0.10)):
            a = addon(tau_h, law)
            gap = TAU_D_POST - tau_h - a
            out.append((f"ptEpsStar{law}{tag}", 1 + math.log(0.06 / gap) / math.log(1 - a / TAU_D_POST)))

    # one dollar left in a 5% haven, before and after Pillar Two (percent)
    a = addon(TAU_H, "Gilti")
    out += [("ptDollarHavenBefore", 100 * TAU_H), ("ptDollarUsBefore", 100 * a),
            ("ptDollarTotalBefore", 100 * (TAU_H + a)), ("ptDollarGainBefore", 100 * (TAU_D_POST - TAU_H - a)),
            ("ptDollarHavenAfter", 100 * MIN_RATE), ("ptDollarUsAfter", 0.0),
            ("ptDollarTotalAfter", 100 * MIN_RATE), ("ptDollarGainAfter", 100 * (TAU_D_POST - MIN_RATE))]
    # the same dollar under the 2026 law (NCTI), before the minimum tax
    a_n = addon(TAU_H, "Ncti")
    out += [("ptDollarUsNcti", 100 * a_n), ("ptDollarGainNcti", 100 * (TAU_D_POST - TAU_H - a_n))]

    with open(TABLES / "pillar_two.csv", "w", newline="") as f:
        f.write("key,value\n")
        for k, v in out:
            f.write(f"{k},{'NA' if v != v else f'{v:.6f}'}\n")
    print(f"wrote pillar_two.csv ({len(out)} keys)")


if __name__ == "__main__":
    main()
