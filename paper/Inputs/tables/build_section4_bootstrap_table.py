#!/usr/bin/env python3
"""
build_section4_bootstrap_table.py -- bootstrap standard errors for the Section 4 deliverables.

For each specification (curvature eps of the concealment cost, pre-TCJA haven rate tau_h,
statutory GILTI), push every firm-bootstrap draw of (beta_Intl, beta_Share) through the
Section 4 inversion and report the point estimate and the standard deviation across draws of

  Psi          tax advantage from shifting: share of pre-TCJA exposure that is shifted rent (%)
  TauF         tax rate on foreign operating profits (%)
  ShiftedPre   shifted share of foreign profits before TCJA, S/(S + pi_f) (%)
  ShiftedPost  the same after TCJA (%)

Specifications: Base (eps = 3, tau_h = 5%), EpsTwo, EpsFour (tau_h = 5%), TauHZero, TauHTen
(eps = 3). Point estimates equal the gPsi/gTauF/gShiftedPre/gShiftedPost keys of
theory_calibration.csv. Fixed by the specification, with no sampling error:
  TauHPost     post-TCJA tax rate on shifted income, tau_h + max(0, 10.5 - 0.8 tau_h) (%)
  ShiftedChg   change in shifted income, -100 (1 - q), q = (gap after / gap before)^(1/(eps-1)) (%)

A draw has no solution when psi >= 1 or nothing is left for real foreign operations
(the closure of the line is used up by shifted income). Such draws are dropped and counted
in <Spec>Dropped; the standard errors use the remaining draws.

Reads   tables/theory_calibration.csv, tables/section4_bootstrap_draws.csv (999 draws on the
        876-firm sample, from analysis/build_section4_same_sample.py)
Writes  tables/section4_bootstrap_se.csv   key,value; keys bs<Spec><Outcome>[Se], bs<Spec>Dropped
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

TABLES = Path(__file__).resolve().parent
SPECS = (("Base", 3.0, 0.05), ("EpsTwo", 2.0, 0.05), ("EpsFour", 4.0, 0.05),
         ("TauHZero", 3.0, 0.00), ("TauHTen", 3.0, 0.10))


def solve(beta_share: float, beta_intl: float, eps: float, tau_h: float):
    add = max(0.0, 0.105 - 0.8 * tau_h)
    omega = 0.35 - tau_h
    th = (0.21 - tau_h - add) / omega
    q = th ** (1.0 / (eps - 1.0))
    psi = beta_share * omega / (1 - q)
    x = beta_intl - (1 - th * q) * psi            # closure left for real foreign operations
    if psi >= 1 or x <= 0:
        return None
    s, so = psi / omega, x / 0.14
    return {"Psi": 100 * psi, "TauF": 100 * (0.35 - 0.14 * (1 - psi) / x),
            "ShiftedPre": 100 * s / (s + so), "ShiftedPost": 100 * q * s / (q * s + so)}


def sd(v: list[float]) -> float:
    m = sum(v) / len(v)
    return math.sqrt(sum((a - m) ** 2 for a in v) / (len(v) - 1))


def main() -> None:
    calib = {r["key"]: r["value"] for r in csv.DictReader(open(TABLES / "theory_calibration.csv"))}
    b_share, b_intl = float(calib["betaShare"]), float(calib["betaIntlAbs"])
    draws = [(float(r["beta_share"]), abs(float(r["beta_intl"])))
             for r in csv.DictReader(open(TABLES / "section4_bootstrap_draws.csv"))]
    out: list[tuple[str, str]] = [("bsDraws", str(len(draws)))]
    for name, eps, tau_h in SPECS:
        point = solve(b_share, b_intl, eps, tau_h)
        sol = [r for r in (solve(bs, bi, eps, tau_h) for bs, bi in draws) if r is not None]
        for k, v in point.items():
            out += [(f"bs{name}{k}", f"{v:.6f}"), (f"bs{name}{k}Se", f"{sd([r[k] for r in sol]):.6f}")]
        add = max(0.0, 0.105 - 0.8 * tau_h)
        q = ((0.21 - tau_h - add) / (0.35 - tau_h)) ** (1.0 / (eps - 1.0))
        out += [(f"bs{name}TauHPost", f"{100 * (tau_h + add):.6f}"), (f"bs{name}ShiftedChg", f"{-100 * (1 - q):.6f}"),
                (f"bs{name}Dropped", str(len(draws) - len(sol)))]
        print(f"{name:<9s} " + "  ".join(f"{k} {point[k]:5.1f} ({sd([r[k] for r in sol]):.1f})" for k in point)
              + f"  dropped {len(draws) - len(sol)}")
    with open(TABLES / "section4_bootstrap_se.csv", "w") as fh:
        fh.write("key,value\n")
        for k, v in out:
            fh.write(f"{k},{v}\n")
    print(f"wrote section4_bootstrap_se.csv ({len(out)} keys)")


if __name__ == "__main__":
    main()
