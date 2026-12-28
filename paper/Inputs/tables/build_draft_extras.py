#!/usr/bin/env python3
"""
build_draft_extras.py -- numbers that draft 6 typed by hand, as key,value for datatool.

Ellen's request (2026-12-06): load from CSVs the sales robustness, the GILTI regressions and
the implied elasticity, and the country-by-country rates instead of typing them. The values
come from the deck's inputs, paper/Inputs/slides_long/slides_long.csv (rebuilt by
analysis/build_slides_long_inputs.py from the exploratory outputs), so the draft and the deck
read the same numbers. Bootstrap standard errors are in section4_bootstrap_se.csv and the
Pillar Two numbers in pillar_two.csv.

Keys (digit-free, for LaTeX)
  Sales, log points x 100 per point of exposure (Section 3.2.3 robustness):
    salesSic, salesSicSe        3-digit SIC x year effects
    salesLong, salesLongSe      post-period extended to 2019-2024
    salesLate, salesLateSe      post-period 2022-2024
  GILTI regressions on the 876 firms (<V> = Reported, NetFtc, UsOnFor; DropNetters on 801 firms):
    gilti<V>Beta, gilti<V>BetaSe   coefficient on exposure x post, GILTI tax / pretax income
    gilti<V>Stayed                 rho_S, % of pre-TCJA shifted income still abroad (5% haven, GILTI)
    gilti<V>Eta, gilti<V>EtaLo, gilti<V>EtaHi   elasticity and its 95% bootstrap interval
    gilti<V>Eps                    cost curvature, 1 + 1/eta
    giltiAddonPct (6.5), giltiTauHPostPct (11.5), giltiGapPrePct (30), giltiGapPostPct (9.5)
  Headline ratio with the reconciliation ETR (added 2026-12-19), on the 876-firm sample:
    closureEtrRecon     beta_ETR, reconciliation ETR (= betaEtrSame in theory_calibration.csv)
    closureRatioRecon   beta_Share / |closureEtrRecon|: points of foreign profit share per point of ETR
    closureRatioReconSe, closureRatioReconLo, closureRatioReconHi   its bootstrap standard error and
                        95% percentile interval, from the 999 firm-level draws in
                        section4_bootstrap_draws.csv (added 2026-12-27)
    (profit_location_headlines.csv keeps the Compustat-ETR version, txt/pi, used by the deck: 1.33)
  User-cost appendix table (added 2026-12-21), log outcomes x 100 per point of exposure,
  <Out> = Capx, Rd, Sales, Emp; each with Se, Stars and Firms:
    ucAlone<Out>, ucJoint<Out>      our exposure alone / with the three user-cost exposures
    ucEquip<Out>, ucLoss<Out>, ucGilti<Out>   the user-cost exposures in the joint regression
    ucBase<Out>, ucSic<Out>, ucLong<Out>, ucLate<Out>   baseline, 3-digit SIC x year,
                                    post 2019-2024, post 2022-2024
  GILTI-exposure estimates quoted under the user-cost table (added 2026-12-27), from
  cszz_reconciliation_robust.csv (analysis/cszz_reconciliation_robust.py; the larger sample
  without the equipment share; log outcome x 100), each with Se:
    ucGiltiWideCapx, ucGiltiWideEmp         seven industry groups
    ucGiltiWideSicCapx, ucGiltiWideSicEmp   3-digit SIC x year
    ucGiltiEsCapxEleven, ucGiltiEsCapxThirteen   event study (reference 2016), 2011 and 2013
    ucGiltiEsCapxPostMaxT   largest |t| among the 2017-2023 event-study coefficients
    ucGiltiEsEmpFifteen (+Se), ucGiltiEsEmpPostMaxT   the same for employment (added 2026-12-28)
    ucGiltiEsEmpPreMax, ucGiltiEsEmpPostMin   largest 2011-2015 and smallest 2017-2023 employment
                            coefficient (the text says all negative before, all positive after)
  Shifted-share formula, plug-in line in Section 4.2 (added 2026-12-27), baseline:
    plugCutDom, plugGapPost, plugAddon   0.14, 0.095, 0.065
    plugReturned   1 - rho_S;  plugNum, plugDen   numerator and denominator of eq:ShiftedShare
    plugSharePrePct, plugSharePostPct   the shares the formula gives (checked against
                                        theory_calibration.csv in check_inputs_consistency.py)
  GILTI table: gilti<V>Firms, gilti<V>BetaStars
  Book versus cash ETR (added 2026-12-21), from cash_etr_pooled.csv and cash_etr_event_study.csv
  (analysis/cash_etr_passthrough.py), cash ETR = 100 x txpd / pi:
    cashEtrPooled, cashEtrPooledSe, bookEtrPooled   pooled DiD, 2019-22 vs 2013-16
    cashPostLeast, cashPostMost, bookPostLeast, bookPostMost   range of the 2019-22
                                    event-study coefficients (reference 2016), smallest and
                                    largest in magnitude
    cashToBookPostPct               mean 2019-22 cash coefficient / mean book coefficient, %
    cashPreThirteen, cashPreThirteenSe, cashSeventeen, cashSeventeenSe   selected years
  IRS country-by-country reports, low-tax jurisdictions, % (<Yr> = Sixteen ... TwentyThree):
    cbcrEtr<Yr>     accrued income tax / pretax profit
    cbcrShare<Yr>   share of U.S. multinationals' foreign profit booked there

Writes tables/draft_extras.csv   key,value
"""

from __future__ import annotations

import csv
from pathlib import Path

TABLES = Path(__file__).resolve().parent
SLIDES = TABLES.parent / "slides_long" / "slides_long.csv"
TAU_H, ADDON = 0.05, 0.065
GAP_PRE, GAP_POST = 0.35 - TAU_H, 0.21 - TAU_H - ADDON
YEARS = {2016: "Sixteen", 2017: "Seventeen", 2018: "Eighteen", 2019: "Nineteen", 2020: "Twenty",
         2021: "TwentyOne", 2022: "TwentyTwo", 2023: "TwentyThree"}


def main() -> None:
    sl = {r["key"]: r for r in csv.DictReader(open(SLIDES))}
    v = lambda k, f="coef": float(sl[k][f])  # noqa: E731
    out: list[tuple[str, float]] = []

    for name, key in (("Sic", "rasic_sales"), ("Long", "ralong_sales"), ("Late", "ralate_sales")):
        out += [(f"sales{name}", v(key)), (f"sales{name}Se", v(key, "se"))]

    for name, beta, eta in (("Reported", "elbeta_gilti", "eleta_gilti"), ("NetFtc", "elbeta_giltiftc", "eleta_giltiftc"),
                            ("UsOnFor", "elbeta_usonfor", "eleta_usonfor"), ("DropNetters", "elC_beta", "elC_eta")):
        e = v(eta)
        out += [(f"gilti{name}Beta", v(beta)), (f"gilti{name}BetaSe", v(beta, "se")),
                (f"gilti{name}Stayed", 100 * (GAP_POST / GAP_PRE) ** e),
                (f"gilti{name}Eta", e), (f"gilti{name}EtaLo", v(eta, "lo")), (f"gilti{name}EtaHi", v(eta, "hi")),
                (f"gilti{name}Eps", 1 + 1 / e),
                # curvature at the ends of eta's 95% interval (a high eta is a low epsilon)
                (f"gilti{name}EpsLo", 1 + 1 / v(eta, "hi")), (f"gilti{name}EpsHi", 1 + 1 / v(eta, "lo"))]
    out += [("giltiAddonPct", 100 * ADDON), ("giltiTauHPostPct", 100 * (TAU_H + ADDON)),
            ("giltiGapPrePct", 100 * GAP_PRE), ("giltiGapPostPct", 100 * GAP_POST)]

    def stars(b: float, se: float) -> str:
        t = abs(b / se) if se else 0.0
        return "***" if t >= 2.576 else "**" if t >= 1.96 else "*" if t >= 1.645 else ""
    text: list[tuple[str, str]] = []
    for spec, pre in (("Alone", "cszzalone"), ("Joint", "cszzjoint"), ("Equip", "cszzequip"), ("Loss", "cszzloss"),
                      ("Gilti", "cszzgilti"), ("Base", "rabase"), ("Sic", "rasic"), ("Long", "ralong"), ("Late", "ralate")):
        for o, suf in (("Capx", "capx"), ("Rd", "rd"), ("Sales", "sales"), ("Emp", "emp")):
            k = f"{pre}_{suf}"
            out += [(f"uc{spec}{o}", v(k)), (f"uc{spec}{o}Se", v(k, "se")), (f"uc{spec}{o}Firms", v(k, "firms"))]
            text.append((f"uc{spec}{o}Stars", stars(v(k), v(k, "se"))))

    for yr, word in YEARS.items():
        out += [(f"cbcrEtr{word}", 100 * v(f"cbcr_etr_{yr}")), (f"cbcrShare{word}", 100 * v(f"cbcr_share_{yr}"))]

    pooled = {r["key"]: r for r in csv.DictReader(open(TABLES / "cash_etr_pooled.csv"))}
    es = {(r["outcome"], int(r["year"])): (float(r["beta"]), float(r["se"]))
          for r in csv.DictReader(open(TABLES / "cash_etr_event_study.csv"))}
    post = range(2019, 2023)
    cash = [es[("cash_etr", y)][0] for y in post]
    book = [es[("book_etr", y)][0] for y in post]
    out += [("cashEtrPooled", float(pooled["cash_etr"]["coef"])), ("cashEtrPooledSe", float(pooled["cash_etr"]["se"])),
            ("bookEtrPooled", float(pooled["book_etr"]["coef"])),
            ("cashPostLeast", max(cash)), ("cashPostMost", min(cash)),
            ("bookPostLeast", max(book)), ("bookPostMost", min(book)),
            ("cashToBookPostPct", 100 * sum(cash) / sum(book)),
            ("cashPreThirteen", es[("cash_etr", 2013)][0]), ("cashPreThirteenSe", es[("cash_etr", 2013)][1]),
            ("cashSeventeen", es[("cash_etr", 2017)][0]), ("cashSeventeenSe", es[("cash_etr", 2017)][1])]
    text.append(("cashPreThirteenStars", stars(*es[("cash_etr", 2013)])))

    calib = {r["key"]: float(r["value"]) for r in csv.DictReader(open(TABLES / "theory_calibration.csv")) if r["value"] != "NA"}
    for name, beta in (("Reported", "elbeta_gilti"), ("NetFtc", "elbeta_giltiftc"), ("UsOnFor", "elbeta_usonfor"),
                       ("DropNetters", "elC_beta")):
        firms = v(beta, "firms") if sl[beta]["firms"] else calib["betaIntlSameG"]
        out.append((f"gilti{name}Firms", firms))
        text.append((f"gilti{name}BetaStars", stars(v(beta), v(beta, "se"))))
    out += [("closureEtrRecon", calib["betaEtrSame"]),
            ("closureRatioRecon", calib["betaShare"] / abs(calib["betaEtrSame"]))]
    # Sampling uncertainty of the ratio: each draw re-estimates both coefficients on the same firms.
    import statistics
    ratios = sorted(float(r["beta_share"]) / abs(float(r["beta_etr"]))
                    for r in csv.DictReader(open(TABLES / "section4_bootstrap_draws.csv")))
    cuts = statistics.quantiles(ratios, n=1000, method="inclusive")   # cuts[k-1] = k/1000 quantile
    out += [("closureRatioReconSe", statistics.stdev(ratios)),
            ("closureRatioReconLo", cuts[24]), ("closureRatioReconHi", cuts[974])]

    # Plug-in line for the shifted-share formula, equation eq:ShiftedShare (added 2026-12-27),
    # at the baseline (5% haven, GILTI add-on, epsilon = 3).
    b_sh, b_in = calib["betaShare"], calib["betaIntlSame"]
    returned = 1 - (GAP_POST / GAP_PRE) ** 0.5
    num = -(0.35 - 0.21) * b_sh
    den = returned * (b_in + GAP_POST * b_sh) + ADDON * b_sh
    share_pre = num / den
    share_post = (1 - returned) * share_pre / ((1 - returned) * share_pre + 1 - share_pre)
    out += [("plugCutDom", 0.35 - 0.21), ("plugGapPost", GAP_POST), ("plugAddon", ADDON),
            ("plugReturned", returned), ("plugNum", num), ("plugDen", den),
            ("plugSharePrePct", 100 * share_pre), ("plugSharePostPct", 100 * share_post)]

    rb = {(r["outcome"], r["variant"], r["term"]): (float(r["coef"]), float(r["se"]))
          for r in csv.DictReader(open(TABLES / "cszz_reconciliation_robust.csv"))}
    for name, outcome, variant, term in (
            ("ucGiltiWideCapx", "log_capx", "baseline (7 industries)", "gilti_exp"),
            ("ucGiltiWideEmp", "log_emp", "baseline (7 industries)", "gilti_exp"),
            ("ucGiltiWideSicCapx", "log_capx", "SIC 3-digit x year", "gilti_exp"),
            ("ucGiltiWideSicEmp", "log_emp", "SIC 3-digit x year", "gilti_exp"),
            ("ucGiltiEsCapxEleven", "log_capx", "event study, industry x year", "gilti_2011"),
            ("ucGiltiEsCapxThirteen", "log_capx", "event study, industry x year", "gilti_2013")):
        out += [(name, rb[(outcome, variant, term)][0]), (f"{name}Se", rb[(outcome, variant, term)][1])]
    out.append(("ucGiltiEsCapxPostMaxT",
                max(abs(rb[("log_capx", "event study, industry x year", f"gilti_{t}")][0]
                        / rb[("log_capx", "event study, industry x year", f"gilti_{t}")][1])
                    for t in range(2017, 2024))))
    es_emp = {t: rb[("log_emp", "event study, industry x year", f"gilti_{t}")]
              for t in list(range(2011, 2016)) + list(range(2017, 2024))}
    out += [("ucGiltiEsEmpFifteen", es_emp[2015][0]), ("ucGiltiEsEmpFifteenSe", es_emp[2015][1]),
            ("ucGiltiEsEmpPostMaxT", max(abs(es_emp[t][0] / es_emp[t][1]) for t in range(2017, 2024))),
            ("ucGiltiEsEmpPreMax", max(es_emp[t][0] for t in range(2011, 2016))),
            ("ucGiltiEsEmpPostMin", min(es_emp[t][0] for t in range(2017, 2024)))]

    with open(TABLES / "draft_extras.csv", "w") as fh:
        fh.write("key,value\n")
        for k, x in out:
            fh.write(f"{k},{x:.6f}\n")
        for k, t in text:
            fh.write(f"{k},{t}\n")
    print(f"wrote draft_extras.csv ({len(out)} keys)")


if __name__ == "__main__":
    main()
