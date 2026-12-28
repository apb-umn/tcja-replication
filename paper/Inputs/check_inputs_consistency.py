#!/usr/bin/env python3
"""
Cross-check the staged paper inputs against each other.

The build writes the same estimate into several CSVs -- Table 7's coefficients
land in pooled_did_results_table.csv, the derived ratios in
profit_location_headlines.csv, and the slide scalars in slide_data/ -- and
those files are produced by different scripts run at different times.  When one
is regenerated and another is not, the draft prints two numbers that no longer
belong to the same regression, and nothing complains: the paper still compiles,
because every value is a valid entry in a valid CSV.

This has happened repeatedly.  The pass-through ratios were computed from a
superseded beta_Share; Table 6's committed CSV was stale against its own
builder; the worked technology example was hand-written and had drifted from
both the industry figure and the pooled estimates.

Run this last in the rebuild sequence (see DRAFT2_BUILD_INSTRUCTIONS.md).  It
asserts the identities that must hold if every input came from one run, and
exits non-zero listing whatever no longer agrees.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path


INPUTS = Path(__file__).resolve().parent

# Displayed values are rounded to two or three decimals before they are stored,
# so identities hold to display precision rather than exactly.
TOL_DISPLAY = 5e-3
# The channel decomposition is exact only up to the per-channel winsorization.
TOL_IDENTITY = 0.10

failures: list[str] = []
checks_run = 0


def load(relpath: str, key_col: str) -> dict[str, dict[str, str]]:
    with open(INPUTS / relpath, newline="") as f:
        return {row[key_col]: row for row in csv.DictReader(f)}


def check(label: str, left: float, right: float, tol: float) -> None:
    global checks_run
    checks_run += 1
    if abs(left - right) > tol:
        failures.append(f"{label}: {left:.6f} vs {right:.6f} (tolerance {tol})")


def main() -> None:
    pooled = load("tables/pooled_did_results_table.csv", "row_key")
    profloc = load("tables/profit_location_headlines.csv", "row_key")
    channels = load("tables/channel_did_table.csv", "row_key")
    passthru = load("tables/industry_passthrough_examples.csv", "row_key")
    industry = load("decomp_ind_new_tikz/summary.csv", "industry")
    slides = {
        r["key"]: r["value"]
        for r in csv.DictReader(open(INPUTS / "slide_data/samplesanddescriptive.csv", newline=""))
    }

    beta_share = float(pooled["foreign_profit_share"]["coef_table"])
    beta_intl = float(pooled["international"]["coef_table"])
    beta_etr = float(pooled["etr"]["coef_table"])

    # 1. The same foreign-profit-share regression is reported in two files.
    check(
        "beta_Share: pooled_did_results_table vs profit_location_headlines",
        beta_share,
        float(profloc["incomeLocBetaForeignSharePp"]["value"]),
        TOL_DISPLAY,
    )

    # 2-3. The published ratios must come from the betas the paper prints.
    #      Both denominators are estimated on the foreign-share subsample, not
    #      the full panel, so they are read from the same headline file.
    # A missing key is a failure, not a skip: a check that quietly does not run
    # is worse than no check, because it reads as a pass.
    if "incomeLocBetaIntlSubsample" not in profloc:
        failures.append("profit_location_headlines is missing incomeLocBetaIntlSubsample")
    else:
        check(
            "profitPerPpClosure == beta_Share / |beta_Intl on the share subsample|",
            float(slides["profitPerPpClosure"]),
            beta_share / abs(float(profloc["incomeLocBetaIntlSubsample"]["value"])),
            TOL_DISPLAY,
        )
    check(
        "incomeLocClosureRatio == beta_Share / |beta_ETR on the share subsample|",
        float(profloc["incomeLocClosureRatio"]["value"]),
        beta_share / abs(float(profloc["incomeLocBetaEtrSubsample"]["value"])),
        TOL_DISPLAY,
    )

    # 4. The effective rate is the statutory rate plus the sum of the channels,
    #    and the industry-by-year effects absorb the statutory change, so the
    #    channel coefficients must sum to beta_ETR up to winsorization.
    check(
        "sum of channel betas == beta_ETR",
        float(channels["sum_channels"]["coef"]),
        beta_etr,
        TOL_IDENTITY,
    )
    check(
        "sum excluding international == sum of channels - beta_Intl",
        float(channels["sum_non_international"]["coef"]),
        float(channels["sum_channels"]["coef"]) - float(channels["international"]["coef"]),
        1e-6,
    )
    check(
        "channel table beta_Intl == Table 7 beta_Intl",
        float(channels["international"]["coef"]),
        beta_intl,
        1e-6,
    )

    # 5. The worked example must track the industry figure it points the reader at.
    check(
        "technology closure == industry figure international delta",
        float(passthru["tech"]["international_closure_pp"]),
        float(industry["Tech"]["international_delta_pp"]),
        1e-6,
    )
    check(
        "technology implied ETR increase == (beta_ETR / beta_Intl) x closure",
        float(passthru["tech"]["implied_etr_increase_pp"]),
        (beta_etr / beta_intl) * float(passthru["tech"]["international_closure_pp"]),
        # CSVs are written with %.6f, so derived columns round-trip to ~1e-6.
        1e-4,
    )

    # 6. Table 7's N must be the pooled N, not the event study's.
    with open(INPUTS / "first_stage_tikz/first_stage_event_summary.csv", newline="") as f:
        es = next(csv.DictReader(f))
    check(
        "Table 7 firm-years == pooled N from the event summary",
        float(pooled["international"]["n_obs"]),
        float(es["pooled_obs"]),
        1e-6,
    )
    if float(es["event_obs"]) <= float(es["pooled_obs"]):
        failures.append(
            "event-study N should exceed pooled N (it keeps the 2017-2018 transition years): "
            f"{es['event_obs']} vs {es['pooled_obs']}"
        )

    # 7. Section 4: the calibration must use the betas the paper prints, the EpsTwo
    #    keys must equal the unsuffixed quadratic keys, and every eps cell that has a
    #    solution must return beta_Share.  "NA" marks a cell with no solution.
    calib = load("tables/theory_calibration.csv", "key")
    check("theory_calibration betaShare == Table 7 beta_Share", float(calib["betaShare"]["value"]), beta_share, 1e-6)
    check("theory_calibration betaIntl == beta_Intl on the share subsample",
          float(calib["betaIntlAbs"]["value"]),
          abs(float(profloc["incomeLocBetaIntlSubsample"]["value"])), TOL_DISPLAY)
    for key, row in calib.items():
        if key.endswith("EpsTwo") and key[: -len("EpsTwo")] in calib:
            check(f"{key} == unsuffixed key", float(row["value"]), float(calib[key[: -len("EpsTwo")]]["value"]), 1e-6)
    for eps in ("EpsTwo", "EpsThree", "EpsFour"):
        for gilti in ("NoGilti", "Stat"):
            for tau, omega in (("Zero", 0.35), ("Five", 0.30), ("Ten", 0.25)):
                psi = calib[f"gPsi{gilti}{tau}{eps}"]["value"]
                if psi == "NA":
                    continue
                home = float(calib[f"gRebooked{gilti}{tau}{eps}"]["value"])
                check(f"gPsi{gilti}{tau}{eps} returns beta_Share", float(psi) / 100 * home / 100 / omega, beta_share, 1e-5)

    # 8. Pillar Two (build_pillar_two_table.py) must use the same inversion as Section 4:
    #    at eps = 2 the stock left in a GILTI-binding 5% haven is the worked example's S_post.
    ptwo = load("tables/pillar_two.csv", "key")
    check("Pillar Two stock (eps = 2) == Section 4 worked example S_post",
          float(ptwo["ptSzeroGiltiEpsTwo"]["value"]), float(calib["exSPost"]["value"]), 1e-5)
    check("Pillar Two share that comes home (eps = 3) == 1 - (6 / 9.5)^(1/2)",
          float(ptwo["ptHomeGiltiEpsThree"]["value"]), 100 * (1 - (6 / 9.5) ** 0.5), 1e-5)

    # 9. Mean reversion (build_mean_reversion_table.py): its baseline rows are Table 7.
    mr = load("tables/mean_reversion.csv", "key")
    check("mean_reversion baseline International == Table 7", float(mr["mrTcjaBaseIntl"]["value"]), beta_intl, 1e-5)
    check("mean_reversion baseline ETR == Table 7", float(mr["mrTcjaBaseEtr"]["value"]), beta_etr, 1e-5)
    check("mean_reversion baseline foreign share == Table 7", float(mr["mrTcjaBaseShare"]["value"]), beta_share, 5e-4)

    # 10. Case-study samples (build_case_study_samples.py): the full sample is the Section 4 benchmark.
    cs = load("tables/case_study_samples.csv", "key")
    check("case_study_samples All Intl == betaIntlSame", float(cs["csAllIntl"]["value"]), float(calib["betaIntlSame"]["value"]), 1e-5)
    check("case_study_samples All Etr == betaEtrSame", float(cs["csAllEtr"]["value"]), float(calib["betaEtrSame"]["value"]), 1e-5)
    check("case_study_samples All Share == Table 7 beta_Share", float(cs["csAllShare"]["value"]), beta_share, 5e-4)
    check("case_study_samples All firms == betaIntlSameG", float(cs["csAllFirms"]["value"]), float(calib["betaIntlSameG"]["value"]), 1e-6)

    # 11. Bootstrap table (build_section4_bootstrap_table.py): point estimates are the eps cells.
    bs = load("tables/section4_bootstrap_se.csv", "key")
    for spec, cell in (("Base", "StatFiveEpsThree"), ("EpsTwo", "StatFiveEpsTwo"), ("EpsFour", "StatFiveEpsFour"),
                       ("TauHZero", "StatZeroEpsThree"), ("TauHTen", "StatTenEpsThree")):
        for out_key, calib_key in (("Psi", "gPsi"), ("TauF", "gTauF"), ("ShiftedPre", "gShiftedPre"), ("ShiftedPost", "gShiftedPost")):
            check(f"bootstrap table {spec}{out_key} == {calib_key}{cell}",
                  float(bs[f"bs{spec}{out_key}"]["value"]), float(calib[f"{calib_key}{cell}"]["value"]), 1e-5)

    # 12. Draft extras (build_draft_extras.py): the GILTI moment must return its elasticity.
    ex = load("tables/draft_extras.csv", "key")
    x = abs(float(ex["giltiReportedBeta"]["value"])) / (0.065 * beta_share)
    check("GILTI share still abroad == x / (1 + x)", float(ex["giltiReportedStayed"]["value"]), 100 * x / (1 + x), 1e-2)  # eta is estimated with the GILTI script's own beta_Share
    check("GILTI elasticity: eps == 1 + 1/eta", float(ex["giltiReportedEps"]["value"]),
          1 + 1 / float(ex["giltiReportedEta"]["value"]), 1e-5)
    check("draft_extras tau_h post == theory_calibration", float(ex["giltiTauHPostPct"]["value"]),
          float(calib["gTauHPostStatFive"]["value"]), 1e-6)

    # 13. Headline ratio with the reconciliation ETR (draft 6 since 2026-12-19).
    check("closureRatioRecon == beta_Share / |betaEtrSame|", float(ex["closureRatioRecon"]["value"]),
          beta_share / abs(float(calib["betaEtrSame"]["value"])), 1e-3)
    check("closureEtrRecon == case_study_samples All ETR", float(ex["closureEtrRecon"]["value"]),
          float(cs["csAllEtr"]["value"]), 1e-5)
    # The ratio's bootstrap interval (added 2026-12-27) must contain the point estimate.
    lo, hi = float(ex["closureRatioReconLo"]["value"]), float(ex["closureRatioReconHi"]["value"])
    mid = float(ex["closureRatioRecon"]["value"])
    check("closureRatioRecon inside its bootstrap interval", min(max(mid, lo), hi), mid, 1e-9)

    # GILTI-exposure sentences under the user-cost table (added 2026-12-27). The text says the
    # capex estimate is in Panel A with stars, and that no event-study year after 2016 is significant.
    rb = {(r["outcome"], r["variant"], r["term"]): r
          for r in csv.DictReader(open(INPUTS / "tables" / "cszz_reconciliation_robust.csv"))}
    check("draft_extras ucGiltiWideSicCapx == cszz_reconciliation_robust.csv",
          float(ex["ucGiltiWideSicCapx"]["value"]),
          float(rb[("log_capx", "SIC 3-digit x year", "gilti_exp")]["coef"]), 1e-5)
    tmax = float(ex["ucGiltiEsCapxPostMaxT"]["value"])
    check("GILTI capex event study: no year after 2016 significant at 10%", min(tmax, 1.645), tmax, 1e-9)
    # Employment sentences (added 2026-12-28): negative every year 2011-2015, positive every year
    # after, none after 2016 significant at 5%.
    tmax = float(ex["ucGiltiEsEmpPostMaxT"]["value"])
    check("GILTI employment event study: no year after 2016 significant at 5%", min(tmax, 1.96), tmax, 1e-9)
    pre, post = float(ex["ucGiltiEsEmpPreMax"]["value"]), float(ex["ucGiltiEsEmpPostMin"]["value"])
    check("GILTI employment event study: all 2011-2015 coefficients negative", min(pre, 0.0), pre, 1e-9)
    check("GILTI employment event study: all 2017-2023 coefficients positive", max(post, 0.0), post, 1e-9)

    # Shifted-share formula printed in Section 4.2 (added 2026-12-27) must reproduce Table 9.
    check("eq:ShiftedShare plug-in == gShiftedPreStatFiveEpsThree", float(ex["plugSharePrePct"]["value"]),
          float(calib["gShiftedPreStatFiveEpsThree"]["value"]), 1e-4)
    check("eq:ShiftedShare post share == gShiftedPostStatFiveEpsThree", float(ex["plugSharePostPct"]["value"]),
          float(calib["gShiftedPostStatFiveEpsThree"]["value"]), 1e-4)

    # 14. Cash versus book ETR (draft 6 since 2026-12-21): the book row is Table 7's ETR.
    check("draft_extras bookEtrPooled == Table 7 beta_ETR", float(ex["bookEtrPooled"]["value"]), beta_etr, 1e-5)

    if failures:
        print(f"Input consistency: {len(failures)} of {checks_run} checks FAILED\n")
        for f in failures:
            print(f"  - {f}")
        print(
            "\nThese files are built by different scripts. A failure usually means one was "
            "regenerated and another was not; rerun the full sequence in "
            "DRAFT2_BUILD_INSTRUCTIONS.md."
        )
        sys.exit(1)

    print(f"Input consistency: all {checks_run} cross-CSV checks agree")


if __name__ == "__main__":
    main()
