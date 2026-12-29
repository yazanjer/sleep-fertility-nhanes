# Study Round 2 - pre-specified analysis plan (objective sleep and rest-activity rhythms)

Written 2026-12-19, before any round-2 feature was computed and before any association between an objective
(accelerometer) variable and the outcome was examined. The commit that adds this file is the pre-specification
cited in the manuscript. Any deviation from this plan is reported in the manuscript as a deviation.

## 0. What was known when this plan was written
- Round 1 (NHANES 2015-2016 + 2017-March 2020, n = 2,647, self-reported sleep): self-reported sleep added no
  discrimination over covariates (weighted AUROC 0.689 vs 0.688); adjusted ORs: short sleep 1.75, frequent snoring
  1.41, late weekday midpoint 1.51. In round 1, cycle H (2013-2014) entered only a harmonised sensitivity analysis
  with self-reported weekday sleep hours and trouble sleeping.
- Feasibility checks done on 2026-12-19 (no outcome association examined):
  - RHQ074 (tried >= 12 months to become pregnant) is present in RHQ_H (2013-2014) and absent from RHQ_G
    (2011-2012). Wrist accelerometry with sleep/wake/non-wear classification therefore overlaps with the outcome
    only in cycle H.
  - Minute-level files (PAXMIN) are not served at the standard DataFiles path; hourly summaries PAXHR_H
    (145 MB; per hour: wake-wear, sleep-wear, non-wear and unknown minutes, MIMS sum, lux), daily summaries
    PAXDAY_H and header PAXHD_H (recording start time PAXFTIME, status PAXSTS) are available.
  - Counts: women 20-44 y, MEC-examined, RHQ074 answered: 1,106 (137 cases); with accelerometer data (PAXSTS = 1):
    1,000 (129 cases); with >= 3 days of >= 16 h wear: 863 (108 cases); >= 4 days: 827 (101 cases).
- Power (approximate): with n ~ 860, prevalence ~ 12.5% and design effect 1.5, a two-sided 5% test has ~80% power
  for an adjusted OR of about 1.4 per SD. Discrimination gains below ~0.03 AUROC cannot be resolved.

## 1. Cohort (cycle H, 2013-2014)
Women aged 20-44 y, MEC-examined (WTMEC2YR > 0), RHQ074 in {1, 2}, PAXSTS = 1, and >= 3 valid days.
Valid day: calendar day with >= 16 h (960 min) of wear (wake-wear + sleep-wear minutes, PAXDAY_H).
Valid night: noon-to-noon window with >= 20 h of wear in PAXHR_H and >= 1 h classified sleep-wear.
Participants need >= 3 valid nights for the night-level metrics (otherwise those metrics are missing and imputed
inside folds for prediction; complete cases for association models).
Outcome y = 1 if RHQ074 = 1. Weights: WTMEC2YR; design: SDMVSTRA / SDMVPSU.

## 2. Objective features (set A), from PAXHR_H hourly records (clock hour = PAXFTIME + PAXSSNHP / 80 s)
For each participant, hours with < 30 min of wear are treated as missing.
1. `act_sleep_dur` - mean nightly sleep-wear minutes per valid noon-to-noon window (h).
2. `act_sleep_dur_sd` - SD of nightly sleep (h).
3. `act_mid` - mean sleep midpoint: circular centre of mass of sleep-wear minutes within each window
   (hours after 18:00).
4. `act_mid_sd` - SD of nightly midpoints (h).
5. `act_eff` - sleep-period efficiency: sleep minutes / wear minutes between the first and last hour of the window
   with >= 30 sleep minutes.
6. `act_day_sleep` - mean daily sleep-wear minutes between 10:00 and 20:00 (h; daytime napping).
7. `act_sri` - hourly sleep regularity index: 200 x P(same majority state, sleep vs wake, at hours t and t + 24 h) - 100,
   over hour pairs both worn.
8. `act_is` - interdaily stability, 9. `act_iv` - intradaily variability, 10. `act_ra` - relative amplitude
   (M10 - L5) / (M10 + L5), all from hourly MIMS (van Someren et al. non-parametric definitions; hourly series
   restricted to complete days for IS).
11. `act_l5_onset`, 12. `act_m10_onset` - clock onset of the least-active 5 h and most-active 10 h of the average
   24-h profile (L5 onset on hours-after-18:00 axis).
13. `act_mims` - mean daily MIMS (activity volume; used as an adjustment variable, not as a sleep metric).

Composite **Circadian Disruption Index (CDI)** = mean of the z-scores (weighted mean/SD over the analytic cohort)
of: -`act_ra`, -`act_is`, `act_iv`, `act_mid_sd`, -`act_sri`. Higher = more disrupted.

## 3. Hypotheses, endpoints and tests

**H1 (primary).** Greater circadian disruption is associated with higher odds of infertility.
Endpoint: adjusted OR per 1 SD of CDI from a survey-weighted logistic regression (Taylor-linearised design SEs, design
df = PSUs - strata) adjusted for the round-1 core covariates: age, race/ethnicity, education, marital status,
income-to-poverty ratio, BMI, smoking, PHQ depressive symptoms (7 items, sleep item excluded). Complete cases.
Test: two-sided Wald t, alpha = 0.05. Supported if OR > 1 and p < 0.05.

**H2 (secondary, Holm family of 12).** Each of features 1-12 (per SD; `act_l5_onset`, `act_m10_onset`, `act_mid`
per SD as continuous) - same model as H1. Holm correction over the 12 p-values.

**H3 (secondary, discrimination; Holm family of 3 models).** Repeated nested CV (5 repeats x 5 folds; inner 3-fold
random search, 12 configurations; in-fold imputation/scaling/encoding; Platt recalibration on inner OOF; survey-weighted
AUROC), exactly the round-1 pipeline. Models: LR (L2), LightGBM, CatBoost. Feature sets:
C (round-1 covariates), C+SR (C + self-reported sleep hours SLD010H and told-doctor trouble sleeping SLQ050),
C+A (C + features 1-13 + CDI), C+SR+A. Primary contrast: C+A vs C, per model: mean fold-level weighted AUROC difference,
Nadeau-Bengio corrected resampled t-test, Holm over the 3 models. Secondary contrasts (reported, Holm within each
contrast family): C+A vs C+SR; C+SR+A vs C+SR.

**H4 (secondary, clinically oriented, descriptive with PSU bootstrap 95% CIs, 2,000 replicates; LR model):**
(a) weighted prevalence among the top decile of predicted risk divided by the overall prevalence (enrichment),
C+A vs C; (b) net benefit (decision curve) at thresholds 0.05, 0.10, 0.15, 0.20 for C+A vs C. Recalibrated out-of-fold
predictions are averaged over the 5 repeats per participant.

**Pre-specified sensitivity analyses for H1** (reported regardless of outcome): (S1) >= 4 valid days;
(S2) additionally adjusted for `act_mims`; (S3) excluding currently pregnant women; (S4) additionally adjusted for
self-reported sleep hours; (S5) unweighted logistic regression.

**Descriptive (not tested):** agreement between self-reported (SLD010H) and actigraphic sleep duration (weighted mean
difference, correlation); weighted restricted cubic spline (4 knots at 5/35/65/95th percentiles) of adjusted log-odds
versus actigraphic sleep duration and versus CDI.

## 4. What is NOT done
No change of cohort rules, valid-day rules, covariates, feature definitions or primary endpoint after seeing results.
No selection of subsets, seeds or models by outcome. All of H1-H4 and S1-S5 are reported. Round-1 results stay in the
paper as Study 1; round 2 is Study 2.

## 5. Compute
CPU machine; derived per-person
features (no raw minute/hour data) to results/.
