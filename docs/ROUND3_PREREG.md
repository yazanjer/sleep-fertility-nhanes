# Study Round 3 - pre-specified analysis plan (graded fertility-difficulty outcome)

Written 2026-12-20, before any association between a sleep exposure and the round-3 outcome was computed. The commit
that adds this file is the pre-specification cited in the manuscript. Deviations are reported as deviations.

## 0. Why this round, and what was known
- An outcome on which sleep may matter more was sought, such as time to pregnancy (TTP).
  No open dataset links TTP with sleep: NHANES records only whether a woman ever tried for >= 12 months to become
  pregnant (RHQ074) and whether she ever saw a doctor or other medical provider because she was unable to become
  pregnant (RHQ076); PRESTO and LIFE are not openly available. The authors chose (2026-12-20) the closest open
  proxy: a graded NHANES outcome.
- Known before this plan (same participants, rounds 1-2): RHQ074 binary, adjusted ORs short sleep 1.75, frequent
  snoring 1.41, late weekday midpoint 1.51 (nominal p < 0.05, none Holm-significant over 9 exposures); self-reported
  sleep added no discrimination for RHQ074 (weighted AUROC 0.689 vs 0.688) and +0.006/+0.007 for RHQ076 (sensitivity
  analysis, LR 0.714 -> 0.721). The round-3 cross-tabulation (outcome levels only) was inspected to define levels:
  RHQ074 = 1 & RHQ076 = 1: 161; RHQ074 = 1 & RHQ076 = 2: 144; RHQ074 = 2 & RHQ076 = 1: 33; neither: 2,309.
- Because the outcome components overlap with round 1, round 3 is not an independent replication; it asks whether
  the sleep associations follow a gradient of severity of fertility difficulty.

## 1. Cohort and outcome
Round-1 main cohort (NHANES 2015-2016 + 2017-March 2020, women 20-44 y, MEC-examined, RHQ074 answered, sleep
duration available; n = 2,647), combined MEC weights `w_comb`, design `strata_u` / `cluster_u`.
Graded outcome G (ordered):
- G = 0: no fertility difficulty (RHQ074 = 2 and RHQ076 = 2);
- G = 1: >= 12 months of trying without seeing a provider (RHQ074 = 1 and RHQ076 = 2) - delayed conception, untreated;
- G = 2: saw a provider because unable to become pregnant (RHQ076 = 1) - clinically recognised difficulty.
Rationale: G is an ordinal proxy for prolonged time to pregnancy (no delay < delay < delay severe or persistent enough
to seek care).

## 2. Exposures and covariates (identical to round 1)
Exposures (9): short_sleep (< 7 h, adjusted also for long_sleep), long_sleep (> 9 h, adjusted also for short_sleep),
sj_ge2 (|social jetlag| >= 2 h), late_mid (weekday midpoint >= 03:00), trouble_sleep_dr, snore_freq3 (snoring
>= 3 nights/week), sleepy_often, sleep_dur_avg (per hour), abs_social_jetlag (per hour).
Core covariates: age, race/ethnicity, education, marital status, income-to-poverty ratio, BMI, smoking,
PHQ-7 (sleep item excluded). Complete cases.

## 3. Models, hypotheses and tests
**Model.** Survey-weighted proportional-odds (cumulative logit) regression, pseudo-maximum likelihood with
Taylor-linearised (PSU-within-stratum) sandwich covariance; design df = PSUs - strata. Effect = common OR for being in
a higher category of G (OR_ord). Implementation `src/sleepinfert/round3.py`, validated against the round-1 binary
survey logit (K = 2 must reproduce `design_logit` to 1e-4).

**H1 (primary; Holm family of 9).** For each exposure, adjusted OR_ord != 1 (two-sided Wald t). Holm over the 9 p.
**H2 (focused family of 3; disclosed as selected from round-1 results on overlapping data).** short_sleep, snore_freq3,
late_mid: adjusted OR_ord > 1, Holm over 3.
**H3 (severity gradient, descriptive + test).** Separate survey-weighted binary logits, same adjustment:
(a) G = 1 vs G = 0; (b) G = 2 vs G = 0. Reported for every exposure. Proportional-odds check: the ratio OR(b)/OR(a) is reported descriptively for each exposure;
no formal test.
**H4 (dose-response, short-sleep direction).** Sleep duration categories < 6, 6-<7, 7-9 (reference), > 9 h in the
ordinal model; p for linear trend over the three categories <= 9 h (scores 5.5, 6.5, 8). Reported, no correction.
**Prediction (reported from existing results, no new runs).** The round-1 sensitivity analysis already gives the
discrimination of RHQ076 (G = 2); no new prediction models are fitted in round 3.

**Pre-specified sensitivity analyses (H1, all 9 exposures):** (S1) excluding currently pregnant women; (S2)
unweighted; (S3) additionally adjusted for ever pregnant; (S4) restricted to married / living with partner.

Determinism: the models are deterministic (no random seeds). Design-based 95% CIs use t(ddf).
Support criterion stated in the paper: an exposure is called associated with fertility difficulty only if its H1
Holm-adjusted p < 0.05 (or H2 Holm p < 0.05, labelled as the focused, round-1-informed family).
