# Two-stage route and ablations of the conservation pencil (exp75, exp76): summary

Verdicts: TS1 MET, TS2 MET, TS3 MET, TS4 MET, AB1 MET, AB2 MET, AB3 NOT MET, AB4 MET, AB5 MET, AB6 MET, AB7 MET, AB8 MET

## Two-stage route (exp75) against the pencil; missing in the clean metric

| equation, library | noise | true terms | hard count right | hard missing (median, max) | pencil reading count right | pencil reading missing | the pencil (denoised): count right, missing |
|---|---|---|---|---|---|---|---|
| kdv, reference | 0 | 10/10 | 10/10 | 6.6e-14, 8.2e-12 | 10/10 | 9.9e-14 | 10/10, 9.9e-14 |
| kdv, reference | 0.001 | 10/10 | 10/10 | 2.1e-09, 1.3e-08 | 0/10 | 8.7e-01 | 0/10, 1.6e-02 |
| kdv, reference | 0.01 | 10/10 | 10/10 | 4.7e-07, 5.8e-06 | 0/10 | 1.2e+00 | 0/10, 8.9e-01 |
| ks, reference | 0 | 10/10 | 10/10 | 0.0e+00, 6.7e-16 | 10/10 | 1.1e-16 | 10/10, 0.0e+00 |
| ks, reference | 0.001 | 10/10 | 10/10 | 0.0e+00, 4.4e-16 | 0/10 | 2.9e-10 | 10/10, 2.2e-09 |
| ks, reference | 0.01 | 10/10 | 10/10 | 1.1e-16, 4.4e-16 | 3/10 | 2.6e-09 | 10/10, 4.3e-07 |
| burgers, reference | 0 | 10/10 | 10/10 | 0.0e+00, 6.7e-16 | 10/10 | 2.2e-16 | 10/10, 0.0e+00 |
| burgers, reference | 0.001 | 10/10 | 10/10 | 0.0e+00, 6.7e-16 | 10/10 | 0.0e+00 | 10/10, 3.7e-09 |
| burgers, reference | 0.01 | 10/10 | 10/10 | 0.0e+00, 6.7e-16 | 10/10 | 0.0e+00 | 10/10, 4.7e-07 |
| bo, oracle | 0 | 10/10 | 10/10 | 2.6e-10, 2.4e-09 | 10/10 | 2.6e-10 | 10/10, 3.0e-14 |
| bo, oracle | 0.001 | 10/10 | 10/10 | 4.2e-12, 4.0e-11 | 10/10 | 7.3e-11 | 2/10, 9.3e-05 |
| bo, oracle | 0.01 | 10/10 | 10/10 | 6.0e-10, 1.6e-08 | 8/10 | 1.4e-06 | 10/10, 1.6e-02 |
| bo, reference | 0 | 0/10 | 10/10 | 5.9e-01, 9.9e-01 | 10/10 | 5.9e-01 | 10/10, 3.0e-14 |
| bo, reference | 0.001 | 0/10 | 1/10 | 6.1e-01, 9.0e-01 | 1/10 | 1.1e+00 | 2/10, 9.3e-05 |
| bo, reference | 0.01 | 0/10 | 0/10 | 6.1e-01, 8.8e-01 | 0/10 | 1.2e+00 | 10/10, 1.6e-02 |

## Audit of the learned steppers by the two-stage route (exp75 --op stepper)

| stepper | identified equation | hard count | one-step drift over spread, ranks 2-14: stepper | identified equation | the pencil through the rollouts (K 64) |
|---|---|---|---|---|---|
| s42 | -0.99985 d3(u^1) -2.99908 d1(u^2) | 7 | 5.4e-10 1.0e-09 2.3e-09 4.8e-09 4.2e-07 5.4e-05 1.6e-03 | 2.9e-37 1.1e-36 1.2e-14 5.3e-14 1.2e-12 3.6e-11 1.0e-10 | 4.3e-05 3.8e-05 7.1e-05 1.5e-04 5.7e-03 1.7e+00 2.8e+01 |
| s43 | -1.00049 d3(u^1) -3.00219 d1(u^2) | 7 | 5.8e-09 1.8e-08 3.3e-08 6.6e-08 1.4e-05 1.4e-02 1.5e+00 | 2.9e-37 1.6e-36 1.9e-14 9.1e-14 1.0e-12 1.5e-11 2.7e-11 | 4.5e-04 1.4e-03 2.8e-03 4.8e-03 3.6e-02 6.8e+00 2.7e+02 |
| s44 | -0.997921 d3(u^1) -2.9914 d1(u^2) | 7 | 3.1e-10 5.5e-10 6.8e-10 2.2e-09 2.5e-07 2.6e-04 7.2e-02 | 4.8e-37 2.4e-36 3.9e-13 1.5e-12 1.2e-11 3.9e-10 3.3e-09 | 2.6e-05 4.7e-05 6.5e-05 1.3e-04 1.3e-03 9.3e-02 1.9e+00 |

## Normaliser (exp76 posthoc): own count right / median missing at k_true

| setting | runs | D | diag(D) | identity | diag(D) count above D's |
|---|---|---|---|---|---|
| kdv exact clean | 10 | 10/10, 9.9e-14 | 0/10, 9.7e-14 | 0/10, 3.8e-01 | 10/10 |
| bo exact clean | 10 | 10/10, 3.0e-14 | 2/10, 3.0e-14 | 10/10, 5.6e-14 | 8/10 |
| ks exact clean | 10 | 10/10, 0.0e+00 | 10/10, 1.1e-16 | 10/10, 2.2e-16 | 0/10 |
| burgers exact clean | 10 | 10/10, 0.0e+00 | 10/10, 0.0e+00 | 10/10, 2.2e-16 | 0/10 |
| kdv denoised 0.001 | 10 | 0/10, 1.6e-02 | 0/10, 7.7e-01 | 0/10, 9.6e-01 | 10/10 |
| kdv denoised 0.01 | 10 | 0/10, 8.9e-01 | 0/10, 9.7e-01 | 0/10, 1.0e+00 | 10/10 |
| bo denoised 0.001 | 10 | 2/10, 9.3e-05 | 0/10, 9.4e-05 | 9/10, 9.1e-05 | 10/10 |
| bo denoised 0.01 | 10 | 10/10, 1.6e-02 | 0/10, 2.5e-02 | 0/10, 2.2e-02 | 10/10 |
| ks denoised 0.001 | 10 | 10/10, 2.2e-09 | 10/10, 2.2e-09 | 10/10, 2.2e-09 | 0/10 |
| ks denoised 0.01 | 10 | 10/10, 4.3e-07 | 5/10, 4.2e-07 | 10/10, 4.3e-07 | 5/10 |
| burgers denoised 0.001 | 10 | 10/10, 3.7e-09 | 10/10, 3.7e-09 | 9/10, 3.7e-09 | 0/10 |
| burgers denoised 0.01 | 10 | 10/10, 4.7e-07 | 10/10, 4.7e-07 | 0/10, 4.7e-07 | 0/10 |
| kdv learned | 3 | 0/3, 9.3e-01 | 1/3, 1.0e+00 | 0/3, 1.1e+00 | 1/3 |

## Count rule (exp76 posthoc): runs counted right, fixed thresholds on |lambda| and the gap rule

| setting | runs | tau 1e-10 | tau 1e-08 | tau 1e-06 | tau 0.0001 | tau 0.01 | gap |
|---|---|---|---|---|---|---|---|
| kdv exact clean | 10 | 9 | 10 | 10 | 10 | 10 | 10 |
| bo exact clean | 10 | 10 | 10 | 10 | 10 | 0 | 10 |
| ks exact clean | 10 | 10 | 10 | 10 | 10 | 10 | 10 |
| burgers exact clean | 10 | 7 | 10 | 10 | 10 | 10 | 10 |
| kdv denoised 0.001 | 10 | 0 | 0 | 0 | 0 | 7 | 0 |
| kdv denoised 0.01 | 10 | 0 | 0 | 0 | 0 | 6 | 0 |
| bo denoised 0.001 | 10 | 0 | 0 | 10 | 0 | 0 | 2 |
| bo denoised 0.01 | 10 | 0 | 0 | 0 | 9 | 0 | 10 |
| ks denoised 0.001 | 10 | 0 | 2 | 10 | 10 | 10 | 10 |
| ks denoised 0.01 | 10 | 0 | 0 | 2 | 10 | 10 | 10 |
| burgers denoised 0.001 | 10 | 0 | 10 | 10 | 10 | 0 | 10 |
| burgers denoised 0.01 | 10 | 0 | 0 | 10 | 10 | 0 | 10 |
| kdv learned | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| K 1 kdv | 10 | 10 | 10 | 10 | 0 | 0 | 10 |
| K 2 kdv | 10 | 10 | 10 | 10 | 0 | 0 | 10 |
| K 4 kdv | 10 | 10 | 10 | 10 | 10 | 0 | 10 |
| K 8 kdv | 10 | 10 | 10 | 10 | 10 | 0 | 10 |
| K 16 kdv | 10 | 10 | 10 | 10 | 10 | 8 | 10 |
| K 32 kdv | 10 | 10 | 10 | 10 | 10 | 10 | 10 |
| K 1 bo | 10 | 10 | 10 | 0 | 0 | 0 | 0 |
| K 2 bo | 10 | 10 | 10 | 0 | 0 | 0 | 0 |
| K 4 bo | 10 | 10 | 10 | 10 | 0 | 0 | 0 |
| K 8 bo | 10 | 10 | 10 | 10 | 0 | 0 | 2 |
| K 16 bo | 10 | 10 | 10 | 10 | 4 | 0 | 9 |
| K 32 bo | 10 | 10 | 10 | 10 | 10 | 0 | 10 |

## Readout (exp76 posthoc): median coefficient error per run, raw eigenvectors / graded readout

| setting | runs | raw (median over runs) | graded (median over runs) | graded below raw |
|---|---|---|---|---|
| kdv exact clean | 10 | 4.7e+01 | 7.8e-10 | 10/10 |
| bo exact clean | 10 | 1.9e+14 | 6.0e-11 | 10/10 |
| kdv denoised 0.001 | 10 | 2.3e+00 | 2.8e-02 | 10/10 |
| kdv denoised 0.01 | 10 | 2.1e+00 | 3.9e-01 | 7/10 |
| bo denoised 0.001 | 10 | 1.9e+00 | 1.1e-02 | 10/10 |
| bo denoised 0.01 | 10 | 2.1e+00 | 6.5e-02 | 10/10 |
| kdv learned | 3 | 5.1e+00 | 2.2e-01 | 3/3 |

KS and Burgers runs record no readout (one density: exp73 stores no ranks for them).

## Class without the quotient (exp76 raw, KdV, 134 monomials)

| arm | count (runs right) | counts | median missing |
|---|---|---|---|
| fins_plain | 0/10 | 1-40 | 4.1e+00 |
| fins_range | 10/10 | 7-7 | 1.0e-13 |
| dt_eq_plain | 0/10 | 39-40 | 6.7e+00 |
| dt_eq_range | 10/10 | 7-7 | 1.7e-13 |
| zhan | 0/10 | 80-83 | 1.0e+00 |
| sid_eq | 0/10 | 86-90 | 1.8e-13 |

## Horizon K (exp73 --K, posthoc): own count right / median missing

| setting | K 1 | K 2 | K 4 | K 8 | K 16 | K 32 | K 64 |
|---|---|---|---|---|---|---|---|
| kdv clean | 10/10, 3.9e-12 | 10/10, 2.9e-12 | 10/10, 1.3e-12 | 10/10, 2.3e-13 | 10/10, 1.0e-13 | 10/10, 9.3e-14 | 10/10, 9.9e-14 |
| bo clean | 0/10, 1.0e-12 | 0/10, 9.9e-13 | 0/10, 8.3e-13 | 2/10, 1.3e-13 | 9/10, 1.5e-14 | 10/10, 1.6e-14 | 10/10, 3.0e-14 |
| kdv 1e-2 denoised | - | 1/10, 1.6e+00 | 0/10, 1.4e+00 | 0/10, 1.1e+00 | 0/10, 1.0e+00 | 0/10, 9.3e-01 | 0/10, 8.9e-01 |

## Noise handling (exp73, posthoc): own count right / median missing

| equation | noise | plain | low-pass only | lag only | both |
|---|---|---|---|---|---|
| kdv | 1e-3 | 0/10, 1.9e+00 | 0/10, 8.7e-01 | 0/10, 1.3e+00 | 0/10, 1.6e-02 |
| kdv | 1e-2 | 0/10, 2.0e+00 | 0/10, 1.2e+00 | 0/10, 1.9e+00 | 0/10, 8.9e-01 |
| bo | 1e-3 | 10/10, 5.3e-04 | 4/10, 2.6e-03 | 3/10, 1.1e-03 | 2/10, 9.3e-05 |
| bo | 1e-2 | 10/10, 1.3e-02 | 6/10, 5.4e-02 | 6/10, 2.8e-02 | 10/10, 1.6e-02 |
| ks | 1e-3 | 10/10, 1.3e-08 | - | - | 10/10, 2.2e-09 |
| ks | 1e-2 | 10/10, 1.0e-06 | - | - | 10/10, 4.3e-07 |
| burgers | 1e-3 | 10/10, 4.8e-08 | - | - | 10/10, 3.7e-09 |
| burgers | 1e-2 | 10/10, 2.0e-06 | - | - | 10/10, 4.7e-07 |

## Ported baselines under noise (exp73, clean metric): own count right / median missing at k_true

| equation | noise | method | plain | low-passed | the pencil (denoised) |
|---|---|---|---|---|---|
| kdv | 0.001 | zhan | 0/10, 2.1e+00 | 0/10, 1.1e+00 | 1.6e-02 |
| kdv | 0.001 | lead | 0/10, 4.0e+00 | 0/10, 3.0e+00 | 1.6e-02 |
| kdv | 0.001 | sid | 0/10, 2.7e+00 | 1/10, 2.6e+00 | 1.6e-02 |
| kdv | 0.001 | dt | 0/10, 2.4e+00 | 0/10, 1.9e+00 | 1.6e-02 |
| kdv | 0.01 | zhan | 0/10, 2.2e+00 | 0/10, 1.6e+00 | 8.9e-01 |
| kdv | 0.01 | lead | 0/10, 7.0e+00 | 0/10, 7.0e+00 | 8.9e-01 |
| kdv | 0.01 | sid | 0/10, 3.1e+00 | 0/10, 3.5e+00 | 8.9e-01 |
| kdv | 0.01 | dt | 0/10, 2.6e+00 | 0/10, 2.4e+00 | 8.9e-01 |
| bo | 0.001 | zhan | 0/10, 7.5e-04 | 0/10, 4.2e-03 | 9.3e-05 |
| bo | 0.001 | lead | 10/10, 4.8e-07 | 10/10, 4.1e-07 | 9.3e-05 |
| bo | 0.001 | sid | 1/10, 6.9e-01 | 1/10, 7.9e-01 | 9.3e-05 |
| bo | 0.001 | dt | 0/10, 4.1e-01 | 0/10, 3.2e-01 | 9.3e-05 |
| bo | 0.01 | zhan | 0/10, 3.2e-02 | 0/10, 4.4e-01 | 1.6e-02 |
| bo | 0.01 | lead | 0/10, 3.0e+00 | 0/10, 3.0e+00 | 1.6e-02 |
| bo | 0.01 | sid | 1/10, 2.1e+00 | 0/10, 2.0e+00 | 1.6e-02 |
| bo | 0.01 | dt | 0/10, 1.1e+00 | 1/10, 1.2e+00 | 1.6e-02 |

## Registered noise rows re-scored: median missing in the clean metric and in the data metric (where they were registered; conslaw.missing as fixed on 06.11)

| row | runs | count right | clean metric | data metric |
|---|---|---|---|---|
| n1e-3 fins_kdv | 10 | 0 | 1.88e+00 | 1.98e+00 |
| n1e-3 fins-dn_kdv | 10 | 0 | 1.61e-02 | 2.26e-02 |
| n1e-2 fins_kdv | 10 | 0 | 1.98e+00 | 2.55e+00 |
| n1e-2 fins-dn_kdv | 10 | 0 | 8.89e-01 | 8.15e-01 |
| n1e-2 fins-dn_bo | 10 | 10 | 1.56e-02 | 1.28e-02 |
