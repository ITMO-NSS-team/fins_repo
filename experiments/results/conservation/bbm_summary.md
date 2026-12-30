# BBM, outside the library (exp79): summary

Verdicts: BB1 NOT MET, BB2 MET, BB3 MET, BB4 MET, BB5 MET, BB6 MET, BB7 MET, BB8 NOT MET

| method | noise | runs | count right (counts) | median missing [range] |
|---|---|---|---|---|
| pencil, noise-aware count | 0 | 10 | 10/10 (3, 3, 3, 3, 3, 3, 3, 3, 3, 3) | 6.66e-16 [0.0e+00, 1.8e-15] |
| pencil, gap rule | 0 | 10 | 10/10 (3, 3, 3, 3, 3, 3, 3, 3, 3, 3) | 6.66e-16 [0.0e+00, 1.8e-15] |
| two-stage, reference library | 0 | 10 | 7/10 (3, 3, 0, 0, 3, 3, 3, 3, 0, 3) | 6.99e-01 [5.4e-01, 9.9e-01] |
| two-stage, oracle library | 0 | 10 | 10/10 (3, 3, 3, 3, 3, 3, 3, 3, 3, 3) | 0.00e+00 [0.0e+00, 8.9e-16] |
| dt (u_t by differences) | 0 | 10 | 9/10 (3, 3, 2, 3, 3, 3, 3, 3, 3, 3) | 1.68e-04 [9.5e-06, 6.0e-03] |
| sid (u_t by differences) | 0 | 10 | 0/10 (1, 1, 1, 1, 1, 2, 2, 1, 1, 2) | 1.50e-04 [7.4e-06, 4.7e-03] |
| zhan | 0 | 10 | 10/10 (3, 3, 3, 3, 3, 3, 3, 3, 3, 3) | 4.44e-16 [0.0e+00, 2.7e-15] |
| lead, degree filtration | 0 | 10 | 10/10 (3, 3, 3, 3, 3, 3, 3, 3, 3, 3) | 4.44e-16 [0.0e+00, 1.3e-15] |
| pencil, noise-aware count | 0.001 | 10 | 10/10 (3, 3, 3, 3, 3, 3, 3, 3, 3, 3) | 2.20e-08 [1.1e-08, 1.1e-07] |
| pencil, gap rule | 0.001 | 10 | 10/10 (3, 3, 3, 3, 3, 3, 3, 3, 3, 3) | 2.20e-08 [1.1e-08, 1.1e-07] |
| two-stage, reference library | 0.001 | 10 | 0/10 (1, 2, 2, 1, 1, 2, 1, 1, 1, 1) | 1.08e-01 [7.3e-02, 2.3e-01] |
| two-stage, oracle library | 0.001 | 10 | 10/10 (3, 3, 3, 3, 3, 3, 3, 3, 3, 3) | 2.95e-12 [2.8e-13, 5.5e-11] |
| dt (u_t by differences) | 0.001 | 10 | 10/10 (3, 3, 3, 3, 3, 3, 3, 3, 3, 3) | 5.18e-05 [3.4e-05, 3.0e-04] |
| sid (u_t by differences) | 0.001 | 10 | 0/10 (0, 0, 0, 0, 0, 0, 0, 0, 0, 0) | 5.78e-05 [3.6e-05, 3.0e-04] |
| zhan | 0.001 | 10 | 10/10 (3, 3, 3, 3, 3, 3, 3, 3, 3, 3) | 4.30e-08 [1.7e-08, 9.8e-08] |
| lead, degree filtration | 0.001 | 10 | 10/10 (3, 3, 3, 3, 3, 3, 3, 3, 3, 3) | 4.24e-08 [1.3e-08, 1.0e-07] |
| lead, degree filtration, low-passed | 0.001 | 10 | 10/10 (3, 3, 3, 3, 3, 3, 3, 3, 3, 3) | 5.58e-08 [8.6e-09, 2.4e-07] |
| pencil, noise-aware count | 0.01 | 10 | 6/10 (3, 3, 3, 3, 2, 2, 2, 3, 3, 2) | 2.69e-05 [5.2e-06, 1.3e-04] |
| pencil, gap rule | 0.01 | 10 | 10/10 (3, 3, 3, 3, 3, 3, 3, 3, 3, 3) | 2.69e-05 [5.2e-06, 1.3e-04] |
| two-stage, reference library | 0.01 | 10 | 0/10 (1, 2, 1, 1, 1, 1, 1, 1, 1, 2) | 1.50e-01 [8.9e-02, 1.9e-01] |
| two-stage, oracle library | 0.01 | 10 | 10/10 (3, 3, 3, 3, 3, 3, 3, 3, 3, 3) | 2.33e-10 [1.7e-11, 7.3e-09] |
| dt (u_t by differences) | 0.01 | 10 | 0/10 (6, 6, 6, 6, 6, 6, 6, 6, 6, 6) | 6.13e-03 [5.1e-04, 4.3e-02] |
| sid (u_t by differences) | 0.01 | 10 | 0/10 (0, 0, 0, 0, 0, 0, 0, 0, 0, 0) | 3.74e-01 [1.6e-01, 6.5e-01] |
| zhan | 0.01 | 10 | 10/10 (3, 3, 3, 3, 3, 3, 3, 3, 3, 3) | 1.14e-05 [7.6e-06, 2.3e-05] |
| lead, degree filtration | 0.01 | 10 | 0/10 (0, 0, 0, 0, 0, 0, 0, 0, 0, 0) | 3.00e+00 [3.0e+00, 3.0e+00] |
| lead, degree filtration, low-passed | 0.01 | 10 | 0/10 (0, 0, 0, 0, 0, 0, 0, 0, 0, 0) | 3.00e+00 [3.0e+00, 3.0e+00] |

Leading-term fits of every degree, without the threshold: median missing [range]
- plain, noise 0: 4.44e-16 [0.0e+00, 1.3e-15]
- plain, noise 0.001: 4.24e-08 [1.3e-08, 1.0e-07]
- low-passed, noise 0.001: 5.58e-08 [8.6e-09, 2.4e-07]
- plain, noise 0.01: 1.17e-05 [7.4e-06, 2.5e-05]
- low-passed, noise 0.01: 8.93e-05 [9.0e-06, 1.8e-04]

Weak SINDy's relative residual, range over the runs:
- reference library, noise 0: 4.29e-01 to 5.54e-01
- reference library, noise 0.001: 8.63e-02 to 1.45e-01
- reference library, noise 0.01: 3.99e-02 to 7.12e-02
- oracle library, noise 0: 5.59e-10 to 3.65e-09
- oracle library, noise 0.001: 9.07e-05 to 1.09e-04
- oracle library, noise 0.01: 8.72e-04 to 1.03e-03

Noise detection: clean runs undetected 10, noisy runs detected 20.
