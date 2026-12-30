# exp73 / exp74: conserved densities and multipliers (seeds 42-51, data seed 1000 + s)

| pde | condition | method | true | count = true (counts) | missing (registered computation), median [range] | missing (scaled metric), median [range] |
|---|---|---|---|---|---|---|
| kdv | clean | dt-eq | 7 | 10/10 (7, 7, 7, 7, 7, 7, 7, 7, 7, 7) | 7.5e-09 [4.7e-14 .. 1.6e-04] | 1.8e-13 [1.4e-14 .. 1.6e-12] |
| bo | clean | dt-fd | 4 | 0/10 (3, 3, 3, 3, 3, 3, 3, 3, 3, 3) | 9.5e-02 [4.0e-02 .. 1.7e-01] | 9.5e-02 [4.0e-02 .. 1.7e-01] |
| burgers | clean | dt-fd | 1 | 10/10 (1, 1, 1, 1, 1, 1, 1, 1, 1, 1) | 0.0e+00 [0.0e+00 .. 2.2e-16] | 0.0e+00 [0.0e+00 .. 6.7e-16] |
| kdv | clean | dt-fd | 7 | 0/10 (4, 5, 4, 4, 4, 4, 5, 4, 4, 5) | 9.1e-01 [4.0e-01 .. 1.5e+00] | 1.6e+00 [8.5e-01 .. 1.9e+00] |
| ks | clean | dt-fd | 1 | 10/10 (1, 1, 1, 1, 1, 1, 1, 1, 1, 1) | 0.0e+00 [0.0e+00 .. 0.0e+00] | 0.0e+00 [0.0e+00 .. 2.2e-16] |
| bo | clean | fins | 4 | 10/10 (4, 4, 4, 4, 4, 4, 4, 4, 4, 4) | 1.3e-13 [8.9e-16 .. 6.3e-13] | 3.0e-14 [0.0e+00 .. 4.7e-13] |
| burgers | clean | fins | 1 | 10/10 (1, 1, 1, 1, 1, 1, 1, 1, 1, 1) | 0.0e+00 [0.0e+00 .. 4.4e-16] | 0.0e+00 [0.0e+00 .. 6.7e-16] |
| kdv | clean | fins | 7 | 10/10 (7, 7, 7, 7, 7, 7, 7, 7, 7, 7) | 7.3e-09 [1.2e-14 .. 1.4e-03] | 9.9e-14 [5.3e-15 .. 6.7e-13] |
| ks | clean | fins | 1 | 10/10 (1, 1, 1, 1, 1, 1, 1, 1, 1, 1) | 0.0e+00 [0.0e+00 .. 2.2e-16] | 0.0e+00 [0.0e+00 .. 6.7e-16] |
| bo | clean | lead | 4 | 10/10 (4, 4, 4, 4, 4, 4, 4, 4, 4, 4) | 2.9e-13 [4.4e-16 .. 1.6e-11] | 4.4e-16 [0.0e+00 .. 6.2e-15] |
| kdv | clean | lead | 7 | 10/10 (7, 7, 7, 7, 7, 7, 7, 7, 7, 7) | 7.3e-09 [1.6e-14 .. 1.4e-03] | 3.0e-14 [3.6e-15 .. 9.0e-13] |
| kdv | clean | sid-eq | 7 | 0/10 (14, 14, 14, 13, 15, 15, 14, 14, 15, 15) | 7.5e-09 [1.6e-14 .. 1.6e-04] | 1.7e-13 [1.6e-14 .. 1.6e-12] |
| bo | clean | sid-fd | 4 | 0/10 (7, 7, 7, 6, 7, 9, 7, 8, 7, 7) | 1.0e-01 [4.8e-02 .. 5.1e-01] | 1.0e-01 [4.8e-02 .. 5.1e-01] |
| burgers | clean | sid-fd | 1 | 10/10 (1, 1, 1, 1, 1, 1, 1, 1, 1, 1) | 0.0e+00 [0.0e+00 .. 6.7e-16] | 0.0e+00 [0.0e+00 .. 0.0e+00] |
| kdv | clean | sid-fd | 7 | 0/10 (12, 14, 13, 11, 13, 14, 12, 13, 15, 15) | 8.9e-01 [6.6e-01 .. 1.5e+00] | 1.7e+00 [9.7e-01 .. 2.0e+00] |
| ks | clean | sid-fd | 1 | 10/10 (1, 1, 1, 1, 1, 1, 1, 1, 1, 1) | 0.0e+00 [0.0e+00 .. 6.7e-16] | 0.0e+00 [0.0e+00 .. 4.4e-16] |
| bo | clean | zhan | 4 | 0/10 (12, 12, 13, 13, 12, 13, 12, 14, 13, 14) | 1.1e-13 [0.0e+00 .. 2.6e-13] | 8.9e-16 [0.0e+00 .. 1.1e-14] |
| burgers | clean | zhan | 1 | 5/10 (1, 2, 1, 1, 1, 2, 2, 2, 1, 2) | 0.0e+00 [0.0e+00 .. 6.7e-16] | 0.0e+00 [0.0e+00 .. 1.1e-15] |
| kdv | clean | zhan | 7 | 0/10 (15, 15, 18, 16, 15, 18, 14, 20, 17, 18) | 7.3e-09 [2.6e-14 .. 1.4e-03] | 8.1e-14 [3.6e-15 .. 9.7e-13] |
| ks | clean | zhan | 1 | 0/10 (5, 5, 5, 5, 5, 5, 5, 5, 5, 5) | 0.0e+00 [0.0e+00 .. 6.7e-16] | 2.2e-16 [0.0e+00 .. 6.7e-16] |
| kdv | n1e-2 | fins | 7 | 0/10 (3, 3, 4, 3, 3, 3, 3, 3, 3, 3) | 1.1e+00 [9.0e-01 .. 1.1e+00] | 2.6e+00 [2.3e+00 .. 2.8e+00] |
| bo | n1e-2 | fins-dn | 4 | 10/10 (4, 4, 4, 4, 4, 4, 4, 4, 4, 4) | 1.3e-02 [5.5e-03 .. 2.4e-02] | 1.3e-02 [5.5e-03 .. 2.4e-02] |
| kdv | n1e-2 | fins-dn | 7 | 0/10 (5, 5, 6, 5, 6, 5, 6, 5, 5, 5) | 5.8e-01 [1.6e-01 .. 8.9e-01] | 8.2e-01 [2.0e-01 .. 1.0e+00] |
| kdv | n1e-3 | dt-fd | 7 | 0/10 (2, 22, 1, 24, 4, 24, 2, 24, 2, 22) | 1.1e+00 [9.8e-01 .. 1.1e+00] | 2.3e+00 [2.0e+00 .. 2.7e+00] |
| kdv | n1e-3 | fins | 7 | 0/10 (4, 4, 4, 4, 4, 4, 4, 4, 4, 4) | 1.1e+00 [9.4e-01 .. 1.1e+00] | 2.0e+00 [1.8e+00 .. 2.2e+00] |
| kdv | n1e-3 | fins-dn | 7 | 0/10 (5, 5, 6, 5, 6, 5, 6, 6, 6, 6) | 8.6e-03 [3.1e-03 .. 5.0e-02] | 2.3e-02 [7.1e-03 .. 8.9e-02] |

## Verdicts (registered computation of missing)

- CL1: NOT MET -- count 7 on 10/10, missing <= 1e-4 on 9/10, coefficients on 10/10 (max by rank {2: 0.0, 4: 0.0, 6: 8.145297830225077e-09, 8: 9.11820718219695e-09, 10: 2.0452098368607273e-08, 12: 3.0636725074318415e-07, 14: 1.122554123144614e-05})
- CL4: MET -- ranks 2/4/6 <= 1e-4 on [10, 10, 10], rank 8 <= 1e-3 on 10, rank 10 <= 1e-2 on 10 (of 10)
- CL2: MET -- count 4 and missing <= 1e-8 on 10/10
- CL3: MET -- KS 10/10, Burgers 10/10
- CL5: NOT MET -- FD missing >= 0.5 on 9/10; equation's u_t <= 1e-5 on 7/10
- CL6: MET -- sid count != 7 on 10/10, zhan on 10/10, lead 7 and <= 1e-4 on 9/10
- CL7: NOT MET -- plain 1e-3 >= 0.5 on 10/10; --denoise 1e-3 <= 0.05 on 10/10, 1e-2 <= 0.2 on 1/10
- CL8: MET -- fins below dt on 10/10; --denoise 1e-2 <= 0.1 on 10/10
- MU1: MET -- count 5 on 10/10, missing <= 1e-4 on 10/10, Helmholtz on 10/10
- MU2: MET -- 30/30 pairs, min share 1.000000, Casimir True
- MU3: MET -- 30/30

## Verdicts with missing in the scaled metric (post hoc)

- CL1: MET -- count 7 on 10/10, missing <= 1e-4 on 10/10, coefficients on 10/10 (max by rank {2: 0.0, 4: 0.0, 6: 8.145297830225077e-09, 8: 9.11820718219695e-09, 10: 2.0452098368607273e-08, 12: 3.0636725074318415e-07, 14: 1.122554123144614e-05})
- CL4: MET -- ranks 2/4/6 <= 1e-4 on [10, 10, 10], rank 8 <= 1e-3 on 10, rank 10 <= 1e-2 on 10 (of 10)
- CL2: MET -- count 4 and missing <= 1e-8 on 10/10
- CL3: MET -- KS 10/10, Burgers 10/10
- CL5: MET -- FD missing >= 0.5 on 10/10; equation's u_t <= 1e-5 on 10/10
- CL6: MET -- sid count != 7 on 10/10, zhan on 10/10, lead 7 and <= 1e-4 on 10/10
- CL7: NOT MET -- plain 1e-3 >= 0.5 on 10/10; --denoise 1e-3 <= 0.05 on 7/10, 1e-2 <= 0.2 on 0/10
- CL8: MET -- fins below dt on 10/10; --denoise 1e-2 <= 0.1 on 10/10
- MU1: MET -- count 5 on 10/10, missing <= 1e-4 on 10/10, Helmholtz on 10/10
- MU2: MET -- 30/30 pairs, min share 1.000000, Casimir True
- MU3: MET -- 30/30
