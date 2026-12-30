# Evidence Map for the FINS Continuation Manuscript

This map is the claim-level provenance record. “Registered” means settings and scored outcomes were fixed before the registered seeds were run. “Reported” is a secondary analysis, not a preregistered verdict. “Post hoc” is never presented as registered evidence.

| Protocol (repository ID) | Scientific role | Seeds | Status | Stored summary | Main metric and interpretation boundary |
|---|---|---|---|---|---|
| D73 | Clean densities, fluxes and multipliers | 42–51 | Registered; corrected missing metric | `results/conservation/summary.json` | Count, corrected missing, graded coefficients, weak-flux error; complete only within the declared class |
| D73 learned | KdV learned-stepper conservation audit | 42–44 | Registered | `results/conservation/learned_summary.json` | Value-level densities vs tangent-level multipliers; no claim that high-rank laws survive |
| D77–D84 | Noise-form, filtering and count development | 42–101 | Registered ablations; protocol development | `results/conservation/{weak,noisecount,twocut,twopencil,weakcheck,raised,owncut}_summary.*` | Diagnostic development; not a single uniformly robust filtering recipe |
| D79 | BBM outside the reference library | 42–51 | Registered | `results/conservation/bbm_summary.json` | Library independence, not universal accuracy superiority; Zhan et al. remain competitive here |
| D85 | Exact nulls in the noise count | 102–111 (fresh); 42–101 reanalysis | Registered Part B; Part A post hoc | `results/conservation/exact_summary.json` | Imhof vs Monte Carlo decisions; KdV remains unreliable at 1% noise |
| D86 | Neural conservation baselines | 102–104 | Registered; long-budget check | `results/conservation/exp86_summary.json` | Values, gradients, off-family response and count-rule censoring; some COMET results are budget-limited |
| D87 | Joint integrability fingerprint | 112–121 | Registered | `results/conservation/d87_summary.json` | Operational taxonomy on eight equations, not a universal integrability theorem |
| D88 | Nonlocal Noether pairing | 112–121 | Registered | `results/conservation/d88_summary.json` | BO multipliers, \(D_x\), KdV’s two Hamiltonian operators; no non-variational Noether theorem claimed |
| D89 | Fifth BO multiplier, \(K_5\) and density | 122–131 | Registered identification; count repairs post hoc | `results/conservation/d89_summary.json` | Fifth objects recovered; no universally validated count in the enlarged class |
| D90 | First accuracy ladder | 132–136 | Registered | `results/conservation/d90_summary.json` | Float32/float64 precision mismatch limits the ladder |
| D91 | Float64 ladder | 137–141 | Registered | `results/conservation/d91_summary.json` | Conservation improves while high-weight exact tangents plateau |
| D92 | Tangent-supervised ladder | 142–146 | Registered; independently recomputed | `results/conservation/d92_summary.json` | E0–E6/E8 met; per-seed 12/15 and gap 13/15 remain secondary qualifications |
| D93-original | Original-CNO architecture control | 152–154 | Registered; resume implementation fixed | `results/conservation/d93_original_summary.json` | C5/C6 met, C1–C4 not met; better tangents do not rescue a stalled value floor |
| A69 | Tracer oracle and first learned arm | 42–51; learned 42–44 | Registered | `results/tracer/summary.json` | Seven-dimensional observed algebra; window emulators do not establish it reliably |
| A70 | Early latent hidden-field model | 42–44 | Registered but superseded by A78 | `results/tracer/exp70_summary.json` | Unqualified latent separation is withdrawn |
| A73 | Exact projected algebra | Symbolic | Exact rational calculation, independently rerun | `results/tracer/exp73/` | f-plane 15/12/7 and beta-plane 10/7/5; polynomial point class and admissibility conditions |
| A74 | Equal-access two-stage control | 42–51 | Registered | `results/tracer/qc/summary.json` | Full-state two-stage works; no FINS advantage claimed there |
| A75 | CGLS hidden-lift path | 42–44 | Registered | `results/tracer/lcurve/summary.json` | Upper bound on the best residual, not a minimum over adjustments |
| A76 | Beta-plane observed algebra | 42–51 | Registered | `results/tracer/beta/summary.json` | Five exact fields survive; eigenvalue-gap count alone is unreliable |
| A77 | Certified hidden-lift frontier | 42–44 | Registered; k=300 check post hoc | `results/tracer/frontier/summary.json` | Certified lower/upper bounds in three norms; registered \(\psi\)-norm FR2 fails on one seed |
| A78 | No-flow latent control | 42–44; amplitude ablation on 42 | Registered | `results/tracer/latent_control/summary78.json` | A70 plane separation is partly a lift artefact |
| A79 | Consequence via augmentation | 42–44 | Registered | `results/tracer/consequence/summary79.json` | Correct algebra helps; CT2 not met and training variance is not isolated |
| A80 | Passive bottleneck latent model | 42–44 | Registered | `results/tracer/passive_reg/summary80.json` | Existence result: boosts 0.82–1.23 of oracle; no proof that each prior is separately necessary |
| A101 | Tracer conservation and balance | 42–46 | Registered; independently checked | `results/balance101/summary101.json` | Strict conservation 1, balances 13 without flow and 3 with flow; degree-three class |
| A102 | Balance robustness to noise/thinning | 47–51 | Registered; summary recomputed after notebook path fix | `results/balance102/summary102.json` | All R0/T2/T4/N1–N3 met; span and dose are more robust than count; i.i.d. noise only |

## Core Numerical Claims Used in the Main Text

- Clean KdV: 7 laws on 10/10, corrected median missing \(9.9\times10^{-14}\).
- Clean BO: 4 laws on 10/10, corrected median missing \(3.0\times10^{-14}\).
- Clean BBM: 3 laws on 10/10, median missing \(6.7\times10^{-16}\).
- D87: joint class agrees with the benchmark theory on 80/80 runs.
- D92: E0–E6/E8 all met; Weyl on 460/460 levels; fKdV learned/exact 0.9948–0.9993.
- D93-original: C5/C6 met; Weyl on 204/204 levels; C1–C4 not met.
- A80: boost/oracle 0.82–1.23 and boost/floor 1.70–2.16 with flow; 0.01–0.04 without flow.
- A102: all verdicts met; dose ratios 48.6–73.9 at 0.1% noise and 4.65–16.0 at 1% noise.

## Information Boundaries

Class construction is separated from scoring. Structural priors determine the candidate bases; no target null space, known invariant or determining equation is used to choose coefficients, eigenvectors or counts. Ground truth is used only after candidates are computed for scoring and certification. Nonlocal operator families and fractional orders are declared model parameters, not quantities fitted to the target conservation laws or symmetries.

Neural-baseline comparisons are not treated as a single leaderboard. Budgets, convergence, censoring and off-family checks are reported. COMET is marked budget-limited where the long-budget result changes the identified laws; FINDE is unchanged at the longer budget.
