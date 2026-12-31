# FINS: Equation-Free Discovery of Symmetries, Conservation Laws, and Projected Invariants
This repository contains the code, experimental protocols, raw JSON summaries, and figure-generation scripts for two companion papers in *Machine Learning and Knowledge Extraction* (MDPI):
1. **Paper 1 (Lie Point Symmetries — Published):**
   I. Markov and A. Hvatov, *Equation-Free Discovery of Lie Point Symmetries from Learned Solution Operators*,
   *Mach. Learn. Knowl. Extr.* **2026**, *8*(11), 392.
   DOI: [https://doi.org/10.3390/make8110392](https://doi.org/10.3390/make8110392)
2. **Paper 2 (Conservation, Adjoint Multipliers & Liftable Symmetries — Submitted):**
   I. Markov and A. Hvatov, *Beyond Tangent Transport: Conservation, Adjoint Multipliers and Liftable Symmetries of Solution Operators*
---
## Overview
A solution operator $S_t$ encodes multiple invariant structures accessible at different regularity levels:
* **Values ($C^0$):** drift-normalised generalised eigenvalue pencils recover conserved densities and closed density–production balance laws from snapshots or learned rollouts without $u_t$ or an identified PDE.
* **Tangents ($C^1$):** forward Jacobian transport $DS_t[u]\,Q[u]$ recovers Lie point and generalised symmetry characteristics (FINS).
* **Adjoints:** adjoint transport $(DS_t[u])^*\Lambda[S_t u]$ recovers variational multipliers and operator-level Noether/Hamiltonian pairings (e.g., Magri's second KdV operator and Benjamin–Ono's nonlocal structure).
* **Projections (Partial Observation):** projectable, admissible lifts separate full-system projected symmetries from spurious invariances of a closed surrogate fitted to an observed passive tracer.
---
## Repository Layout
```text
fins_repo/
├── README.md                              This file
├── requirements.txt                       Core Python dependencies (torch, numpy, scipy, sympy, matplotlib, tqdm)
├── LICENSE                                MIT license
├── scripts/
│   └── make_figures.py                    Reproduces Figures 2–7 (and optional PNG Figure 1) of Paper 2 directly from data/*.json
├── data/                                  14 compact JSON summaries for Paper 2 figures (no checkpoints needed)
├── figures/                               Regenerated Paper 2 figures (fig1_method.png–fig7_balance_learned.png)
├── pde/                                   Exact solvers, neural operators (FNO, CNO), baselines, ground-truth algebras
├── vision/                                Image experiments from the earlier MathAI 2026 conference version
└── experiments/
    ├── PROTOCOL.md                        Evaluation protocol fixed before Paper 1 final runs
    ├── evidence_map.md                    Claim-level provenance map for Paper 2 (registered / reported / post-hoc)
    ├── README_EXPERIMENTS.md              Complete chronological experiment log (Paper 1 and Paper 2)
    ├── colab/                             Colab GPU notebooks (nb3–nb24)
    ├── paper_figures/                     Scripts for Paper 1 Figures 1–7
    └── results/                           Stored JSON/CSV summaries behind all tables and figures
```
### Key Scripts — Paper 1 (Lie Point Symmetries, DOI: 10.3390/make8110392)
* `exp_common.py` — exact solvers, Jacobian-vector products, shared utilities
* `exp39_localised.py`, `exp40_window.py` — FINS pointwise (periodic FNO steppers and four-period CNO windows)
* `exp49_weak.py` — FINS weak form (derivative-free on data)
* `exp41_baselines.py`, `exp54_baselines_new.py` — LieGAN, LaLiGAN, Augerino, LIG, LieNLSD
* `exp50_two_stage.py`, `exp56_wsindy.py` — identify-then-Lie pipeline (weak SINDy + symbolic Lie determining equations)
* `exp71_kreider.py`, `kreider_check.py`, `kreider_reproduce.py` — model-free jet-space baseline of Kreider et al.
* `exp51_noise_weak.py`, `exp52_bo.py`, `exp53_ks.py`, `exp55_extra.py`, `exp57_fburgers.py`, `exp72_utility.py` — noise study, Benjamin–Ono, Kuramoto–Sivashinsky, fractional Burgers, and symmetry data augmentation
* `exp42_tables.py`, `exponent_readout.py`, `exp56_tables.py`, `tables_0710.py`, `exp71_rows.py`, `exp72_table.py` — table generation from stored summaries
### Key Scripts — Paper 2 (Conservation, Balance, Tangent Supervision & Partial Observation)
* **Conservation & Balance Pencils:**
  * `conslaw.py`, `cosym.py`, `jets.py`, `nljets.py` — local/nonlocal density bases modulo total derivatives, padded Hilbert-transform evaluation, and cosymmetry/Helmholtz utilities
  * `exp73_conservation.py`, `exp73_steppers.py`, `exp73_summary.py` — clean exact-flow recovery, weak-form fluxes, and learned-KdV audit
  * `exp74_multipliers.py`, `exp74_pairing_pencil.py`, `exp88_noether.py`, `exp89_deep_bo.py` — adjoint multipliers, Magri's KdV Hamiltonian operators, and Benjamin–Ono's fifth nonlocal law
  * `exp78_noisecount.py` – `exp85_exact.py` — noise-aware counts and exact Imhof weighted-$\chi^2$ nulls
  * `exp86_neural.py`, `neural_cons.py` — neural conservation baselines (ConservNet, ConCerNet, COMET, FINDE, neural deflation)
  * `exp87_integrable.py` — joint conservation–symmetry operational fingerprint across 8 PDEs (80 registered runs)
* **Accuracy Ladders & Tangent Supervision ($C^0$ vs $C^1$):**
  * `exp90_ladder.py`, `exp91_ladder64.py` — float32 and float64 value-only accuracy ladders
  * `exp92_tangent.py` (`colab/FINS_nb22_tangent_colab.ipynb`) — tangent-supervised float64 FNO ladder (60 steppers, seeds 142–146)
  * `exp93_original_cno.py` (`colab/FINS_nb24_original_cno_colab.ipynb`) — original-CNO architecture transfer control (24 paired models, seeds 152–154)
  * Post-hoc adjoint VJP diagnostics on saved FNO/CNO checkpoints (`data/modA_adjoint_learned.json`, `data/modA_adjoint_cno.json`; Figure 6)
* **Partial Observation & Tracer Balance Laws:**
  * `qg2d.py`, `exp69_hidden_tracer.py`, `exp73_projected_algebra.py`, `exp74_two_stage_qc.py`, `exp76_beta_tracer.py` — quasi-geostrophic passive tracer ($f$-plane and $\beta$-plane), exact rational prolongation, simulator and equal-access two-stage controls
  * `exp75_lcurve.py`, `exp77_lift_frontier.py` — certified hidden-lift bounds in $\psi$, energy, and enstrophy norms
  * `exp70_learned_hidden.py`, `exp78_latent_control.py`, `exp79_consequence.py`, `exp80_passive_latent.py` (`colab/FINS_nb15–nb18`) — no-flow controls, augmentation consequence tests, and the passive information-bottleneck latent model
  * `exp101_tracer_balance.py`, `exp102_balance_robust.py` (`colab/FINS_nb23_balance_robust_colab.ipynb`) — closed balance laws on the observed tracer and robustness to Gaussian noise and temporal thinning; 32-step latent-rollout balance audit (`data/modB_balance_learned.json`; Figure 7)
---
## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Python 3.10 or later. All CPU experiments and figure/table scripts run without a GPU; a GPU is only needed to retrain neural operators (see Colab notebooks in `experiments/colab/`). Optional baseline packages (`torchdiffeq`, `pysindy==2.1.0`, `Adan`) are listed as comments in `requirements.txt`.
---
## Reproducing Figures and Tables
### Paper 2 (Beyond Tangent Transport — Release `v2.0`)
Regenerate all seven figures (`fig1_method.png`–`fig7_balance_learned.png`; Figures 2–7 and optional PNG Figure 1) directly from the 14 stored JSON summaries in `data/` (no Colab session or neural checkpoints required):
```bash
python scripts/make_figures.py --data data --out figures
```
See `experiments/evidence_map.md` for the exact mapping from every claim and table in Paper 2 to its summary JSON in `data/` and `experiments/results/`.
### Paper 1 (Published, DOI: 10.3390/make8110392)
Tables from stored summaries:
```bash
cd experiments
python tables_0710.py --out tab_noise.tex
python exp71_rows.py
python exp72_table.py
python exp56_tables.py paired
```
Figures from stored summaries:
```bash
cd experiments/paper_figures
python make_fig_comparison.py
python make_fig_noise.py
python make_fig_fburgers.py
python make_fig_augment.py
```
---
## Citation
If you use this code or data, please cite:
```bibtex
@article{markov2026fins,
  author  = {Markov, Ilya and Hvatov, Alexander},
  title   = {Equation-Free Discovery of Lie Point Symmetries from Learned Solution Operators},
  journal = {Machine Learning and Knowledge Extraction},
  year    = {2026},
  volume  = {8},
  number  = {11},
  pages   = {392},
  doi     = {10.3390/make8110392}
}
@unpublished{markov2026beyond,
  author  = {Markov, Ilya and Hvatov, Alexander},
  title   = {Beyond Tangent Transport: Conservation, Adjoint Multipliers and Liftable Symmetries of Solution Operators},
  note    = {Submitted to Machine Learning and Knowledge Extraction (MDPI), release v2.0},
  year    = {2026}
}
```
## License
MIT, see `LICENSE`.