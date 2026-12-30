"""Experiment 90 (D90) -- the joint fingerprint through learned emulators along an accuracy ladder (GPU or CPU).

D87 placed A81's equations in their integrability type from the exact solver: conservation laws counted and A81's
symmetries classified by refining the solver. Here the solver is replaced by A82's learned stepper (u + F(u), F a
float64-clean 1-D FNO without a coordinate channel, exactly translation-equivariant) and the refinement knob by the
emulator's accuracy: a ladder of four levels with data and budget scaled together (a fixed 8.6 epochs),
  level 0..3: (trajectories, training steps) = (256, 1000), (1024, 4000), (4096, 16000), (16384, 64000),
A82's recipe otherwise (batch 64, 4-step rollouts, Adam with a one-cycle schedule to 1e-3, float32), keeping the
checkpoint with the lowest held-out error (A82's 32000-step runs overfit 1024 trajectories). Training data: A81's solver
and initial data (data seed 8600 + s, held-out 9600 + s), half of the trajectories on a uniform background in
[-0.5, 0.5] as in D87 (int u needs a spread), drawn per trajectory so that level l's data are the first trajectories of
level l + 1's.
Witnesses per stepper:
  symmetries     A82's readout (exp82_learned_jets.fins): FINS through the rollout's tangent in A81's class on A81's
                 zero-mean data (4600 + s; held-out 5600 + s), per weight level; floor F_S = the lowest learned quotient
                 at u_x's weight; statistic = the lowest at w* (bo, bob w4; fkdv w5.5)
  conservation   D87's class (exp87_integrable.NonlocalDensities); the pencil of the stepper's own rollouts (D73's
                 learned mode, conslaw.pencil_rollouts): K = 8 steps from the snapshots 0, 4, .., 24 of 64 trajectories
                 (data seed 1000 + s, the data above, 33 snapshots); per rank level; floor F_C = u_x's squared error
                 over its squared increment on the same rollouts
u_x is a symmetry of the stepper by construction, so both floors are its trajectory error read from data alone; the
rule uses F_C, the emulator's floor on the larger readout, for both witnesses (F_S, A82's, is reported). The exact
transport and the data's own snapshots give the exact pencils on the same windows (audit, not used by a count).
Ladder rule (equation-free; the refinement analogue): over the steppers of the top two levels of all seeds, a level's
lowest learned quotient follows the floor (Theil-Sen slope of log quotient on log F_C over the pairs of steppers from
different levels >= B_FOLLOW, or a conservation quotient at most FLOOR_P at the top) or plateaus (<= B_FLAT); in
between inconclusive. Levels 0 and 1 serve E0 and the reported curve. Joint rule as D87's with "follows" for exact and
"plateau" for approximate; the count is the number of rank levels that follow. Per seed the same rule on its own two
steppers is reported.

  python exp90_ladder.py train --pde bo --seed 1 --level 0 --ckpt d90dev/ckpt
  python exp90_ladder.py read --pde bo --seed 1 --level 0 --ckpt d90dev/ckpt --out d90dev/bo_s1_l0.json
  python exp90_ladder.py summary --runs <runs> --seeds 132,133,134,135,136 --out <stem>
"""

import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import torch
from torch.func import jvp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pde"))
import conslaw as C                                        # noqa: E402
import exp46_jet_symmetries as e46                         # noqa: E402
import exp81_nonlocal_jets as e81                          # noqa: E402
import exp82_learned_jets as e82                           # noqa: E402
import exp87_integrable as e87                             # noqa: E402
from window_stepper import to_float64                      # noqa: E402

PDES = ("bo", "fkdv", "bob")
LEVELS = ((256, 1000), (1024, 4000), (4096, 16000), (16384, 64000))
BATCH, ROLL, LR, MODES, WIDTH, LAYERS = 64, 4, 1e-3, 64, 64, 4
N_VAL, EVALS = 64, 40               # held-out trajectories; held-out evaluations per run (the best one is kept)
NTRAJ_C, K_C, EVERY_C = 64, 8, 4    # conservation readout: trajectories, rollout steps, start spacing
BG_STREAM = 100000                  # the background's random stream: data seed + this
LAWS = dict(bo=(1.0, 2.0, 3.0, 4.0), fkdv=(1.5, 3.0, 4.5), bob=(1.0,))
SYM_TRUTH = dict(bo="follows", fkdv="plateau", bob="follows")       # bob: its breaking (2.5e-9) is below every floor
JOINT_PRED = dict(bo="hierarchy", fkdv="Hamiltonian", bob="linearisable")
RULE = (2, 3)                       # the ladder levels the rule reads (levels 0, 1: E0 and the reported curve)
B_FOLLOW, B_FLAT = 0.35, 0.2        # the ladder rule on log-log slopes over RULE (set in development, see the log)
SLOPE = "ts"                        # Theil-Sen (the median of the pairwise slopes)
FLOOR_P = 1e-10                     # a conservation quotient at most this at the top level follows (exp87's floor)
TOP_FALL, FLOOR_FALL = 2.0, 10.0    # the floor at the top at most 1/2 of level 2's (E0, and the pooled rule's
                                    # condition on the median over seeds) and at most 1/10 of level 0's (E0)
KEPT = 3.0                          # reported curve: rank levels whose learned quotient is at most 3x the floor
N_BOOT, BOOT_SEED = 2000, 20261112  # bootstrap over seeds for the pooled slopes (reported intervals)
MISS_OK = 0.05
RATIO = (0.8, 1.5)                  # fkdv, top level: w5.5's learned over exact quotient (A82's L3)


def background_data(pde, seed, count, nt=None):
    """A81's solver and initial data (data seed `seed`); half of the trajectories on a uniform background in
    [-0.5, 0.5], drawn per trajectory from a second stream: [count, nt, n] float64."""
    spec = e81.PDES[pde]
    u0 = e81.initial(pde, spec["n"], count, np.random.default_rng(seed)).numpy()
    rng = np.random.default_rng(seed + BG_STREAM)
    for r in range(count):
        on, c = rng.random() < 0.5, rng.uniform(-0.5, 0.5)
        u0[r] += c if on else 0.0
    u = e81.Solver(pde, spec["n"]).solve(torch.tensor(u0), nt or spec["nt"], spec["dt"], spec["nsub"])
    if not torch.isfinite(u).all():
        raise SystemExit("non-finite solution")
    return u


def zero_mean_data(pde, seed, count):
    """A81's zero-mean data as A82's readout uses them: (solver, [count, nt, n] float64)."""
    spec = e81.PDES[pde]
    sol = e81.Solver(pde, spec["n"], e81.NU)
    u = sol.solve(e81.initial(pde, spec["n"], count, np.random.default_rng(seed)), spec["nt"], spec["dt"],
                  spec["nsub"])
    return sol, u


def ckpt_file(ckpt, pde, seed, level):
    return os.path.join(ckpt, f"stepper_{pde}_s{seed}_l{level}.pt")


def train(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    path = ckpt_file(args.ckpt, args.pde, args.seed, args.level)
    if os.path.exists(path):
        print(f"{path} exists", flush=True)
        return
    os.makedirs(args.ckpt, exist_ok=True)
    n_traj, budget = LEVELS[args.level]
    t0 = time.time()
    U = background_data(args.pde, 8600 + args.seed, n_traj).to(dev, torch.float32)
    V = background_data(args.pde, 9600 + args.seed, N_VAL).to(dev, torch.float32)
    torch.manual_seed(args.seed)
    model = e82.Stepper(MODES, WIDTH, LAYERS).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=budget, pct_start=0.05)
    every = max(budget // EVALS, 1)
    part = path + ".partial"
    ck = e82.read_partial(part, dev)
    start, log, best = 0, [], None
    if ck is not None:
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        torch.set_rng_state(ck["rng"].cpu())
        if ck.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
        start, log, best = ck["step"], ck["log"], ck["best"]
        print(f"resumed from {part} at step {start}", flush=True)
    print(f"[{args.pde} s{args.seed} level {args.level}] {n_traj} trajectories, {budget} steps, batch {BATCH}, roll "
          f"{ROLL}, on {dev}; data {tuple(U.shape)} ({time.time() - t0:.0f} s)", flush=True)
    nt = U.shape[1]
    for st in range(start, budget):
        idx = torch.randint(0, U.shape[0], (BATCH,), device=dev)
        j0 = torch.randint(0, nt - ROLL, (BATCH,), device=dev)
        u0 = U[idx, j0]
        u, loss = u0, 0.0
        for k in range(1, ROLL + 1):
            u = model(u)
            tk = U[idx, j0 + k]
            loss = loss + ((u - tk) ** 2).mean() / ((tk - u0) ** 2).mean() / ROLL
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if (st + 1) % every == 0 or st + 1 == budget:
            model.eval()
            ev = e82.rollout_error(model, V, ROLL)
            model.train()
            score = float(np.mean(ev))
            log.append(dict(step=st + 1, loss=float(loss.detach()), val=ev))
            if best is None or score < best["score"]:
                best = dict(score=score, step=st + 1,
                            state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            if (st + 1) % (every * 4) == 0 or st + 1 == budget:
                print(f"  step {st + 1}: loss {float(loss.detach()):.3e}; held-out error over increment, steps "
                      f"1..{ROLL}: " + " ".join(f"{v:.2e}" for v in ev) + f"; best {best['score']:.2e} at "
                      f"{best['step']} ({time.time() - t0:.0f} s)", flush=True)
        if (st + 1) % args.ckpt_every == 0 and st + 1 < budget:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                            step=st + 1, log=log, best=best), part + ".tmp")
            os.replace(part + ".tmp", part)
    torch.save(dict(model=best["state"], best_step=best["step"], best_score=best["score"], log=log, pde=args.pde,
                    seed=args.seed, level=args.level, n_traj=n_traj, budget=budget), path)
    if os.path.exists(part):
        os.remove(part)
    print(f"saved {path}: best held-out {best['score']:.2e} at step {best['step']} ({time.time() - t0:.0f} s)",
          flush=True)


def load_stepper(ckpt, pde, seed, level, dev):
    ck = torch.load(ckpt_file(ckpt, pde, seed, level), map_location="cpu", weights_only=False)
    model = e82.Stepper(MODES, WIDTH, LAYERS)
    model.load_state_dict(ck["model"])
    return to_float64(model).to(dev).eval(), ck


def fins_readout(model, pde, seed, dev, n_train=12, n_eval=6, K=8, every=4, mu=1.0, n_generic=96, tol_exact=1e-11):
    """A82's readout (exp82_learned_jets.fins) for a given stepper: learned and exact transport pencils in A81's class,
    per weight level, with eta and Weyl's bound."""
    spec = dict(e81.PDES[pde])
    spec["nu"] = e81.NU
    sol, ut = zero_mean_data(pde, 4600 + seed, n_train)
    _, ue = zero_mean_data(pde, 5600 + seed, n_eval)
    err_eval = e82.rollout_error(lambda v: model(v.to(dev)).cpu(), ue, K)
    klass = e81.Klass(pde)
    J1 = torch.fft.irfft(1j * sol.k * torch.fft.rfft(ut), n=spec["n"])
    sigma = float(ut.std())
    k0 = float(((J1 ** 2).mean() / ((ut - ut.mean()) ** 2).mean()).sqrt())
    scale = (sigma, k0)
    nb = len(klass.mons)
    Mt = klass.values(ut, scale).reshape(nb, -1).numpy()
    Me = klass.values(ue, scale).reshape(nb, -1).numpy()

    def learned_transport(u0, Q0):
        u, d = u0[None].expand(nb, -1).clone().to(dev), Q0.clone().to(dev)
        out = []
        for _ in range(K):
            u, d = jvp(model, (u,), (d,))
            out.append(d.cpu())
        return torch.stack(out, 0)

    Z = lambda: np.zeros((nb, nb))
    N, DA, Nl, DAl, NE, G0, trBB = Z(), Z(), Z(), Z(), Z(), Z(), 0.0
    with torch.no_grad():
        for r in range(n_train):
            Qall = klass.values(ut[r], scale)
            for j in range(0, spec["nt"] - K, every):
                ex = sol.transport(ut[r, j][None], Qall[:, j][None], K, spec["dt"], spec["nsub"])[0]
                le = learned_transport(ut[r, j], Qall[:, j])
                A = (ex - Qall[:, j][None]).permute(1, 0, 2).reshape(nb, -1).numpy()
                Al = (le - Qall[:, j][None]).permute(1, 0, 2).reshape(nb, -1).numpy()
                B = (Qall[:, j + 1:j + 1 + K] - Qall[:, j][:, None]).reshape(nb, -1).numpy()
                Q0 = Qall[:, j].numpy()
                R, Rl, E = A - B, Al - B, Al - A
                N += R @ R.T; DA += A @ A.T + B @ B.T
                Nl += Rl @ Rl.T; DAl += Al @ Al.T + B @ B.T
                NE += E @ E.T
                G0 += K * Q0 @ Q0.T
                trBB += float((B ** 2).sum())
    cmu = trBB / np.trace(G0)
    D, Dl = DA + mu * cmu * G0, DAl + mu * cmu * G0
    ug = e81.generic_fields(spec["n"], n_generic, sigma, k0, 7700 + seed)
    Nc, Dc = e81.commutator_pencil(lambda v: e81.rhs_exact(pde, v, spec["nu"]), klass, scale, ug)
    w = np.array(klass.weights)
    levels = {"all": np.arange(nb)}
    for wv in sorted(set(np.round(w, 6))):
        levels[f"w{wv:g}"] = np.where(np.abs(w - wv) < 1e-6)[0]
    res = {}
    for name, idx in levels.items():
        rank = spec["rank"] if name == "all" else None
        a = e81.analyse(Nl, Dl, Mt, Me, idx, Nc, Dc, tol_exact, rank=rank)
        if a is None:
            continue
        ex = e81.analyse(N, D, Mt, Me, idx, Nc, Dc, tol_exact, rank=rank)
        T, _ = e81.reduce_basis(Mt[idx])
        red = lambda X: T.T @ X[np.ix_(idx, idx)] @ T
        lam_w, _ = e46.gsolve(red(Nl), red(D))
        eta2 = float(e46.gsolve(red(NE), red(D))[0][-1])
        m = min(8, len(lam_w))
        weyl = float(np.max(np.abs(np.sqrt(np.clip(lam_w[:m], 0, None))
                                   - np.sqrt(np.clip(np.array(ex["lam"][:m]), 0, None)))))
        a.update(lam_exact=ex["lam"], missing_exact=ex.get("missing"), lam_weyl=lam_w[:8].tolist(),
                 eta=math.sqrt(max(eta2, 0.0)), weyl_gap=weyl)
        res[name] = a
    spec81 = e81.PDES[pde]
    floor_name = f"w{(spec81['wu'] if spec81['local'] else spec81['alpha']) + 1:g}"
    return dict(eval_error=err_eval, wstar=e81.wstar_of(pde), floor_level=floor_name,
                floor=res[floor_name]["lam"][0], stat=res[f"w{e81.wstar_of(pde):g}"]["lam"][0], levels=res,
                rel_change=float(np.sqrt(cmu)))


class ConsClass:
    """D87's class (exp87_integrable.NonlocalDensities) with the conserved densities of each rank level (truth from the
    equation's exact rates on D87's random states, for scoring only)."""

    def __init__(self, pde):
        n = e81.PDES[pde]["n"]
        self.d = e87.NonlocalDensities(pde, n)
        self.names = self.d.names
        self.ranks = np.array(self.d.ranks, dtype=float)
        fresh = e87.random_states(256, n, np.random.default_rng(e87.ENSEMBLE_SEED + 1))
        Rr = self.d.ev.rates(fresh, e81.rhs_exact(pde, torch.tensor(fresh)).numpy())
        c0 = self.d.ev.numpy_functionals(fresh)
        c0 = c0 - c0.mean(1, keepdims=True)
        self.levels = sorted(set(self.ranks.tolist()))
        self.truth = {}
        for r in self.levels:
            idx = np.where(self.ranks == r)[0]
            lam, V = C.solve(Rr[idx] @ Rr[idx].T, c0[idx] @ c0[idx].T)
            self.truth[r] = V[:, :int(np.sum(lam < e87.ORACLE_FLOOR))]

    def functionals(self, u):
        return self.d.functionals(u)


def cons_readout(model, pde, seed, dev, cc):
    """The conservation pencil of the stepper's rollouts (and of the data's own snapshots on the same windows), per
    rank level; the floor F_C and the rollout errors over the increment."""
    spec = e81.PDES[pde]
    n = spec["n"]
    u = background_data(pde, 1000 + seed, NTRAJ_C)
    starts = list(range(0, spec["nt"] - K_C, EVERY_C))
    tgt = torch.cat([u[:, j:j + K_C + 1] for j in starts])                       # [S, K + 1, n]
    v, roll = tgt[:, 0].to(dev), [tgt[:, 0]]
    with torch.no_grad():
        for _ in range(K_C):
            v = model(v)
            roll.append(v.cpu())
    roll = torch.stack(roll, 1)
    err, inc = (roll - tgt)[:, 1:], (tgt - tgt[:, :1])[:, 1:]
    ik = 1j * e81.wavenumbers(n)
    dx = lambda f: torch.fft.irfft(ik * torch.fft.rfft(f), n=n)
    floor = float((dx(err) ** 2).sum() / (dx(inc) ** 2).sum())
    errk = [float(((err[:, k] ** 2).sum() / (inc[:, k] ** 2).sum()).sqrt()) for k in range(K_C)]
    I0 = cc.functionals(tgt[:, :1].numpy())[:, :, 0]
    Il, Ie = cc.functionals(roll[:, 1:].numpy()), cc.functionals(tgt[:, 1:].numpy())
    Nl, D, _, _ = C.pencil_rollouts(I0, Il)
    Ne, _, _, _ = C.pencil_rollouts(I0, Ie)
    lam_l, Vl = C.solve(Nl, D)
    lam_e, _ = C.solve(Ne, D)
    kt = int(cc.d.Vt.shape[1])
    levels = {}
    for r in cc.levels:
        idx = np.where(cc.ranks == r)[0]
        sub = np.ix_(idx, idx)
        ll, VV = C.solve(Nl[sub], D[sub])
        le, _ = C.solve(Ne[sub], D[sub])
        k = int(cc.truth[r].shape[1])
        rec = dict(n=len(idx), k_true=k, lam=ll[:3].tolist(), lam_exact=le[:3].tolist())
        if k:
            rec["missing"] = C.missing(VV[:, :k], cc.truth[r], D[sub])[0]
        levels[f"r{r:g}"] = rec
    return dict(floor=floor, err=errk, n_windows=len(tgt), p=len(cc.ranks), k_true=kt, lam=lam_l[:16].tolist(),
                lam_exact=lam_e[:16].tolist(), missing=C.missing(Vl[:, :kt], cc.d.Vt, D)[0] if kt else None,
                levels=levels, names=cc.names, ranks=cc.ranks.tolist())


def read(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    model, ck = load_stepper(args.ckpt, args.pde, args.seed, args.level, dev)
    sym = fins_readout(model, args.pde, args.seed, dev)
    t1 = time.time()
    cons = cons_readout(model, args.pde, args.seed, dev, ConsClass(args.pde))
    out = dict(pde=args.pde, seed=args.seed, level=args.level, n_traj=ck["n_traj"], budget=ck["budget"],
               best_step=ck["best_step"], best_score=ck["best_score"], train_log=ck["log"], sym=sym, cons=cons,
               seconds=dict(sym=t1 - t0, cons=time.time() - t1))
    print(f"[{args.pde} s{args.seed} level {args.level}] held-out {ck['best_score']:.2e} (step {ck['best_step']} of "
          f"{ck['budget']}); one-step error {cons['err'][0]:.2e}, after {K_C}: {cons['err'][-1]:.2e}", flush=True)
    ws = f"w{sym['wstar']:g}"
    print(f"  symmetries: floor F_S {sym['floor']:.2e} ({sym['floor_level']}); {ws} learned {sym['stat']:.2e}, exact "
          f"{sym['levels'][ws]['lam_exact'][0]:.2e}", flush=True)
    print(f"  conservation: floor F_C {cons['floor']:.2e}; lowest learned "
          + " ".join(f"{x:.1e}" for x in cons["lam"][:6]) + " | exact "
          + " ".join(f"{x:.1e}" for x in cons["lam_exact"][:6]), flush=True)
    for name, rec in cons["levels"].items():
        print(f"    {name:>5} ({rec['n']}, {rec['k_true']} law): learned {rec['lam'][0]:.2e}, exact "
              f"{rec['lam_exact'][0]:.2e}" + (f", missing {rec['missing']:.4f}" if "missing" in rec else ""),
              flush=True)
    print(f"  ({out['seconds']['sym']:.0f} s + {out['seconds']['cons']:.0f} s)", flush=True)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)


def slope(y, x, kind=None, groups=None):
    """Slope of log y on log x (values clipped at 1e-300): least squares ('ols') or Theil-Sen ('ts', the median of the
    pairwise slopes); with groups (the ladder level of each point) only pairs from different levels count."""
    ly, lx = np.log(np.clip(y, 1e-300, None)), np.log(np.clip(x, 1e-300, None))
    if (kind or SLOPE) == "ols":
        return float(np.polyfit(lx, ly, 1)[0])
    g = list(range(len(lx))) if groups is None else groups
    pairs = [(ly[j] - ly[i]) / (lx[j] - lx[i]) for i in range(len(lx)) for j in range(i + 1, len(lx))
             if g[i] != g[j] and lx[j] != lx[i]]
    return float(np.median(pairs))


def ladder_class(b, qtop=None):
    """The ladder rule on a slope: follows (>= B_FOLLOW), plateau (<= B_FLAT), else inconclusive; a quotient at most
    FLOOR_P at the top level follows."""
    if qtop is not None and qtop <= FLOOR_P:
        return "follows"
    return "follows" if b >= B_FOLLOW else ("plateau" if b <= B_FLAT else "inconclusive")


def pooled(points, rng):
    """points: per seed (floors, quotients) at the levels RULE. The Theil-Sen slope over the pairs of these emulators
    from different levels, and a 90 % bootstrap interval over seeds."""
    def fit(idx):
        F = [f for i in idx for f in points[i][0]]
        q = [x for i in idx for x in points[i][1]]
        return slope(q, F, "ts", [lv for _ in idx for lv in range(len(RULE))])
    boots = [fit(rng.integers(0, len(points), len(points))) for _ in range(N_BOOT)]
    return fit(range(len(points))), [float(v) for v in np.percentile(boots, [5, 95])]


def summary(args):
    seeds = [int(s) for s in args.seeds.split(",")]
    rng = np.random.default_rng(BOOT_SEED)
    runs, rows, missing_runs = {}, {}, []
    for pde in PDES:
        for s in seeds:
            files = [os.path.join(args.runs, f"{pde}_s{s}_l{l}.json") for l in range(len(LEVELS))]
            if all(os.path.exists(f) for f in files):
                runs[(pde, s)] = [json.load(open(f)) for f in files]
            else:
                missing_runs.append(f"{pde}_s{s}")
    at = lambda xs: [xs[i] for i in RULE]
    for (pde, s), R in runs.items():
        ws = f"w{R[-1]['sym']['wstar']:g}"
        top = R[-1]["sym"]["levels"]
        FS, FC = [r["sym"]["floor"] for r in R], [r["cons"]["floor"] for r in R]
        stat = [r["sym"]["stat"] for r in R]
        lev = {}
        for name in R[0]["cons"]["levels"]:
            q = [r["cons"]["levels"][name]["lam"][0] for r in R]
            b = slope(at(q), at(FC))
            lev[name] = dict(q=q, q_exact=[r["cons"]["levels"][name]["lam_exact"][0] for r in R], slope=b,
                             slope_all=slope(q, FC), rho=[x / f for x, f in zip(q, FC)], cls=ladder_class(b, q[-1]),
                             law=float(name[1:]) in LAWS[pde],
                             missing_top=R[-1]["cons"]["levels"][name].get("missing"))
        b_sym = slope(at(stat), at(FC))
        sym = ladder_class(b_sym)
        count = sum(v["cls"] == "follows" for v in lev.values())
        rows[f"{pde}_s{s}"] = dict(
            pde=pde, seed=s, FS=FS, FC=FC, err1=[r["cons"]["err"][0] for r in R],
            held_out=[r["best_score"] for r in R], best_step=[r["best_step"] for r in R], stat=stat,
            stat_exact=[r["sym"]["levels"][ws]["lam_exact"][0] for r in R], slope_sym=b_sym,
            slope_sym_all=slope(stat, FC), slope_sym_fs=slope(at(stat), at(FS)), sym=sym, levels=lev, count=count,
            joint=e87.joint_class({"follows": "exact", "plateau": "approximate"}.get(sym, "inconclusive"), count),
            kept=[sum(v["rho"][i] <= KEPT for v in lev.values()) for i in range(len(LEVELS))],
            k4_missing_top=top[ws].get("missing"),
            ratio_top=stat[-1] / top[ws]["lam_exact"][0] if top[ws]["lam_exact"][0] > 0 else None,
            cert_top=math.sqrt(max(top[ws]["lam_weyl"][0], 0.0)) - top[ws]["eta"],
            weyl=all(lv["weyl_gap"] <= lv["eta"] * (1 + 1e-9) + 1e-12
                     for r in R for lv in r["sym"]["levels"].values()))
    pool = {}
    for pde in PDES:
        rs = [r for r in rows.values() if r["pde"] == pde]
        if len(rs) != len(seeds):
            continue
        fall = float(np.median([r["FC"][RULE[0]] / r["FC"][RULE[-1]] for r in rs]))
        b, ci = pooled([(at(r["FC"]), at(r["stat"])) for r in rs], rng)
        b_fs, _ = pooled([(at(r["FS"]), at(r["stat"])) for r in rs], rng)
        lev = {}
        for name, v0 in rs[0]["levels"].items():
            bl, cil = pooled([(at(r["FC"]), at(r["levels"][name]["q"])) for r in rs], rng)
            qtop = max(r["levels"][name]["q"][-1] for r in rs)
            cls = ladder_class(bl, qtop) if fall >= TOP_FALL or qtop <= FLOOR_P else "inconclusive"
            lev[name] = dict(slope=bl, ci=cil, cls=cls, law=v0["law"])
        sym = ladder_class(b) if fall >= TOP_FALL else "inconclusive"
        count = sum(v["cls"] == "follows" for v in lev.values())
        pool[pde] = dict(floor_fall=fall, slope_sym=b, ci_sym=ci, slope_sym_fs=b_fs, sym=sym, levels=lev, count=count,
                         joint=e87.joint_class({"follows": "exact", "plateau": "approximate"}.get(sym, "inconclusive"),
                                               count))
    per = lambda test, pdes=PDES: {p: sum(bool(test(r)) for r in rows.values() if r["pde"] == p) for p in pdes}
    full = lambda d: all(v == len(seeds) for v in d.values())
    pooled_ok = lambda test: {p: bool(p in pool and test(pool[p], p)) for p in PDES}
    lo, hi = RULE[0], RULE[-1]
    V = {}
    d = per(lambda r: all(F[hi] <= F[lo] / TOP_FALL and F[hi] <= F[0] / FLOOR_FALL for F in (r["FS"], r["FC"])))
    V["E0"] = dict(text=f"per seed: both floors at level {hi} at most 1/{TOP_FALL:g} of level {lo}'s and "
                        f"1/{FLOOR_FALL:g} of level 0's", met=full(d), detail=d)
    d = pooled_ok(lambda q, p: q["sym"] == SYM_TRUTH[p])
    V["E1"] = dict(text=f"pooled over the steppers of levels {RULE}: the symmetry statistic at w* follows the floor "
                        f"for bo and bob (slope >= {B_FOLLOW}) and plateaus for fkdv (<= {B_FLAT})",
                   met=all(d.values()), detail=d)
    d = pooled_ok(lambda q, p: all(v["cls"] == "follows" for v in q["levels"].values() if v["law"]))
    V["E2"] = dict(text="pooled: every rank level holding a law follows the floor", met=all(d.values()), detail=d)
    d = pooled_ok(lambda q, p: all(v["cls"] == "plateau" for v in q["levels"].values() if not v["law"]))
    V["E3"] = dict(text="pooled: every rank level without a law plateaus", met=all(d.values()), detail=d)
    d = pooled_ok(lambda q, p: q["joint"] == JOINT_PRED[p])
    V["E4"] = dict(text="pooled joint class: bo hierarchy, fkdv Hamiltonian, bob linearisable (bob's symmetry breaking "
                        "is below every floor: a registered misreading)", met=all(d.values()), detail=d)
    d = per(lambda r: all(v["missing_top"] < MISS_OK for v in r["levels"].values()
                          if v["law"] and v["missing_top"] is not None)
            and (r["pde"] != "bo" or (r["k4_missing_top"] is not None and r["k4_missing_top"] < MISS_OK)))
    V["E5"] = dict(text=f"per seed, top level: each law level's lowest learned direction is the law, and bo's lowest "
                        f"at w4 is K4 (missing < {MISS_OK})", met=full(d), detail=d)
    d = per(lambda r: r["ratio_top"] is not None and RATIO[0] <= r["ratio_top"] <= RATIO[1] and r["cert_top"] > 0,
            ("fkdv",))
    V["E6"] = dict(text=f"per seed, fkdv at the top level, w5.5: learned / exact in {RATIO} and sqrt(lam) - eta > 0 "
                        f"(audit)", met=full(d), detail=d)
    d = per(lambda r: r["sym"] == SYM_TRUTH[r["pde"]] and r["joint"] == JOINT_PRED[r["pde"]])
    V["seeds"] = dict(text="reported: per seed (its own steppers at the levels RULE), symmetry and joint classes as "
                           "predicted", met=full(d), detail=d)
    d = per(lambda r: r["weyl"])
    V["weyl"] = dict(text="reported: Weyl's bound at every symmetry level of every stepper", met=full(d), detail=d)
    for key, v in V.items():
        print(f"{key}: {'MET' if v['met'] else 'NOT MET'} ({v['detail']}) -- {v['text']}", flush=True)
    if missing_runs:
        print("missing runs:", ", ".join(missing_runs), flush=True)
    for pde, q in pool.items():
        print(f"{pde} pooled (median floor fall {q['floor_fall']:.1f}): w* slope {q['slope_sym']:+.2f} "
              f"[{q['ci_sym'][0]:+.2f}, {q['ci_sym'][1]:+.2f}] (on F_S {q['slope_sym_fs']:+.2f}) -> {q['sym']}; count "
              f"{q['count']}; joint {q['joint']}", flush=True)
        for name, v in q["levels"].items():
            print(f"     {name:>5}{'*' if v['law'] else ' '}: slope {v['slope']:+.2f} [{v['ci'][0]:+.2f}, "
                  f"{v['ci'][1]:+.2f}] -> {v['cls']}", flush=True)
    for key, r in rows.items():
        print(f"{key:>9}: err1 " + " ".join(f"{x:.1e}" for x in r["err1"]) + "; F_S "
              + " ".join(f"{x:.1e}" for x in r["FS"]) + "; F_C " + " ".join(f"{x:.1e}" for x in r["FC"]), flush=True)
        print(f"           w*: " + " ".join(f"{x:.1e}" for x in r["stat"]) + f" (exact {r['stat_exact'][-1]:.1e}); "
              f"slope {r['slope_sym']:+.2f} (all {r['slope_sym_all']:+.2f}) -> {r['sym']}; count {r['count']}; joint "
              f"{r['joint']}; kept within {KEPT:g}x the floor {r['kept']}", flush=True)
        for name, v in r["levels"].items():
            print(f"     {name:>5}{'*' if v['law'] else ' '}: " + " ".join(f"{x:.1e}" for x in v["q"])
                  + f" (exact {v['q_exact'][-1]:.1e}); slope {v['slope']:+.2f} (all {v['slope_all']:+.2f}) -> "
                  f"{v['cls']}", flush=True)
    if args.out:
        with open(args.out + ".json", "w") as fh:
            json.dump(dict(rows=rows, pooled=pool, verdicts=V, missing_runs=missing_runs), fh, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train", "read"):
        p = sub.add_parser(name)
        p.add_argument("--pde", required=True, choices=PDES)
        p.add_argument("--seed", type=int, required=True)
        p.add_argument("--level", type=int, required=True, choices=range(len(LEVELS)))
        p.add_argument("--ckpt", required=True, help="directory of the steppers")
        p.add_argument("--threads", type=int, default=0)
        if name == "train":
            p.add_argument("--ckpt-every", type=int, default=2000)
        else:
            p.add_argument("--out", default=None)
    p = sub.add_parser("summary")
    p.add_argument("--runs", required=True)
    p.add_argument("--seeds", required=True)
    p.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.cmd != "summary" and args.threads:
        torch.set_num_threads(args.threads)
    {"train": train, "read": read, "summary": summary}[args.cmd](args)


if __name__ == "__main__":
    main()
