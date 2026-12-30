"""Experiment 92 (D92) -- exp91's float64 ladder with the steppers' tangents supervised by perturbed trajectory pairs.

exp91: trained on values only, the float64 steppers' trajectory error kept falling up the ladder but their tangent along
exact high-weight symmetries did not (bo's K and K4, bob's w3 and w4 flat from level 2 to 3), so through them exact and
broken symmetries plateaued alike. The readout's class fields carry 1e-4 of their energy above mode 16 and 1e-22 above
mode 64, where the data carry 3e-8 and 1e-22: the 64-mode architecture is not the limit (an oracle exact below mode 64
reads them at round-off), the value loss simply does not constrain the stepper's Jacobian where the high-weight
directions live. Here every training trajectory comes with a central pair of simulator runs from u0 +- eps v0 (eps =
1e-4; v0 a generic random field of unit rms with the data's wavenumber scale, A81's family, not the readout's class), so
its transported tangent T = (u+ - u-) / (2 eps) is data, and the loss adds, with weight LAMBDA_T, the stepper's own
tangent rollout from T against T over the 4 steps, each step's error over the tangent's increment. The stepper's tangent
is a central difference of step H_FD (rms) on a batch of three, which agrees with torch.func.jvp to 1e-11 in float64 and
keeps the number of GPU kernels of value training. Everything else is exp91's (float64; exp90's ladder, readouts,
verdicts), with the rule's floor-fall condition at 1.5 (exp91's top steps fell 1.8-2.0, under the 2 registered for
exp90). Seeds are new.

  python exp92_tangent.py train --pde bo --seed 1 --level 0 --ckpt d92dev/ckpt
  python exp92_tangent.py read --pde bo --seed 1 --level 0 --ckpt d92dev/ckpt --out d92dev/bo_s1_l0.json
  python exp92_tangent.py summary --runs <runs> --seeds 142,143,144,145,146 --out <stem>
"""

import argparse
import json
import os
import sys
import time

os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import torch
from torch.func import jvp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pde"))
import exp81_nonlocal_jets as e81                          # noqa: E402
import exp82_learned_jets as e82                           # noqa: E402
import exp90_ladder as E                                   # noqa: E402
import exp91_ladder64 as F                                 # noqa: E402

LAMBDA_T = 1.0                      # weight of the tangent loss (both losses are errors over increments)
EPS_T = 1e-4                        # the simulator pairs: u0 +- EPS_T v0, v0 of unit rms
H_FD = 1e-5                         # the stepper's tangent in training: central difference of this rms step
DIR_SEED = 6600                     # directions: seed offset (exp90's readouts use 1000, 4600, 5600, 7700)
VAL_DIR = 16600                     # held-out directions
K0_SET = 256                        # the directions' wavenumber scale from the first trajectories (nested levels)
EVERY_T = 4                         # held-out tangent error: every 4th window
TOP_FALL = 1.5                      # the pooled rule's floor-fall condition and E0's top step
SYM_SLOPE = (0.35, 0.2)             # E8: the pooled slope criterion of E1 without the floor-fall condition
GAP_OK = 1.5                        # reported (exp91's E7): readout one-step error over held-out error at level 3


def ckpt_file(ckpt, pde, seed, level):
    return os.path.join(ckpt, f"stepper92_{pde}_s{seed}_l{level}.pt")


def load_stepper(ckpt, pde, seed, level, dev):
    ck = torch.load(ckpt_file(ckpt, pde, seed, level), map_location="cpu", weights_only=False)
    model = F.new_stepper()
    model.load_state_dict(ck["model"])
    return model.to(dev).eval(), ck


def k0_of(u):
    """The data's wavenumber scale: rms of u_x over rms of u minus its mean, per trajectory and frame."""
    n = u.shape[-1]
    ux = torch.fft.irfft(1j * e81.wavenumbers(n) * torch.fft.rfft(u), n=n)
    return float(((ux ** 2).mean() / ((u - u.mean(-1, keepdim=True)) ** 2).mean()).sqrt())


def tangents(pde, seed, u, k0):
    """Transported tangents of one generic direction per trajectory from central pairs of simulator runs:
    u [count, nt, n] -> [count, nt, n] float64."""
    spec = e81.PDES[pde]
    v0 = e81.generic_fields(spec["n"], u.shape[0], 1.0, k0, seed)
    v0 = v0 / v0.std(dim=1, keepdim=True)
    sol = e81.Solver(pde, spec["n"])
    T = sol.solve(u[:, 0] + EPS_T * v0, spec["nt"], spec["dt"], spec["nsub"])
    T -= sol.solve(u[:, 0] - EPS_T * v0, spec["nt"], spec["dt"], spec["nsub"])
    T /= 2 * EPS_T
    if not torch.isfinite(T).all():
        raise SystemExit("non-finite tangent")
    return T


def fd_step(model, u, d):
    """One step of the stepper and its tangent by a central difference of rms step H_FD (batch of three)."""
    b = u.shape[0]
    s = H_FD / d.pow(2).mean(1, keepdim=True).sqrt().clamp(min=1e-300)
    y = model(torch.cat([u, u + s * d, u - s * d]))
    return y[:b], (y[b:2 * b] - y[2 * b:]) / (2 * s)


def tangent_error(model, U, T, roll):
    """Held-out tangent error of the stepper (exact, torch.func.jvp) over the tangent's increment, per step, on every
    EVERY_T-th window."""
    err, inc = np.zeros(roll), np.zeros(roll)
    with torch.no_grad():
        for j in range(0, U.shape[1] - roll, EVERY_T):
            u, d = U[:, j], T[:, j]
            for k in range(roll):
                u, d = jvp(model, (u,), (d,))
                err[k] += float(((d - T[:, j + k + 1]) ** 2).sum())
                inc[k] += float(((T[:, j + k + 1] - T[:, j]) ** 2).sum())
    return np.sqrt(err / inc).tolist()


def train(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    path = ckpt_file(args.ckpt, args.pde, args.seed, args.level)
    if os.path.exists(path):
        print(f"{path} exists", flush=True)
        return
    os.makedirs(args.ckpt, exist_ok=True)
    n_traj, budget = E.LEVELS[args.level]
    t0 = time.time()
    U = E.background_data(args.pde, 8600 + args.seed, n_traj)
    k0 = k0_of(U[:K0_SET])
    T = tangents(args.pde, DIR_SEED + args.seed, U, k0)
    V = E.background_data(args.pde, 9600 + args.seed, E.N_VAL)
    TV = tangents(args.pde, VAL_DIR + args.seed, V, k0)
    U, T, V, TV = (x.to(dev, torch.float64) for x in (U, T, V, TV))
    torch.manual_seed(args.seed)
    model = F.new_stepper().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=E.LR)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=E.LR, total_steps=budget, pct_start=0.05)
    every = max(budget // E.EVALS, 1)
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
    print(f"[{args.pde} s{args.seed} level {args.level}, float64, tangent weight {LAMBDA_T}] {n_traj} trajectories, "
          f"{budget} steps, on {dev}; data and tangents {tuple(U.shape)}, k0 {k0:.3f} ({time.time() - t0:.0f} s)",
          flush=True)
    nt = U.shape[1]
    for st in range(start, budget):
        idx = torch.randint(0, U.shape[0], (E.BATCH,), device=dev)
        j0 = torch.randint(0, nt - E.ROLL, (E.BATCH,), device=dev)
        u0, d0 = U[idx, j0], T[idx, j0]
        u, d, lv, lt = u0, d0, 0.0, 0.0
        for k in range(1, E.ROLL + 1):
            u, d = fd_step(model, u, d)
            uk, dk = U[idx, j0 + k], T[idx, j0 + k]
            lv = lv + ((u - uk) ** 2).mean() / ((uk - u0) ** 2).mean() / E.ROLL
            lt = lt + ((d - dk) ** 2).mean() / ((dk - d0) ** 2).mean() / E.ROLL
        loss = lv + LAMBDA_T * lt
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if (st + 1) % every == 0 or st + 1 == budget:
            model.eval()
            ev = e82.rollout_error(model, V, E.ROLL)
            et = tangent_error(model, V, TV, E.ROLL)
            model.train()
            score = float(np.mean(ev))
            log.append(dict(step=st + 1, loss=float(lv.detach()), loss_t=float(lt.detach()), val=ev, val_t=et))
            if best is None or score < best["score"]:
                best = dict(score=score, step=st + 1, tangent=float(np.mean(et)),
                            state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            if (st + 1) % (every * 4) == 0 or st + 1 == budget:
                print(f"  step {st + 1}: loss {float(lv.detach()):.3e} + {float(lt.detach()):.3e}; held-out "
                      + " ".join(f"{v:.2e}" for v in ev) + "; tangent " + " ".join(f"{v:.2e}" for v in et)
                      + f"; best {best['score']:.2e} at {best['step']} ({time.time() - t0:.0f} s)", flush=True)
        if (st + 1) % args.ckpt_every == 0 and st + 1 < budget:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                            step=st + 1, log=log, best=best), part + ".tmp")
            os.replace(part + ".tmp", part)
    torch.save(dict(model=best["state"], best_step=best["step"], best_score=best["score"],
                    best_tangent=best["tangent"], log=log, pde=args.pde, seed=args.seed, level=args.level,
                    n_traj=n_traj, budget=budget, dtype="float64", lambda_t=LAMBDA_T, k0=k0), path)
    if os.path.exists(part):
        os.remove(part)
    print(f"saved {path}: best held-out {best['score']:.2e} (tangent {best['tangent']:.2e}) at step {best['step']} "
          f"({time.time() - t0:.0f} s)", flush=True)


def summary(args):
    """exp90's verdicts with the floor-fall condition at TOP_FALL, then E8 (E1's slope criterion without the floor-fall
    condition) and, reported, the held-out tangent error and exp91's E7."""
    E.summary(args)
    out = json.load(open(args.out + ".json"))
    seeds = [int(s) for s in args.seeds.split(",")]
    pool = out["pooled"]
    cls = lambda b: "follows" if b >= SYM_SLOPE[0] else ("plateau" if b <= SYM_SLOPE[1] else "inconclusive")
    d = {p: bool(p in pool and cls(pool[p]["slope_sym"]) == E.SYM_TRUTH[p]) for p in E.PDES}
    out["verdicts"]["E8"] = dict(text=f"pooled over the steppers of levels {E.RULE}, whatever the floor fall: the "
                                      f"symmetry statistic at w* follows the floor for bo and bob (slope >= "
                                      f"{SYM_SLOPE[0]}) and plateaus for fkdv (<= {SYM_SLOPE[1]})",
                                 met=all(d.values()), detail=d)
    gap, tan = {}, {}
    for pde in E.PDES:
        gap[pde], tan[pde] = 0, []
        for s in seeds:
            R = [os.path.join(args.runs, f"{pde}_s{s}_l{l}.json") for l in range(len(E.LEVELS))]
            if not all(os.path.exists(f) for f in R):
                continue
            R = [json.load(open(f)) for f in R]
            gap[pde] += R[-1]["cons"]["err"][0] <= GAP_OK * R[-1]["best_score"]
            kept = [next(e for e in r["train_log"] if e["step"] == r["best_step"]) for r in R]
            tan[pde].append([float(np.mean(e["val_t"])) if "val_t" in e else float("nan") for e in kept])
    out["verdicts"]["gap"] = dict(text=f"reported (exp91's E7): per seed at level 3, the readout's one-step error at "
                                       f"most {GAP_OK}x the held-out error", met=all(v == len(seeds) for v in
                                                                                    gap.values()), detail=gap)
    out["tangent_heldout"] = tan
    for key in ("E8", "gap"):
        v = out["verdicts"][key]
        print(f"{key}: {'MET' if v['met'] else 'NOT MET'} ({v['detail']}) -- {v['text']}", flush=True)
    for pde, rows in tan.items():
        for s, t in zip(seeds, rows):
            print(f"{pde}_s{s}: held-out tangent error over increment at the kept step, levels 0-3: "
                  + " ".join(f"{x:.2e}" for x in t), flush=True)
    with open(args.out + ".json", "w") as fh:
        json.dump(out, fh, indent=1)


def main():
    E.ckpt_file = ckpt_file                    # exp90's readout loads these steppers, its rule uses TOP_FALL
    E.load_stepper = load_stepper
    E.TOP_FALL = TOP_FALL
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train", "read"):
        p = sub.add_parser(name)
        p.add_argument("--pde", required=True, choices=E.PDES)
        p.add_argument("--seed", type=int, required=True)
        p.add_argument("--level", type=int, required=True, choices=range(len(E.LEVELS)))
        p.add_argument("--ckpt", required=True)
        p.add_argument("--threads", type=int, default=0)
        if name == "train":
            p.add_argument("--ckpt-every", type=int, default=2000)
        else:
            p.add_argument("--out", default=None)
    p = sub.add_parser("summary")
    p.add_argument("--runs", required=True)
    p.add_argument("--seeds", required=True)
    p.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd != "summary" and args.threads:
        torch.set_num_threads(args.threads)
    {"train": train, "read": E.read, "summary": summary}[args.cmd](args)


if __name__ == "__main__":
    main()
