"""Experiment 91 (D91) -- exp90's accuracy ladder with the steppers trained in float64.

exp90's steppers were trained in float32 on the GPU; evaluated in float64 (as the readouts must be: FINS needs exact
tangents) they were 1.4-4.4 times worse at level 3 than their held-out error, and their float64 accuracy stalled near
1e-3 of the increment (exp90's addendum): the ladder rose for the float32 function only. Here the same ladder, recipe,
readouts, rule and verdicts (exp90_ladder) with training, held-out selection and checkpoints in float64 (complex128
spectral weights), so the function trained is the function read. Only the steppers' precision changes; seeds are new.

  python exp91_ladder64.py train --pde bo --seed 1 --level 0 --ckpt d91dev/ckpt
  python exp91_ladder64.py read --pde bo --seed 1 --level 0 --ckpt d91dev/ckpt --out d91dev/bo_s1_l0.json
  python exp91_ladder64.py summary --runs <runs> --seeds 137,138,139,140,141 --out <stem>
"""

import argparse
import os
import sys
import time

os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pde"))
import exp82_learned_jets as e82                           # noqa: E402
import exp90_ladder as E                                   # noqa: E402
from window_stepper import to_float64                      # noqa: E402

GAP_OK = 1.5        # E7: at level 3 the readout's one-step error at most 1.5x the held-out error (no precision gap)


def ckpt_file(ckpt, pde, seed, level):
    return os.path.join(ckpt, f"stepper64_{pde}_s{seed}_l{level}.pt")


def new_stepper():
    return to_float64(e82.Stepper(E.MODES, E.WIDTH, E.LAYERS))


def load_stepper(ckpt, pde, seed, level, dev):
    """Converted to float64 before loading, so complex128 weights are not rounded through complex64."""
    ck = torch.load(ckpt_file(ckpt, pde, seed, level), map_location="cpu", weights_only=False)
    model = new_stepper()
    model.load_state_dict(ck["model"])
    return model.to(dev).eval(), ck


def train(args):
    """exp90_ladder.train in float64."""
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
    U = E.background_data(args.pde, 8600 + args.seed, n_traj).to(dev, torch.float64)
    V = E.background_data(args.pde, 9600 + args.seed, E.N_VAL).to(dev, torch.float64)
    torch.manual_seed(args.seed)
    model = new_stepper().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=E.LR)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=E.LR, total_steps=budget, pct_start=0.05)
    every = max(budget // E.EVALS, 1)
    part = path + ".partial"
    ck = e82.read_partial(part, dev)
    start, log, best = 0, [], None
    if ck is not None:
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        torch.set_rng_state(ck["rng"])
        if ck.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(ck["cuda_rng"])
        start, log, best = ck["step"], ck["log"], ck["best"]
        print(f"resumed from {part} at step {start}", flush=True)
    print(f"[{args.pde} s{args.seed} level {args.level}, float64] {n_traj} trajectories, {budget} steps, on {dev}; "
          f"data {tuple(U.shape)} ({time.time() - t0:.0f} s)", flush=True)
    nt = U.shape[1]
    for st in range(start, budget):
        idx = torch.randint(0, U.shape[0], (E.BATCH,), device=dev)
        j0 = torch.randint(0, nt - E.ROLL, (E.BATCH,), device=dev)
        u0 = U[idx, j0]
        u, loss = u0, 0.0
        for k in range(1, E.ROLL + 1):
            u = model(u)
            tk = U[idx, j0 + k]
            loss = loss + ((u - tk) ** 2).mean() / ((tk - u0) ** 2).mean() / E.ROLL
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if (st + 1) % every == 0 or st + 1 == budget:
            model.eval()
            ev = e82.rollout_error(model, V, E.ROLL)
            model.train()
            score = float(np.mean(ev))
            log.append(dict(step=st + 1, loss=float(loss.detach()), val=ev))
            if best is None or score < best["score"]:
                best = dict(score=score, step=st + 1,
                            state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            if (st + 1) % (every * 4) == 0 or st + 1 == budget:
                print(f"  step {st + 1}: loss {float(loss.detach()):.3e}; held-out " + " ".join(f"{v:.2e}" for v in ev)
                      + f"; best {best['score']:.2e} at {best['step']} ({time.time() - t0:.0f} s)", flush=True)
        if (st + 1) % args.ckpt_every == 0 and st + 1 < budget:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                            step=st + 1, log=log, best=best), part + ".tmp")
            os.replace(part + ".tmp", part)
    torch.save(dict(model=best["state"], best_step=best["step"], best_score=best["score"], log=log, pde=args.pde,
                    seed=args.seed, level=args.level, n_traj=n_traj, budget=budget, dtype="float64"), path)
    if os.path.exists(part):
        os.remove(part)
    print(f"saved {path}: best held-out {best['score']:.2e} at step {best['step']} ({time.time() - t0:.0f} s)",
          flush=True)


def summary(args):
    """exp90's verdicts, then E7 (no precision gap at the top)."""
    E.summary(args)
    seeds = [int(s) for s in args.seeds.split(",")]
    res = {}
    for pde in E.PDES:
        ok = 0
        for s in seeds:
            f = os.path.join(args.runs, f"{pde}_s{s}_l3.json")
            if os.path.exists(f):
                d = E.json.load(open(f))
                ok += d["cons"]["err"][0] <= GAP_OK * d["best_score"]
        res[pde] = ok
    met = all(v == len(seeds) for v in res.values())
    print(f"E7: {'MET' if met else 'NOT MET'} ({res}) -- per seed at level 3: the readout's one-step error at most "
          f"{GAP_OK}x the held-out error", flush=True)


def main():
    E.ckpt_file = ckpt_file                    # exp90's readout loads the float64 steppers
    E.load_stepper = load_stepper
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
    p.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.cmd != "summary" and args.threads:
        torch.set_num_threads(args.threads)
    {"train": train, "read": E.read, "summary": summary}[args.cmd](args)


if __name__ == "__main__":
    main()
