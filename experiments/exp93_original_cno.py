"""D93-original -- paired value/tangent training of the repository's unmodified CNO1d.

The model is pde/cno1d.py's CNO1d: ordinary Conv1d layers, residual U-Net blocks and bicubic antialiased interpolation.
There is no FFT inside the model. Batch normalisation remains off. Two paired arms use BO/fKdV data, levels 2 and 3,
fresh seeds 152-154, identical initial weights and held-out value-based checkpoint selection.

The original CNO is not exactly shift-equivariant. This is measured as a diagnostic, not hidden. The registered ladder
uses F_C, which in exp90_ladder.cons_readout is directly measured derivative-weighted rollout error against data; it
does not require an exact architectural u_x symmetry. F_S and the translation defect are reported but are not used as
the primary floor. All readouts and C1-C6 thresholds otherwise follow D92.

Commands:
  python exp93_original_cno.py check
  python exp93_original_cno.py train --arm tangent --pde bo --seed 152 --level 3 --ckpt <dir>
  python exp93_original_cno.py read --arm tangent --pde bo --seed 152 --level 3 --ckpt <dir> --out <json>
  python exp93_original_cno.py summary --runs <dir> --seeds 152,153,154 --out <stem>
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
from torch.func import jvp

import exp81_nonlocal_jets as e81
import exp82_learned_jets as e82
import exp90_ladder as E
import exp92_tangent as T
from cno1d import CNO1d
import torch.nn as nn

PDES = ("bo", "fkdv")
ARMS = ("value", "tangent")
LEVELS = (2, 3)
SEEDS = (152, 153, 154)
B_FOLLOW, B_FLAT, TOP_FALL = 0.35, 0.2, 1.5
N_BOOT, BOOT_SEED = 2000, 20261119
ARCH = "original CNO1d U-Net, 3 layers, 2 residual blocks, channel multiplier 16, no batch norm, no model FFT"
_CURRENT_ARM = "tangent"



class OriginalCNOStepper(nn.Module):
    """The repository CNO1d with D92-compatible input/output shape: u [B,n] -> u+CNO(u) [B,n]."""
    def __init__(self, size=256, layers=3, res=2, mult=16):
        super().__init__()
        self.net = CNO1d(1, 1, size, layers, N_res=res, N_res_neck=res,
                         channel_multiplier=mult, use_bn=False)

    def forward(self, u):
        return u + self.net(u[:, None])[:, 0]

def ckpt_file(ckpt, pde, seed, level, arm):
    return os.path.join(ckpt, f"origcno93_{arm}_{pde}_s{seed}_l{level}.pt")


def load_stepper(ckpt, pde, seed, level, dev):
    ck = torch.load(ckpt_file(ckpt, pde, seed, level, _CURRENT_ARM), map_location="cpu", weights_only=False)
    model = OriginalCNOStepper(size=e81.PDES[pde]["n"]).double()
    model.load_state_dict(ck["model"])
    return model.to(dev).eval(), ck


def check(args=None):
    torch.manual_seed(93)
    model = OriginalCNOStepper().double()
    u = torch.randn(2, 256, dtype=torch.float64)
    d = torch.randn_like(u)
    with torch.no_grad():
        y = model(u)
        shifts = {}
        for sh in (1, 4, 5, 16, 32):
            shifts[sh] = float((model(torch.roll(u, sh, -1)) - torch.roll(y, sh, -1)).abs().max())
        _, j = jvp(model, (u,), (d,))
        h = 1e-7
        fd = (model(u + h * d) - model(u - h * d)) / (2 * h)
        htrain = T.H_FD
        fd_train = (model(u + htrain * d) - model(u - htrain * d)) / (2 * htrain)
    rel = float((j - fd).norm() / j.norm())
    rel_train = float((j - fd_train).norm() / j.norm())
    out = dict(architecture=ARCH, parameters=sum(p.numel() for p in model.parameters()),
               translation_defects=shifts, translation_is_diagnostic_not_a_gate=True,
               jvp_fd_relative=rel, check_step=h, training_fd_step=htrain,
               jvp_fd_relative_at_training_step=rel_train)
    print(json.dumps(out, indent=2))
    assert torch.isfinite(y).all() and rel < 1e-7
    return out


def train(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    path = ckpt_file(args.ckpt, args.pde, args.seed, args.level, args.arm)
    if os.path.exists(path):
        print(f"{path} exists", flush=True)
        return
    os.makedirs(args.ckpt, exist_ok=True)
    n_traj, budget = E.LEVELS[args.level]
    n_traj = args.n_traj or n_traj
    budget = args.budget or budget
    n_val = args.n_val or E.N_VAL
    t0 = time.time()
    print(f"[{args.arm} {args.pde} s{args.seed} level {args.level}] generating {n_traj} value trajectories", flush=True)
    U = E.background_data(args.pde, 8600 + args.seed, n_traj)
    k0 = T.k0_of(U[:T.K0_SET])
    print(f"  values ready ({time.time() - t0:.0f} s), k0 {k0:.3f}", flush=True)
    if args.arm == "tangent":
        print("  generating training central pairs", flush=True)
        TT = T.tangents(args.pde, T.DIR_SEED + args.seed, U, k0)
        print(f"  training tangents ready ({time.time() - t0:.0f} s)", flush=True)
    else:
        TT = None
    print("  generating held-out values and central pairs", flush=True)
    V = E.background_data(args.pde, 9600 + args.seed, n_val)
    TV = T.tangents(args.pde, T.VAL_DIR + args.seed, V, k0)
    print(f"  held-out data ready ({time.time() - t0:.0f} s)", flush=True)
    U, V, TV = (x.to(dev, torch.float64) for x in (U, V, TV))
    TT = TT.to(dev, torch.float64) if TT is not None else None

    torch.manual_seed(args.seed)
    model = OriginalCNOStepper(size=U.shape[-1]).double().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=E.LR)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=E.LR, total_steps=budget, pct_start=0.05)
    every = max(budget // E.EVALS, 1)
    part = path + ".partial"
    ck = e82.read_partial(part, dev)
    start, log, best = 0, [], None
    if ck is not None:
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        torch.set_rng_state(ck["rng"].cpu())
        if ck.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
        start, log, best = ck["step"], ck["log"], ck["best"]
        print(f"resumed from {part} at step {start}", flush=True)
    batch_size = args.batch or E.BATCH
    print(f"  {ARCH}; {sum(p.numel() for p in model.parameters())} parameters; {budget} steps, batch {batch_size}; "
          f"data {tuple(U.shape)}", flush=True)
    nt = U.shape[1]
    for st in range(start, budget):
        idx = torch.randint(0, U.shape[0], (batch_size,), device=dev)
        j0 = torch.randint(0, nt - E.ROLL, (batch_size,), device=dev)
        u0, d0 = U[idx, j0], (TT[idx, j0] if TT is not None else None)
        u, d, lv, lt = u0, d0, 0.0, 0.0
        for k in range(1, E.ROLL + 1):
            if args.arm == "tangent":
                u, d = T.fd_step(model, u, d)
                dk = TT[idx, j0 + k]
                lt = lt + ((d - dk) ** 2).mean() / ((dk - d0) ** 2).mean() / E.ROLL
            else:
                u = model(u)
            uk = U[idx, j0 + k]
            lv = lv + ((u - uk) ** 2).mean() / ((uk - u0) ** 2).mean() / E.ROLL
        loss = lv + lt
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if (st + 1) % every == 0 or st + 1 == budget:
            model.eval()
            ev = e82.rollout_error(model, V, E.ROLL)
            et = T.tangent_error(model, V, TV, E.ROLL)
            model.train()
            score = float(np.mean(ev))
            lt_value = float(lt.detach()) if torch.is_tensor(lt) else float(lt)
            log.append(dict(step=st + 1, loss=float(lv.detach()), loss_t=lt_value, val=ev, val_t=et))
            if best is None or score < best["score"]:
                best = dict(score=score, step=st + 1, tangent=float(np.mean(et)),
                            state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            if (st + 1) % (every * 4) == 0 or st + 1 == budget:
                print(f"  step {st + 1}: value {float(lv.detach()):.3e} + tangent {lt_value:.3e}; held-out "
                      + " ".join(f"{v:.2e}" for v in ev) + "; tangent " + " ".join(f"{v:.2e}" for v in et)
                      + f"; best {best['score']:.2e} at {best['step']} ({time.time() - t0:.0f} s)", flush=True)
        if (st + 1) % args.ckpt_every == 0 and st + 1 < budget:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                            step=st + 1, log=log, best=best), part + ".tmp")
            os.replace(part + ".tmp", part)
    torch.save(dict(model=best["state"], best_step=best["step"], best_score=best["score"],
                    best_tangent=best["tangent"], log=log, pde=args.pde, seed=args.seed, level=args.level,
                    arm=args.arm, n_traj=n_traj, budget=budget, dtype="float64", architecture=ARCH, k0=k0), path)
    if os.path.exists(part):
        os.remove(part)
    print(f"saved {path}: best value {best['score']:.2e}, tangent {best['tangent']:.2e} at {best['step']} "
          f"({time.time() - t0:.0f} s)", flush=True)


def read(args):
    global _CURRENT_ARM
    _CURRENT_ARM = args.arm
    E.load_stepper = load_stepper
    if any(v is not None for v in (args.n_train, args.n_eval, args.K_read, args.every_read, args.n_generic)):
        original = E.fins_readout
        E.fins_readout = lambda model, pde, seed, dev: original(
            model, pde, seed, dev, n_train=args.n_train or 12, n_eval=args.n_eval or 6,
            K=args.K_read or 8, every=args.every_read or 4, n_generic=args.n_generic or 96)
    if args.n_cons:
        E.NTRAJ_C = args.n_cons
    E.read(args)
    if args.out:
        out = json.load(open(args.out))
        out.update(arm=args.arm, architecture=ARCH, study="D93")
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)


def ts_slope(points):
    """Theil--Sen log-log slope over cross-level pairs, points=(seed,level,floor,quotient)."""
    vals = []
    for i, a in enumerate(points):
        for b in points[i + 1:]:
            if a[1] != b[1] and a[2] != b[2]:
                vals.append((math.log(max(b[3], 1e-300)) - math.log(max(a[3], 1e-300))) /
                            (math.log(max(b[2], 1e-300)) - math.log(max(a[2], 1e-300))))
    return float(np.median(vals))


def classify(b, fall):
    if fall < TOP_FALL:
        return "inconclusive"
    return "follows" if b >= B_FOLLOW else ("plateau" if b <= B_FLAT else "inconclusive")


def kept_tangent(r):
    e = next(x for x in r["train_log"] if x["step"] == r["best_step"])
    return float(np.mean(e["val_t"]))


def summary(args):
    seeds = [int(x) for x in args.seeds.split(",")]
    rng = np.random.default_rng(BOOT_SEED)
    raw, missing = {}, []
    for arm in ARMS:
        for p in PDES:
            for s in seeds:
                for l in LEVELS:
                    f = os.path.join(args.runs, arm, f"{p}_s{s}_l{l}.json")
                    if os.path.exists(f):
                        raw[arm, p, s, l] = json.load(open(f))
                    else:
                        missing.append(f"{arm}/{p}_s{s}_l{l}")
    arms, pairs, ver = {}, {}, {}
    complete = not missing
    for arm in ARMS:
        for p in PDES:
            if not all((arm, p, s, l) in raw for s in seeds for l in LEVELS):
                continue
            points = []
            per_seed = {}
            for s in seeds:
                r2, r3 = raw[arm, p, s, 2], raw[arm, p, s, 3]
                points += [(s, 2, r2["cons"]["floor"], r2["sym"]["stat"]),
                           (s, 3, r3["cons"]["floor"], r3["sym"]["stat"])]
                per_seed[s] = dict(slope=ts_slope(points[-2:]),
                                   FC=[r2["cons"]["floor"], r3["cons"]["floor"]],
                                   FS=[r2["sym"]["floor"], r3["sym"]["floor"]],
                                   stat=[r2["sym"]["stat"], r3["sym"]["stat"]],
                                   heldout=[r2["best_score"], r3["best_score"]],
                                   tangent=[kept_tangent(r2), kept_tangent(r3)])
            fall = float(np.median([v["FC"][0] / v["FC"][1] for v in per_seed.values()]))
            def fit(idx):
                pts = [x for i in idx for x in points[i * 2:i * 2 + 2]]
                return ts_slope(pts)
            boots = [fit(rng.integers(0, len(seeds), len(seeds))) for _ in range(N_BOOT)]
            slope = fit(list(range(len(seeds))))
            arms[arm, p] = dict(floor_fall=fall, slope=slope, ci=np.percentile(boots, [5, 95]).tolist(),
                                classification=classify(slope, fall), seeds=per_seed)
    # Paired held-out tangent error, with no assumption that the value-only arm must fail the ladder.
    for p in PDES:
        for l in LEVELS:
            vals = []
            for s in seeds:
                if ("value", p, s, l) in raw and ("tangent", p, s, l) in raw:
                    rv, rt = raw["value", p, s, l], raw["tangent", p, s, l]
                    vals.append(dict(seed=s, value=kept_tangent(rv), tangent=kept_tangent(rt),
                                     ratio=kept_tangent(rt) / kept_tangent(rv)))
            if vals:
                pairs[p, l] = dict(rows=vals, median_ratio=float(np.median([v["ratio"] for v in vals])))
    ver["C1"] = dict(text="tangent-CNO: median FC fall from level 2 to 3 >= 1.5 for BO and fKdV",
                     met=complete and all(arms.get(("tangent", p), {}).get("floor_fall", 0) >= TOP_FALL for p in PDES),
                     detail={p: arms.get(("tangent", p), {}).get("floor_fall") for p in PDES})
    c2 = complete and arms.get(("tangent", "bo"), {}).get("classification") == "follows" and \
         arms.get(("tangent", "fkdv"), {}).get("classification") == "plateau"
    ver["C2"] = dict(text="tangent-CNO: BO follows (slope>=0.35), fKdV plateaus (<=0.2), with the floor gate",
                     met=c2, detail={p: arms.get(("tangent", p), {}).get("classification") for p in PDES})
    c3 = []
    c4 = []
    weyl_ok = 0
    weyl_n = 0
    for s in seeds:
        if ("tangent", "bo", s, 3) in raw:
            r = raw["tangent", "bo", s, 3]; w = "w" + format(r["sym"]["wstar"], "g")
            c3.append(r["sym"]["levels"][w]["missing"] < .05)
        if ("tangent", "fkdv", s, 3) in raw:
            r = raw["tangent", "fkdv", s, 3]; w = "w" + format(r["sym"]["wstar"], "g")
            lv = r["sym"]["levels"][w]
            ratio = r["sym"]["stat"] / lv["lam_exact"][0]
            cert = math.sqrt(max(lv["lam_weyl"][0], 0)) - lv["eta"]
            c4.append((.8 <= ratio <= 1.5 and cert > 0, ratio, cert))
    for r in raw.values():
        for lv in r["sym"]["levels"].values():
            weyl_n += 1
            weyl_ok += lv["weyl_gap"] <= lv["eta"] * (1 + 1e-9) + 1e-12
    ver["C3"] = dict(text="tangent-CNO BO at level 3: K4 missing < 0.05 on all seeds",
                     met=complete and len(c3) == len(seeds) and all(c3), detail=sum(c3))
    ver["C4"] = dict(text="tangent-CNO fKdV at level 3: learned/exact in [0.8,1.5] and certified lower bound > 0",
                     met=complete and len(c4) == len(seeds) and all(x[0] for x in c4),
                     detail={"ratios": [x[1] for x in c4], "certificates": [x[2] for x in c4]})
    ver["C5"] = dict(text="Weyl bound at every symmetry level of every CNO run in both arms",
                     met=complete and weyl_ok == weyl_n, detail=f"{weyl_ok}/{weyl_n}")
    c6 = {f"{p}_l{l}": pairs.get((p, l), {}).get("median_ratio") for p in PDES for l in LEVELS}
    ver["C6"] = dict(text="paired arms: median tangent/value held-out tangent error < 1 for both PDEs at both levels",
                     met=complete and all(v is not None and v < 1 for v in c6.values()), detail=c6)
    for k, v in ver.items():
        print(f"{k}: {'MET' if v['met'] else 'NOT MET'} ({v.get('detail', '')}) -- {v['text']}", flush=True)
    if missing:
        print("missing:", ", ".join(missing), flush=True)
    for (arm, p), d in arms.items():
        print(f"{arm} {p}: floor fall {d['floor_fall']:.3f}; slope {d['slope']:+.4f} "
              f"[{d['ci'][0]:+.4f},{d['ci'][1]:+.4f}] -> {d['classification']}", flush=True)
    for (p, l), d in pairs.items():
        print(f"paired {p} l{l}: tangent/value median {d['median_ratio']:.3f}; ratios "
              + ", ".join(f"{v['ratio']:.3f}" for v in d["rows"]), flush=True)
    if args.out:
        out = dict(verdicts=ver, missing=missing,
                   arms={f"{a}_{p}": d for (a, p), d in arms.items()},
                   pairs={f"{p}_l{l}": d for (p, l), d in pairs.items()})
        with open(args.out + ".json", "w") as f:
            json.dump(out, f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train", "read"):
        p = sub.add_parser(name)
        p.add_argument("--arm", required=True, choices=ARMS)
        p.add_argument("--pde", required=True, choices=PDES)
        p.add_argument("--seed", type=int, required=True)
        p.add_argument("--level", type=int, required=True, choices=LEVELS)
        p.add_argument("--ckpt", required=True)
        p.add_argument("--threads", type=int, default=0)
        if name == "train":
            p.add_argument("--ckpt-every", type=int, default=2000)
            p.add_argument("--n-traj", type=int, default=0, help="development override; omit in registered runs")
            p.add_argument("--n-val", type=int, default=0, help="development override; omit in registered runs")
            p.add_argument("--budget", type=int, default=0, help="development override; omit in registered runs")
            p.add_argument("--batch", type=int, default=0, help="development/memory override; registered default is 64")
        else:
            p.add_argument("--out", required=True)
            p.add_argument("--n-train", type=int, default=None, help="development readout override")
            p.add_argument("--n-eval", type=int, default=None, help="development readout override")
            p.add_argument("--K-read", type=int, default=None, help="development readout override")
            p.add_argument("--every-read", type=int, default=None, help="development readout override")
            p.add_argument("--n-generic", type=int, default=None, help="development readout override")
            p.add_argument("--n-cons", type=int, default=None, help="development readout override")
    p = sub.add_parser("summary")
    p.add_argument("--runs", required=True)
    p.add_argument("--seeds", default="152,153,154")
    p.add_argument("--out", required=True)
    sub.add_parser("check")
    args = ap.parse_args()
    if args.cmd in ("train", "read") and args.threads:
        torch.set_num_threads(args.threads)
    {"train": train, "read": read, "summary": summary, "check": check}[args.cmd](args)


if __name__ == "__main__":
    main()
