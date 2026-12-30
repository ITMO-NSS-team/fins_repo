"""Experiment 73, learned operators: KdV torus steppers for the conservation-law experiments.

exp39's recipe ('mixed': half one or two periodised solitons on a zero or constant background, half broadband sech^2
humps; 1024 trajectories over T = 0.05, Nt = 128; FNO stepper, 64 modes, no positional embedding, 400 epochs, unroll 4,
loss on u), with the trajectories integrated by kdv.py (full-circle ETDRK4) instead of the benchmark solver, whose
integrals drift (kdv.py). A partial state is written every 10 epochs next to the checkpoint and resumed from.

Run:  python exp73_steppers.py --seed 7
"""

import argparse
import os
import sys

os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pde"))
import exp39_localised as e39                              # noqa: E402
import kdv                                                 # noqa: E402
from stepper_surrogate import Stepper, train_stepper       # noqa: E402
from window_stepper import to_float64                      # noqa: E402

T_STEP = 0.05
NT_STEP = 128
PER_SAVE_STEP = 20          # h = 0.05 / (127 * 20) = 2.0e-5
MODES = 64


def path(seed, tag=""):
    return os.path.join(os.environ.get("FINS_RESULTS_DIR", "."), f"S_theta_kdv_s{seed}_mixedkdv73_stepper{tag}.pt")


def training_data(n, seed):
    x = kdv.grid()
    u0 = e39.training_initial("kdv", n, x, np.random.default_rng(seed), "mixed")
    return kdv.solve(u0, T_STEP, NT_STEP, PER_SAVE_STEP)


def load(seed, tag=""):
    """The float64 stepper of a seed, frozen."""
    stp = Stepper(modes=MODES, positional_embedding=None)
    sd = torch.load(path(seed, tag), map_location="cpu", weights_only=False)
    stp.load_state_dict({k: v for k, v in sd.items() if torch.is_tensor(v)})
    stp = to_float64(stp).eval()
    for p in stp.parameters():
        p.requires_grad_(False)
    return stp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n-train", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    out = path(args.seed, args.tag)
    if os.path.exists(out):
        print(f"exists: {out}")
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr = torch.tensor(training_data(args.n_train, args.seed), dtype=torch.float32)[:, None]
    print(f"training KdV stepper (kdv.py data, mixed) seed {args.seed}: {args.n_train} trajectories, {args.epochs} "
          f"epochs, {MODES} modes, {dev}", flush=True)
    trained = train_stepper(tr, dev, epochs=args.epochs, seed=args.seed, loss="abs", modes=MODES,
                            positional_embedding=None, ckpt=out + ".partial")
    sd = {k: v.detach().cpu() for k, v in trained.state_dict().items() if torch.is_tensor(v)}
    sd["recipe"] = "kdv73-mixed"
    torch.save(sd, out)
    if os.path.exists(out + ".partial"):
        os.remove(out + ".partial")
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
