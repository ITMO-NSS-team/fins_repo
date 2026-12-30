"""Determining expressions of Lie point symmetries in class C for the parametrised vorticity/tracer system.

System (beta optional):
    Lap psi_t = (bq - aq) psi_xy Lap psi - aq psi_y Lap psi_x + bq psi_x Lap psi_y - be psi_x
    c_t       = (bc - ac) psi_xy c - ac psi_y c_x + bc psi_x c_y + kx c_xx + ky c_yy
Principal derivatives: psi_xxt (and its derivatives), c_t (and its derivatives).
Output: for each of the 105 basis fields, the determining expressions of both equations as
{(eq, monomial_without_params): {param_exponents: coefficient}}, pickled.
"""
import pickle
import sys
import time

from sympy.polys.domains import QQ
from sympy.polys.rings import ring

ORD = 5
BASE = ['x', 'y', 't', 'P', 'C']
PARAMS = ['aq', 'bq', 'ac', 'bc', 'kx', 'ky', 'be']
MULTI = [(i, j, n - i - j) for n in range(1, ORD + 1) for i in range(n + 1) for j in range(n + 1 - i)]
NAMES = BASE + [f'P_{i}{j}{k}' for (i, j, k) in MULTI] + [f'C_{i}{j}{k}' for (i, j, k) in MULTI] + PARAMS
R, *G = ring(','.join(NAMES), QQ)
IDX = {n: i for i, n in enumerate(NAMES)}
NG = len(NAMES)
PARAM_POS = [IDX[p] for p in PARAMS]
NONPARAM_POS = [i for i in range(NG) if i not in set(PARAM_POS)]


def g(name):
    return G[IDX[name]]


def jet(var, ijk):
    if sum(ijk) == 0:
        return g(var)
    return g(f'{var}_{ijk[0]}{ijk[1]}{ijk[2]}')


# DGEN[d][i]: total derivative D_d of generator i (None for zero)
DGEN = [[None] * NG for _ in range(3)]
for d in range(3):
    DGEN[d][IDX[BASE[d]]] = R.one
    for var in ('P', 'C'):
        e = [0, 0, 0]
        e[d] = 1
        DGEN[d][IDX[var]] = jet(var, tuple(e))
        for (i, j, k) in MULTI:
            ijk = [i, j, k]
            ijk[d] += 1
            if sum(ijk) <= ORD:
                DGEN[d][IDX[f'{var}_{i}{j}{k}']] = jet(var, tuple(ijk))
            else:
                DGEN[d][IDX[f'{var}_{i}{j}{k}']] = 'overflow'


def present(f):
    s = set()
    for mon in f.itermonoms():
        for i, e in enumerate(mon):
            if e:
                s.add(i)
    return s


def D(f, d):
    out = R.zero
    for i in present(f):
        dg = DGEN[d][i]
        if dg is None:
            continue
        if isinstance(dg, str):
            raise RuntimeError('jet order overflow: ' + NAMES[i])
        out += f.diff(G[i]) * dg
    return out


def DJ(f, ijk):
    for d in range(3):
        for _ in range(ijk[d]):
            f = D(f, d)
    return f


aq, bq, ac, bc, kx, ky, be = [g(p) for p in PARAMS]
Px, Py = jet('P', (1, 0, 0)), jet('P', (0, 1, 0))
Pxx, Pyy, Pxy = jet('P', (2, 0, 0)), jet('P', (0, 2, 0)), jet('P', (1, 1, 0))
Pxxx, Pxyy, Pxxy, Pyyy = jet('P', (3, 0, 0)), jet('P', (1, 2, 0)), jet('P', (2, 1, 0)), jet('P', (0, 3, 0))
Pxxt, Pyyt = jet('P', (2, 0, 1)), jet('P', (0, 2, 1))
C0, Cx, Cy, Cxx, Cyy, Ct = g('C'), jet('C', (1, 0, 0)), jet('C', (0, 1, 0)), jet('C', (2, 0, 0)), jet('C', (0, 2, 0)), jet('C', (0, 0, 1))

FQ = (bq - aq) * Pxy * (Pxx + Pyy) - aq * Py * (Pxxx + Pxyy) + bq * Px * (Pxxy + Pyyy) - be * Px
GC = (bc - ac) * Pxy * C0 - ac * Py * Cx + bc * Px * Cy + kx * Cxx + ky * Cyy
DELTA1 = Pxxt + Pyyt - FQ
DELTA2 = Ct - GC
PXXT_RHS = FQ - Pyyt

_sub_cache = {}


def principal_rhs(i):
    """Replacement for a principal jet generator, or None if parametric."""
    if i in _sub_cache:
        return _sub_cache[i]
    name = NAMES[i]
    rhs = None
    if name.startswith('C_'):
        a, b, k = int(name[2]), int(name[3]), int(name[4])
        if k >= 1:
            rhs = reduce_sol(DJ(GC, (a, b, k - 1)))
    elif name.startswith('P_'):
        a, b, k = int(name[2]), int(name[3]), int(name[4])
        if a >= 2 and k >= 1:
            rhs = reduce_sol(DJ(PXXT_RHS, (a - 2, b, k - 1)))
    _sub_cache[i] = rhs
    return rhs


def reduce_sol(f):
    while True:
        subs = [(G[i], principal_rhs(i)) for i in present(f) if principal_rhs(i) is not None]
        if not subs:
            return f
        f = f.compose(subs)


def prolong_apply(comps, delta):
    """pr V (delta); comps = (xi, eta, tau, phi, chi) as ring elements in base variables."""
    xi, eta, tau, phi, chi = comps
    Q = {'P': phi - xi * Px - eta * Py - tau * jet('P', (0, 0, 1)),
         'C': chi - xi * Cx - eta * Cy - tau * Ct}
    base_comp = {'x': xi, 'y': eta, 't': tau, 'P': phi, 'C': chi}
    out = R.zero
    for i in present(delta):
        name = NAMES[i]
        if name in PARAMS:
            continue
        ddel = delta.diff(G[i])
        if name in base_comp:
            out += ddel * base_comp[name]
            continue
        var = name[0]
        ijk = (int(name[2]), int(name[3]), int(name[4]))
        coef = DJ(Q[var], ijk) + xi * jet(var, (ijk[0] + 1, ijk[1], ijk[2])) \
            + eta * jet(var, (ijk[0], ijk[1] + 1, ijk[2])) + tau * jet(var, (ijk[0], ijk[1], ijk[2] + 1))
        out += ddel * coef
    return out


def split_params(f, eq):
    out = {}
    for mon, cf in f.terms():
        key = (eq, tuple(mon[i] for i in NONPARAM_POS))
        pk = tuple(mon[i] for i in PARAM_POS)
        dct = out.setdefault(key, {})
        dct[pk] = dct.get(pk, QQ(0)) + cf
    return out


BASE_GENS = [g(n) for n in BASE]
MONOS = [R.one] + BASE_GENS + [BASE_GENS[a] * BASE_GENS[b] for a in range(5) for b in range(a, 5)]
MONO_NAMES = ['1'] + BASE + [f'{BASE[a]}*{BASE[b]}' for a in range(5) for b in range(a, 5)]
COMP_NAMES = ['xi', 'eta', 'tau', 'phi', 'chi']


def det_expr(comps):
    e1 = reduce_sol(prolong_apply(comps, DELTA1))
    e2 = reduce_sol(prolong_apply(comps, DELTA2))
    d = split_params(e1, 1)
    d.update(split_params(e2, 2))
    return d


def basis_field(k, m):
    comps = [R.zero] * 5
    comps[k] = MONOS[m]
    return comps


if __name__ == '__main__':
    out_path = sys.argv[1]
    t0 = time.time()
    exprs = []
    labels = []
    for k in range(5):
        for m in range(len(MONOS)):
            exprs.append(det_expr(basis_field(k, m)))
            labels.append(f'{COMP_NAMES[k]}:{MONO_NAMES[m]}')
            print(f'{labels[-1]:16s} terms={len(exprs[-1]):6d}  t={time.time() - t0:7.1f}s', flush=True)
    with open(out_path, 'wb') as fh:
        pickle.dump({'labels': labels, 'exprs': exprs, 'nonparam_names': [NAMES[i] for i in NONPARAM_POS],
                     'params': PARAMS}, fh)
    print('done', time.time() - t0)
