"""Exact (QQ) symmetry algebras in class C for the identified tracer systems and named-field residuals."""
import json
import pickle
import sys
from fractions import Fraction

from sympy import Matrix
from sympy.polys.domains import QQ
from sympy.polys.matrices import DomainMatrix



QC_DIR = '/home/claude/work/fins_repo/experiments/results/tracer/qc'
SEEDS = [42, 47, 51]

with open(sys.argv[1], 'rb') as fh:
    DAT = pickle.load(fh)
LABELS, EXPRS, PARAMS = DAT['labels'], DAT['exprs'], DAT['params']
NB = len(LABELS)
ROWKEYS = sorted({k for e in EXPRS for k in e})
ROWIDX = {k: i for i, k in enumerate(ROWKEYS)}


def to_q(v):
    return QQ(v.numerator, v.denominator)


def round3(v):
    return Fraction(f'{v:.3g}')


def params_from_qc(qc, conv):
    p = {'aq': 0, 'bq': 0, 'ac': 0, 'bc': 0, 'kx': 0, 'ky': 0, 'be': 0}
    extra = []
    for eq, terms in (('q', qc['q_terms']), ('c', qc['c_terms'])):
        for kind, key, coef in terms:
            if kind == 'adv_x':
                p['a' + eq] += conv(coef)
            elif kind == 'adv_y':
                p['b' + eq] += conv(coef)
            elif kind == 'loc' and eq == 'c' and key == [1, 2, 0]:
                p['kx'] += conv(coef)
            elif kind == 'loc' and eq == 'c' and key == [1, 0, 2]:
                p['ky'] += conv(coef)
            else:
                extra.append((eq, kind, key, coef))
    if extra:
        raise ValueError(f'unsupported terms {extra}')
    return {k: to_q(Fraction(v)) for k, v in p.items()}


def eval_matrix(pv):
    vals = [pv[p] for p in PARAMS]
    rows = [[QQ(0)] * NB for _ in ROWKEYS]
    for j, e in enumerate(EXPRS):
        for key, pdict in e.items():
            s = QQ(0)
            for pk, cf in pdict.items():
                term = cf
                for v, ex in zip(vals, pk):
                    if ex:
                        term *= v ** ex
                s += term
            rows[ROWIDX[key]][j] = s
    rows = [r for r in rows if any(r)]
    return rows


def dedup(rows):
    """Drop rows that are scalar multiples of earlier ones (exact)."""
    seen = set()
    out = []
    for r in rows:
        piv = next(x for x in r if x)
        nr = tuple(x / piv for x in r)
        if nr not in seen:
            seen.add(nr)
            out.append(list(nr))
    return out


def nullspace(rows):
    M = DomainMatrix(rows, (len(rows), NB), QQ)
    return M.nullspace().to_Matrix()  # rows = basis vectors


# component/monomial bookkeeping
COMP = [lab.split(':')[0] for lab in LABELS]
MONO = [lab.split(':')[1] for lab in LABELS]
HAS_P = ['P' in m for m in MONO]
PROJ_COLS = [j for j in range(NB) if COMP[j] in ('xi', 'eta', 'tau', 'chi')]
NONPROJ_COLS = [j for j in range(NB) if COMP[j] in ('xi', 'eta', 'tau', 'chi') and HAS_P[j]]
DECAY_COLS = [j for j in range(NB) if COMP[j] == 'phi' and not HAS_P[j]]


def sub_rank(N, cols):
    if N.rows == 0:
        return 0
    return N[:, cols].rank()


def restrict(N, cols):
    """Basis (rows) of {v in rowspace(N): v[cols] = 0}."""
    if N.rows == 0:
        return N
    A = N[:, cols].T  # combination coefficients w with A w = 0
    ker = A.nullspace()
    if not ker:
        return N[0:0, :]
    W = Matrix.hstack(*ker).T
    return W * N


def analyse(pv):
    rows = dedup(eval_matrix(pv))
    N = nullspace(rows)
    dim = N.rows
    proj_rank = sub_rank(N, PROJ_COLS)
    projectable = restrict(N, NONPROJ_COLS).rows
    Nd = restrict(N, DECAY_COLS)
    return {'dim': dim, 'proj_rank': proj_rank, 'projectable_dim': projectable, 'decay_dim': Nd.rows,
            'proj_decay_rank': sub_rank(Nd, PROJ_COLS), 'N': N}


def field_vec(spec):
    """spec: {comp: {monomial_label: coef}} -> coefficient vector over basis."""
    v = [Fraction(0)] * NB
    for comp, terms in spec.items():
        for mono, cf in terms.items():
            v[LABELS.index(f'{comp}:{mono}')] += Fraction(cf)
    return v


NAMED = {
    'd_x': {'xi': {'1': 1}},
    'd_y': {'eta': {'1': 1}},
    'd_t': {'tau': {'1': 1}},
    'rot = x d_y - y d_x': {'xi': {'y': -1}, 'eta': {'x': 1}},
    'S = x d_x + y d_y + 2t d_t': {'xi': {'x': 1}, 'eta': {'y': 1}, 'tau': {'t': 2}},
    'd_c': {'chi': {'1': 1}},
    'c d_c': {'chi': {'C': 1}},
    't d_x - y d_psi': {'xi': {'t': 1}, 'phi': {'y': -1}},
    't d_y + x d_psi': {'eta': {'t': 1}, 'phi': {'x': 1}},
    't^2 d_x - 2ty d_psi': {'xi': {'t*t': 1}, 'phi': {'y*t': -2}},
    't^2 d_y + 2tx d_psi': {'eta': {'t*t': 1}, 'phi': {'x*t': 2}},
    't rot + (x^2+y^2)/2 d_psi': {'xi': {'y*t': -1}, 'eta': {'x*t': 1}, 'phi': {'x*x': Fraction(1, 2), 'y*y': Fraction(1, 2)}},
    't rot - (x^2+y^2)/2 d_psi': {'xi': {'y*t': -1}, 'eta': {'x*t': 1}, 'phi': {'x*x': Fraction(-1, 2), 'y*y': Fraction(-1, 2)}},
    'd_psi': {'phi': {'1': 1}},
    't d_psi': {'phi': {'t': 1}},
    't^2 d_psi': {'phi': {'t*t': 1}},
}


def named_residuals_split(pv):
    vals = [pv[p] for p in PARAMS]
    res = {}
    for name, spec in NAMED.items():
        v = field_vec(spec)
        acc = {}
        for j, cj in enumerate(v):
            if not cj:
                continue
            cq = to_q(cj)
            for key, pdict in EXPRS[j].items():
                s = QQ(0)
                for pk, cf in pdict.items():
                    term = cf
                    for val, ex in zip(vals, pk):
                        if ex:
                            term *= val ** ex
                    s += term
                acc[key] = acc.get(key, QQ(0)) + cq * s
        m1 = max([abs(x) for k, x in acc.items() if k[0] == 1] + [QQ(0)])
        m2 = max([abs(x) for k, x in acc.items() if k[0] == 2] + [QQ(0)])
        res[name] = (float(m1), float(m2))
    return res


def describe_basis(N):
    """Readable rref basis of the algebra."""
    R = Matrix(N).rref()[0]
    lines = []
    for i in range(R.rows):
        comps = {}
        for j in range(NB):
            if R[i, j] != 0:
                comps.setdefault(COMP[j], []).append(f'{R[i, j]}*{MONO[j]}')
        lines.append('; '.join(f'{c}=' + '+'.join(t) for c, t in comps.items()))
    return lines


if __name__ == '__main__':
    report = {}
    exact = {'aq': QQ(-1), 'bq': QQ(-1), 'ac': QQ(-1), 'bc': QQ(-1), 'kx': QQ(1, 20), 'ky': QQ(1, 20), 'be': QQ(0)}
    beta = dict(exact, be=QQ(1, 2))
    for lab, pv in (('exact kappa=0.05', exact), ('exact kappa=0.05 beta=0.5', beta)):
        a = analyse(pv)
        print(f'[{lab}] dim={a["dim"]} proj_rank={a["proj_rank"]} projectable={a["projectable_dim"]} '
              f'decay_dim={a["decay_dim"]} proj_decay_rank={a["proj_decay_rank"]}')
        for ln in describe_basis(a['N']):
            print('   ', ln)
        report[lab] = {k: v for k, v in a.items() if k != 'N'}
        nr = named_residuals_split(pv)
        print('   named exact:', [n for n, r in nr.items() if r == (0.0, 0.0)])
    for s in SEEDS:
        qc = json.load(open(f'{QC_DIR}/qc_s{s}.json'))['qc']
        for mode, conv in (('rounded3', round3), ('unrounded', Fraction)):
            pv = params_from_qc(qc, conv)
            a = analyse(pv)
            print(f'[seed {s} {mode}] params=' + ', '.join(f'{k}={float(v):.10g}' for k, v in pv.items()))
            print(f'    dim={a["dim"]} proj_rank={a["proj_rank"]} projectable={a["projectable_dim"]} '
                  f'decay_dim={a["decay_dim"]} proj_decay_rank={a["proj_decay_rank"]}')
            if mode == 'unrounded':
                for ln in describe_basis(a['N']):
                    print('     basis:', ln)
            entry = {k: v for k, v in a.items() if k != 'N'}
            if mode == 'unrounded':
                nr = named_residuals_split(pv)
                entry['named'] = nr
                for n, (m1, m2) in nr.items():
                    tag = 'EXACT' if (m1, m2) == (0.0, 0.0) else 'broken'
                    print(f'     {n:28s} {tag:7s} max|coef| q-eq={m1:.3e} c-eq={m2:.3e}')
            report[f'{s}_{mode}'] = entry
    with open('lie_results.json', 'w') as fh:
        json.dump(report, fh, indent=1, default=str)
