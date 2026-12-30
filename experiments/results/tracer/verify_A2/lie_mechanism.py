"""Symbolic (in the fitted coefficients) determining expressions of the named fields: which coefficient combinations break them."""
import pickle
import sys

from sympy import symbols, factor, Integer, Rational

from lie_algebra import NAMED, field_vec, LABELS, EXPRS, PARAMS
from lie_detexpr import NAMES, NONPARAM_POS

PSYM = symbols(' '.join(PARAMS))
NP_NAMES = [NAMES[i] for i in NONPARAM_POS]


def mono_str(m):
    return '*'.join(f'{n}^{e}' if e > 1 else n for n, e in zip(NP_NAMES, m) if e) or '1'


if __name__ == '__main__':
    for name, spec in NAMED.items():
        v = field_vec(spec)
        acc = {}
        for j, cj in enumerate(v):
            if not cj:
                continue
            for key, pdict in EXPRS[j].items():
                s = Integer(0)
                for pk, cf in pdict.items():
                    term = Rational(cf.numerator, cf.denominator)
                    for p, ex in zip(PSYM, pk):
                        term *= p ** ex
                    s += term
                acc[key] = acc.get(key, Integer(0)) + Rational(cj.numerator, cj.denominator) * s
        acc = {k: factor(x) for k, x in acc.items() if x != 0}
        print(f'== {name}: {len(acc)} nonzero coefficients')
        groups = {}
        for (eq, m), x in acc.items():
            groups.setdefault((eq, x), []).append(mono_str(m))
        for (eq, x), ms in sorted(groups.items(), key=lambda z: (z[0][0], str(z[0][1]))):
            print(f'   eq{eq}: [{x}] * ({" | ".join(ms[:6])}{" ..." if len(ms) > 6 else ""})')
