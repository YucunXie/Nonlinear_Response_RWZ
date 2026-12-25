import numpy as np
from flint import acb, arb, ctx

from numeric._evaluator import Evaluator
from numeric.bank import image_name


def int64_flat(values):
    return np.ascontiguousarray(np.asarray(values, dtype=np.int64).reshape(-1))


class Kernel:
    def __init__(self, program, family, depth, sigma=None):
        cache = family.__dict__.setdefault("_kernel_bindings", {})
        if program not in cache:
            roots = {v for v in program.variables if v.startswith("lam_")}
            roots.difference_update(family.base)
            names = sorted({image_name(name, s) for name in roots for s in family.group})
            free = [(name, list(family.domain(name))) for name in names]
            ordinal = {name: {ell: j for j, ell in enumerate(domain)} for name, domain in free}
            cache[program] = (free, ordinal)
        self.free, self.ordinal = cache[program]
        permutation = _inverse(sigma) if sigma is not None else None
        inverse = (lambda name: name) if permutation is None else (lambda name: image_name(name, permutation))
        exact = {"nu_" + str(i + 1): nu for i, nu in enumerate(family.parent_nu)}
        nus = {inverse(name): (str(v.real.p), str(v.real.q), str(v.imag.p), str(v.imag.q)) for name, v in exact.items()}
        fixed = {inverse(name): value for name, value in family.base.items()}
        self.depth = depth
        self.evaluator = Evaluator(*program.columns(), list(program.constants), list(program.variables),
                                   [(inverse(name), domain) for name, domain in self.free], fixed, nus, depth, ctx.prec,
                                   prefetch=not program.prefetched)
        program.prefetched = True


def _inverse(sigma):
    result = [0] * len(sigma)
    for i, j in enumerate(sigma):
        result[j] = i
    return tuple(result)


def _encode(x):
    if not x.is_finite():
        raise ArithmeticError("nonfinite arithmetic in a coefficient")
    man, exp = x.mid().man_exp()
    rman, rexp = x.rad().mid().man_exp()
    return int(man), int(exp), int(rman), int(rexp)


def encode_acb(value):
    value = acb(value)
    return _encode(value.real), _encode(value.imag)


def decode_arb(part):
    man, exp, rman, rexp = part
    midpoint = arb((man, exp))
    if not rman:
        return midpoint
    shift = 30 - rman.bit_length()
    mantissa, exponent = rman << shift, rexp - shift
    predecessor = (mantissa - 1, exponent) if mantissa > 1 << 29 else ((1 << 30) - 1, exponent - 1)
    return arb(midpoint, arb(predecessor))


def decode_acb(pair):
    real, imag = pair
    return acb(decode_arb(real), decode_arb(imag))
