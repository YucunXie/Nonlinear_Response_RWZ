from math import factorial

from flint import acb, acb_series, fmpq

from numeric.angular import coupling_space, least_total, parity_of, reduced_vertex
from numeric.evaluate import decode_acb

PARITY_SIGN = {"E": 1, "O": -1}
STRESS = ((0, 0), (0, 1), (1, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 2), (3, 3))
ALL_SYM = STRESS + ((2, 3),)


def gamma_factor(ell, parity, nu):
    if parity == "O":
        return acb(1)
    lam = (ell - 1) * (ell + 2) // 2
    nu_acb = nu.to_acb() if hasattr(nu, "to_acb") else acb(nu)
    return acb(1) - 3 * nu_acb / (2 * lam * (lam + 1))




class Laurent:
    __slots__ = ("coeffs", "floor")

    def __init__(self, coeffs=None, floor=None):
        if coeffs:
            self.coeffs = {p: c for p, c in coeffs.items() if (floor is None or p >= floor) and not c.is_zero()}
        else:
            self.coeffs = {}
        self.floor = floor

    @classmethod
    def zero(cls, floor=None):
        return cls({}, floor)

    @classmethod
    def const(cls, value, floor=None):
        v = acb(value)
        return cls({0: v} if not v.is_zero() else {}, floor)

    @classmethod
    def mono(cls, power, value=1, floor=None):
        v = acb(value)
        return cls({power: v} if not v.is_zero() else {}, floor)

    def is_zero(self):
        return not self.coeffs

    def is_exact_zero(self):
        return not self.coeffs and self.floor is None

    def top(self):
        if self.coeffs:
            return max(self.coeffs)
        return None if self.floor is None else self.floor - 1

    def coeff(self, p):
        if self.floor is not None and p < self.floor:
            raise RuntimeError(f"Laurent series truncated at r^{self.floor}, requested r^{p}")
        return self.coeffs.get(p, acb(0))

    def _join_floor(self, other_floor):
        if self.floor is None:
            return other_floor
        if other_floor is None:
            return self.floor
        return max(self.floor, other_floor)

    def __add__(self, other):
        floor = self._join_floor(other.floor)
        out = {}
        for p, c in self.coeffs.items():
            if floor is None or p >= floor:
                out[p] = c
        for p, c in other.coeffs.items():
            if floor is None or p >= floor:
                out[p] = out[p] + c if p in out else c
        return Laurent(out, floor)

    def __neg__(self):
        return Laurent({p: -c for p, c in self.coeffs.items()}, self.floor)

    def __sub__(self, other):
        return self + (-other)

    def scale(self, factor):
        v = acb(factor)
        if v.is_zero():
            return Laurent({}, None)
        return Laurent({p: c * v for p, c in self.coeffs.items()}, self.floor)

    def __mul__(self, other):
        if not isinstance(other, Laurent):
            return self.scale(other)
        if self.is_exact_zero() or other.is_exact_zero():
            return Laurent({}, None)
        t_a, t_b = self.top(), other.top()
        f1 = None if self.floor is None else self.floor + t_b
        f2 = None if other.floor is None else other.floor + t_a
        floor = f1 if f2 is None else (f2 if f1 is None else max(f1, f2))
        if not self.coeffs or not other.coeffs:
            return Laurent({}, floor)
        t_out = t_a + t_b
        if floor is not None and t_out < floor:
            return Laurent({}, floor)
        if len(self.coeffs) >= 4 and len(other.coeffs) >= 4:
            lo_a, lo_b = min(self.coeffs), min(other.coeffs)
            cap = (t_out - floor + 1) if floor is not None else (t_a - lo_a) + (t_b - lo_b) + 1
            na, nb = min(t_a - lo_a + 1, cap), min(t_b - lo_b + 1, cap)
            z0 = acb(0)
            pa = acb_series([self.coeffs.get(t_a - k, z0) for k in range(na)], cap)
            pb = acb_series([other.coeffs.get(t_b - k, z0) for k in range(nb)], cap)
            out = {t_out - k: c for k, c in enumerate((pa * pb).coeffs()) if not c.is_zero()}
            return Laurent(out, floor)
        out = {}
        for pa, ca in self.coeffs.items():
            for pb, cb in other.coeffs.items():
                p = pa + pb
                if floor is not None and p < floor:
                    continue
                prod = ca * cb
                out[p] = out[p] + prod if p in out else prod
        return Laurent(out, floor)

    def truncate(self, min_floor):
        if self.floor is not None and self.floor >= min_floor:
            return self
        return Laurent({p: c for p, c in self.coeffs.items() if p >= min_floor}, min_floor)

    def shift(self, k):
        if not k:
            return self
        return Laurent({p + k: c for p, c in self.coeffs.items()}, None if self.floor is None else self.floor + k)

    def dr(self):
        out = {p - 1: c * p for p, c in self.coeffs.items() if p != 0}
        return Laurent(out, None if self.floor is None else self.floor - 1)

    def integrate(self):
        out = {p + 1: c / (p + 1) for p, c in self.coeffs.items() if p != -1}
        return Laurent(out, None if self.floor is None else self.floor + 1)

    def constant(self):
        return Laurent.const(self.coeff(0))

    def div_f(self, min_floor=None):
        if self.is_exact_zero():
            return Laurent({}, None)
        floor = self.floor if self.floor is not None else min_floor
        if floor is None:
            raise RuntimeError("div_f requires a finite truncation floor on an exact series")
        top = self.top()
        if top < floor:
            return Laurent({}, floor)
        out = {}
        running = acb(0)
        for p in range(top, floor - 1, -1):
            c = self.coeffs.get(p)
            if c is not None:
                running = running + c
            if not running.is_zero():
                out[p] = running
        return Laurent(out, floor)

    def mul_f(self):
        return self - self.shift(-1)




def _ladder(ell, spin, axis):
    lam_p1 = ell * (ell + 1) // 2
    if axis == 2:
        target = spin + 1
        if abs(target) > ell:
            return None
        factor = -1 if spin >= 0 else -(lam_p1 - spin * (spin + 1) // 2)
    else:
        target = spin - 1
        if abs(target) > ell:
            return None
        factor = 1 if spin <= 0 else lam_p1 - spin * (spin - 1) // 2
    return target, factor


class Modes:
    __slots__ = ("chain", "terms")

    def __init__(self, chain, terms):
        cleaned = {}
        for key, vec in terms.items():
            nz = {a: s for a, s in vec.items() if not s.is_exact_zero()}
            if nz:
                cleaned[key] = nz
        self.chain = chain
        self.terms = cleaned

    def is_zero(self):
        return not self.terms

    def __add__(self, other):
        out = {k: dict(v) for k, v in self.terms.items()}
        for k, vec in other.terms.items():
            if k not in out:
                out[k] = dict(vec)
            else:
                dst = out[k]
                for a, s in vec.items():
                    dst[a] = dst[a] + s if a in dst else s
        return Modes(self.chain, out)

    def __neg__(self):
        return Modes(self.chain, {k: {a: -s for a, s in v.items()} for k, v in self.terms.items()})

    def __sub__(self, other):
        return self + (-other)

    def scale(self, factor):
        if isinstance(factor, Laurent):
            return Modes(self.chain, {k: {a: s * factor for a, s in v.items()} for k, v in self.terms.items()})
        v = acb(factor)
        if v.is_zero():
            return self.chain.zero
        return Modes(self.chain, {k: {a: s.scale(v) for a, s in vec.items()} for k, vec in self.terms.items()})

    def __mul__(self, other):
        if not isinstance(other, Modes):
            return self.scale(other)
        if not self.terms or not other.terms:
            return self.chain.zero
        chain = self.chain
        out = {}
        for ka, va in self.terms.items():
            for kb, vb in other.terms.items():
                if not ka:
                    s0 = va[()]
                    dst = out.setdefault(kb, {})
                    for a, sb in vb.items():
                        prod = s0 * sb
                        dst[a] = dst[a] + prod if a in dst else prod
                    continue
                if not kb:
                    s0 = vb[()]
                    dst = out.setdefault(ka, {})
                    for a, sa in va.items():
                        prod = sa * s0
                        dst[a] = dst[a] + prod if a in dst else prod
                    continue
                slots_a, ell_a, spin_a, pow_a = ka
                slots_b, ell_b, spin_b, pow_b = kb
                if len(slots_a) + len(slots_b) > chain.max_order or not set(slots_a).isdisjoint(slots_b):
                    continue
                merged_slots = tuple(sorted(slots_a + slots_b))
                spin = spin_a + spin_b
                lo = max(abs(ell_a - ell_b), abs(spin))
                hi = ell_a + ell_b
                allowed = chain.reachable_ells(merged_slots)
                if not allowed:
                    continue
                merged_pow = pow_a + pow_b
                for J in range(lo, hi + 1):
                    if J not in allowed:
                        continue
                    vdict = chain.vertex(slots_a, ell_a, spin_a, slots_b, ell_b, spin_b, merged_slots, J)
                    if not vdict:
                        continue
                    dst = out.setdefault((merged_slots, J, spin, merged_pow), {})
                    for (aa, ab), outs in vdict.items():
                        sa = va.get(aa)
                        if sa is None:
                            continue
                        sb = vb.get(ab)
                        if sb is None:
                            continue
                        pair = sa * sb
                        if pair.is_exact_zero():
                            continue
                        for ao, coeff in outs:
                            prod = pair.scale(coeff)
                            if not prod.is_exact_zero():
                                dst[ao] = dst[ao] + prod if ao in dst else prod
        return Modes(chain, out)

    def truncate(self, min_floor):
        return Modes(self.chain, {k: {a: s.truncate(min_floor) for a, s in vec.items()} for k, vec in self.terms.items()})

    def degree(self, d):
        if d == 0:
            return Modes(self.chain, {(): self.terms[()]} if () in self.terms else {})
        return Modes(self.chain, {k: v for k, v in self.terms.items() if k and len(k[0]) == d})

    def at_most(self, d):
        return Modes(self.chain, {k: v for k, v in self.terms.items() if (0 if not k else len(k[0])) <= d})

    def filter_powers(self, power_map):
        return Modes(self.chain, {k: v for k, v in self.terms.items()
                                  if not k or k[3] == power_map.get((k[0], k[1]), k[3])})

    def shift(self, k):
        return Modes(self.chain, {key: {a: s.shift(k) for a, s in v.items()} for key, v in self.terms.items()})

    def integrate(self):
        return Modes(self.chain, {key: {a: s.integrate() for a, s in v.items()} for key, v in self.terms.items()})

    def constant(self):
        return Modes(self.chain, {key: {a: s.constant() for a, s in v.items()} for key, v in self.terms.items()})

    def vec(self, slots, ell, spin, power=0):
        return self.terms.get((slots, ell, spin, power), {})




def _symmetric_matrix(fn):
    m = [[None] * 4 for _ in range(4)]
    for a in range(4):
        for b in range(a, 4):
            m[a][b] = m[b][a] = fn(a, b)
    return m


def _sum_modes(chain, items):
    acc = chain.zero
    for item in items:
        if not item.is_zero():
            acc = acc + item
    return acc


def _outgoing_jost(ell, nu, depth):
    lam = (ell - 1) * (ell + 2) // 2
    two_lp1 = 2 * (lam + 1)
    two_lp5 = 2 * lam + 5
    u = {0: acb(1)}
    for q in range(-1, -depth - 1, -1):
        rhs = acb(0)
        if q + 1 <= 0:
            rhs = rhs - (-2 * nu * (q + 1) + (q + 1) * q - two_lp1) * u[q + 1]
        if q + 2 <= 0:
            rhs = rhs - (-(q + 2) * (2 * q + 1) + two_lp5) * u[q + 2]
        if q + 3 <= 0:
            rhs = rhs - (q * (q + 4)) * u[q + 3]
        u[q] = rhs / (2 * nu * q)
    return Laurent(u, floor=-depth)


def _outgoing_profile(ell, nu, u0, raw_source, default_depth):
    lam = (ell - 1) * (ell + 2) // 2
    two_lp1 = 2 * (lam + 1)
    two_lp5 = 2 * lam + 5
    s_top = raw_source.top()
    q_max = max(0, (s_top + 1) if s_top is not None else 0)
    u_floor = -default_depth if raw_source.floor is None else max(-default_depth, raw_source.floor + 1)
    u = {}
    for q in range(q_max, u_floor - 1, -1):
        if q == 0:
            if not u0.is_zero():
                u[0] = u0
            continue
        rhs = raw_source.coeff(q - 1)
        if (q + 1) in u:
            rhs = rhs - (-2 * nu * (q + 1) + (q + 1) * q - two_lp1) * u[q + 1]
        if (q + 2) in u:
            rhs = rhs - (-(q + 2) * (2 * q + 1) + two_lp5) * u[q + 2]
        if (q + 3) in u:
            rhs = rhs - (q * (q + 4)) * u[q + 3]
        val = rhs / (2 * nu * q)
        if not val.is_zero():
            u[q] = val
    return Laurent(u, floor=u_floor)


def _dr_static(series, nu, min_floor):
    return series.dr() + series.scale(nu).div_f(min_floor)


def _master_source(ell, parity, nu, T, min_floor):
    lam = (ell - 1) * (ell + 2) // 2
    d = lambda x: _dr_static(x, nu, min_floor)
    z = Laurent.zero()
    if parity == "O":
        tr_m = T.get("r-", z)
        tt_m = T.get("t-", z)
        return (tr_m.scale(-nu) - d(tt_m)).mul_f().shift(1).scale(acb(2) / lam)
    tt = T.get("tt", z)
    tr = T.get("tr", z)
    rr = T.get("rr", z)
    rp = T.get("r+", z)
    tf = T.get("tf+", z)
    f_poly = Laurent({0: acb(1), -1: acb(-1)})
    f2_poly = f_poly * f_poly
    c_tt = Laurent({1: acb(lam - 1), 0: acb(fmpq(1, 2))})
    c_rr = Laurent({1: acb(lam + 1), 0: acb(fmpq(-3, 2))}) * f2_poly
    c_rp = Laurent({0: acb(2 * (lam + 1)), -1: acb(-6)}) * f2_poly
    c_tf = f_poly * Laurent({-1: acb(-2 * lam * (lam + 1)), -2: acb(-6), -3: acb(9)})
    expr = (
        (d(tt) + tr.scale(nu)).mul_f().shift(2)
        - tt * c_tt
        + rr * c_rr
        + rp * c_rp
        + (d(tf) * f2_poly).shift(-1).scale(3)
        + tf * c_tf
    )
    return expr.scale(acb(1) / (lam * (lam + 1)))


def _to_outgoing_metric(parity, h, min_floor):
    if parity == "O":
        todd = h["todd"]
        rodd = h["rodd"] + todd.div_f(min_floor)
        return {"uodd": todd, "rodd": rodd}
    htt, htr, hrr = h["tt"], h["tr"], h["rr"]
    htt_f = htt.div_f(min_floor)
    ur = htr + htt_f
    rr_u = hrr + (htr.scale(2) + htt_f).div_f(min_floor)
    out = {"uu": htt, "ur": ur, "rr": rr_u}
    if "trace" in h:
        out["trace"] = h["trace"]
    return out


def _rw_outgoing_metric(ell, parity, nu, U, P, T, min_floor):
    lam = (ell - 1) * (ell + 2) // 2
    z = Laurent.zero()
    if parity == "O":
        t_m = T.get("t-", z)
        r_m = T.get("r-", z)
        todd = (U.mul_f() + P.shift(1)).scale(fmpq(1, 2)) + t_m.shift(2).scale(acb(1) / lam)
        rodd = U.shift(1).scale(-nu / 2).div_f(min_floor) + r_m.shift(2).scale(acb(1) / lam)
        return _to_outgoing_metric("O", {"todd": todd, "rodd": rodd}, min_floor)
    c_l = acb(fmpq(2, 3)) * lam * (lam + 1)
    inv_kappa = acb(1) / ((c_l - nu) * (c_l + nu))
    f_poly = Laurent({0: acb(1), -1: acb(-1)})
    f2_poly = f_poly * f_poly
    c_plus = Laurent({0: c_l, -1: acb(lam + 1)})
    q_coef = Laurent({0: c_l * nu * nu, -1: c_l * c_l * (lam + 1), -2: c_l * (lam + 1), -3: -c_l * (lam + 1)})
    tt = T.get("tt", z)
    tr = T.get("tr", z)
    rr = T.get("rr", z)
    rp = T.get("r+", z)
    tf = T.get("tf+", z)
    K = (
        P * c_plus.scale(c_l)
        + U * q_coef
        + (tt * c_plus).shift(2).scale(fmpq(-2, 3))
        + (tr * f_poly).shift(2).scale(acb(fmpq(2, 3)) * nu)
        + (rr * f2_poly).shift(1).scale(acb(fmpq(2, 3)) * (lam + 1))
        + (rp * f2_poly).scale(acb(fmpq(4, 3)) * (lam + 1))
        + (tf * f_poly * c_plus).shift(-1).scale(-2)
    ).scale(inv_kappa)
    base = U.shift(-1).scale(lam * (lam + 1)) - K.scale(lam)
    dK = _dr_static(K, nu, min_floor)
    hrr = base.div_f(min_floor).div_f(min_floor) + dK.shift(1).div_f(min_floor)
    htt = base + dK.mul_f().shift(1) + tf.mul_f().scale(2)
    htr = (
        (U.scale(lam) - K * Laurent({1: acb(1), 0: acb(-fmpq(3, 2)) / (lam + 1)})).scale(nu).div_f(min_floor)
        + tr.shift(2).scale(acb(1) / (lam + 1))
    )
    return _to_outgoing_metric("E", {"tt": htt, "rr": hrr, "tr": htr, "trace": K.shift(2)}, min_floor)


def _low_outgoing_metric(ell, parity, nu, T, min_floor):
    z = Laurent.zero()
    inv_nu = acb(1) / nu
    if parity == "O":
        todd = T.get("r-", z).mul_f().shift(1).scale(-acb(fmpq(2, 3)) * inv_nu)
        rodd = T.get("t-", z).shift(1).div_f(min_floor).scale(-acb(fmpq(2, 3)) * inv_nu)
        return _to_outgoing_metric("O", {"todd": todd, "rodd": rodd}, min_floor)
    if ell == 0:
        tr = T.get("tr", z)
        tt = T.get("tt", z)
        rr = T.get("rr", z)
        htt = tr.mul_f().shift(1).scale(-inv_nu)
        htr = (rr.mul_f() + tt.div_f(min_floor)).shift(1).scale(-inv_nu / 2)
        hrr = tr.shift(1).div_f(min_floor).scale(-inv_nu)
        return _to_outgoing_metric("E", {"tt": htt, "tr": htr, "rr": hrr}, min_floor)
    tt = T.get("tt", z)
    tr = T.get("tr", z)
    rr = T.get("rr", z)
    rp = T.get("r+", z)
    delta = tt.shift(3).scale(-fmpq(1, 3))
    d_delta = _dr_static(delta, nu, min_floor)
    htt = (rp.mul_f().scale(2) + tr.shift(2).scale(nu) + rr.mul_f().shift(1)).mul_f().shift(2).scale(fmpq(2, 3)) - delta.shift(-1)
    htr = tr.shift(2) - delta.shift(1).div_f(min_floor).scale(2 * nu)
    hrr = d_delta.shift(1).div_f(min_floor).scale(2) - delta.shift(-1).div_f(min_floor).div_f(min_floor).scale(3)
    return _to_outgoing_metric("E", {"tt": htt, "tr": htr, "rr": hrr, "trace": delta.shift(2).scale(2)}, min_floor)


def mp_constant(ell, parity, nu, parts):
    lam = (ell - 1) * (ell + 2) // 2
    z = Laurent.zero()
    g = lambda name, p: parts.get(name, z).coeff(p)
    if parity == "O":
        return (nu * (g("r+", -1) + g("r-", -1)) / 2 - (g("u+", 0) + g("u-", 0))) / lam
    ll1 = lam * (lam + 1)
    val = (
        g("uu", -1)
        + (-2 * g("ur", -1) + 2 * g("ur", 0))
        + (g("rr", -1) - 2 * g("rr", 0) + g("rr", 1))
        + (-nu * g("trace", 0) + (lam + 1) * g("trace", 1))
        + ((2 * lam + 2) * (g("u-", 0) - g("u+", 0)) - 3 * (g("u-", 1) - g("u+", 1))) / 2
        + ((2 * lam + 2) * (g("r+", 0) - g("r-", 0)) - (2 * lam + 5) * (g("r+", 1) - g("r-", 1))
           + 3 * (g("r+", 2) - g("r-", 2))) / 2
        + ((2 * ll1 - 3 * nu) * (g("++", 1) + g("--", 1)) + 3 * (g("++", 3) + g("--", 3))) / 4
    )
    return val / ll1


class BondiChain:
    def __init__(self, parents, frequencies, targets, active_slots, sign, depth):
        self.parents = parents
        self.active_slots = tuple(sorted(active_slots))
        self.active_set = set(self.active_slots)
        self.sign = sign
        self.depth = depth
        self.max_order = max((len(slots) for slots in targets), default=1)
        self.bondi_floor = -(3 * self.max_order + 4)
        self.targets = targets
        self.zero = Modes(self, {})
        self.f = Laurent({0: acb(1), -1: acb(-1)})
        self.half = acb(fmpq(1, 2))
        self._nu_base = frequencies
        self._nu_cache = {}
        self._space_cache = {}
        self._vertex_cache = {}
        self._reachable_cache = {}

        r = Laurent.mono(1, 1)
        inv_r = Laurent.mono(-1, 1)
        inv_r2 = Laurent.mono(-2, 1)
        half_fp = Laurent.mono(-2, fmpq(1, 2))
        self._bg_metric = {
            (0, 0): -self.f, (0, 1): Laurent.const(-1), (1, 0): Laurent.const(-1),
            (2, 3): Laurent.mono(2, 1), (3, 2): Laurent.mono(2, 1),
        }
        self._bg_inverse = {
            (0, 1): Laurent.const(-1), (1, 0): Laurent.const(-1), (1, 1): self.f,
            (2, 3): inv_r2, (3, 2): inv_r2,
        }
        self._gamma = {
            (0, 0, 0): -half_fp, (1, 0, 0): self.f * half_fp, (1, 0, 1): half_fp, (1, 1, 0): half_fp,
            (0, 2, 3): r, (0, 3, 2): r, (1, 2, 3): -(r * self.f), (1, 3, 2): -(r * self.f),
            (2, 1, 2): inv_r, (2, 2, 1): inv_r, (3, 1, 3): inv_r, (3, 3, 1): inv_r,
        }

        self.U = {}
        self.P = {}
        self.shears = {}
        self.powers = {}
        self.vectors = []
        self.h_rw = [[self.zero] * 4 for _ in range(4)]
        self.g_bondi = _symmetric_matrix(
            lambda a, b: Modes(self, {(): {(): self._bg_metric[a, b]}}) if (a, b) in self._bg_metric else self.zero
        )

    def nu(self, slots):
        if slots not in self._nu_cache:
            base = self._nu_base.get(slots)
            if base is None:
                val = sum((self._nu_base[(s,)].to_acb() for s in slots), acb(0))
            else:
                val = base.to_acb()
            self._nu_cache[slots] = val if self.sign > 0 else -val
        return self._nu_cache[slots]

    def space(self, slots, ell):
        key = (slots, ell)
        if key not in self._space_cache:
            self._space_cache[key] = coupling_space(slots, tuple(self.parents[s - 1]["l"] for s in slots), ell)
        return self._space_cache[key]

    def reachable_ells(self, slots):
        if slots not in self._reachable_cache:
            sset = set(slots)
            if not sset <= self.active_set:
                self._reachable_cache[slots] = frozenset()
            else:
                found = set()
                if slots in self.targets:
                    found.update(self.targets[slots])
                sel_ells = [self.parents[s - 1]["l"] for s in slots]
                lo_sel, hi_sel = least_total(sel_ells), sum(sel_ells)
                for tslots, tells in self.targets.items():
                    if len(tslots) > len(slots) and sset < set(tslots):
                        comp_ells = [self.parents[s - 1]["l"] for s in tslots if s not in sset]
                        lo_comp, hi_comp = least_total(comp_ells), sum(comp_ells)
                        for target_ell in tells:
                            lo = max(0, lo_sel, target_ell - hi_comp, lo_comp - target_ell)
                            hi = min(hi_sel, target_ell + hi_comp)
                            found.update(range(lo, hi + 1))
                self._reachable_cache[slots] = frozenset(found)
        return self._reachable_cache[slots]

    def vertex(self, slots_a, ell_a, spin_a, slots_b, ell_b, spin_b, merged_slots, J):
        key = (slots_a, ell_a, spin_a, slots_b, ell_b, spin_b, J)
        if key not in self._vertex_cache:
            sp_a = self.space(slots_a, ell_a)
            sp_b = self.space(slots_b, ell_b)
            sp_t = self.space(merged_slots, J)
            val = reduced_vertex((sp_a, sp_b), sp_t, (spin_a, spin_b))
            out = {}
            for legs, block in val.blocks.items():
                if not block:
                    continue
                ia = next(i for i, leg in enumerate(legs) if leg.variance == "in" and leg.space.slots == slots_a)
                ib = next(i for i, leg in enumerate(legs) if leg.variance == "in" and leg.space.slots == slots_b)
                io = next(i for i, leg in enumerate(legs) if leg.variance == "out")
                for alphas, surd in block.items():
                    c = surd.to_acb()
                    if not c.is_zero():
                        out.setdefault((alphas[ia], alphas[ib]), []).append((alphas[io], c))
            self._vertex_cache[key] = out
        return self._vertex_cache[key]


    def d(self, x, axis):
        if x.is_zero():
            return self.zero
        if axis == 0:
            out = {}
            for k, vec in x.terms.items():
                if not k:
                    continue
                neg_nu = -self.nu(k[0])
                out[k] = {a: s.scale(neg_nu) for a, s in vec.items()}
            return Modes(self, out)
        if axis == 1:
            return Modes(self, {k: {a: s.dr() for a, s in vec.items()} for k, vec in x.terms.items()})
        out = {}
        for k, vec in x.terms.items():
            if not k:
                continue
            slots, ell, spin, power = k
            step = _ladder(ell, spin, axis)
            if step is None:
                continue
            target_spin, factor = step
            dst = out.setdefault((slots, ell, target_spin, power), {})
            for a, s in vec.items():
                scaled = s.scale(factor)
                dst[a] = dst[a] + scaled if a in dst else scaled
        return Modes(self, out)

    def covariant(self, tensor, variance, indices, axis):
        result = self.d(tensor(*indices), axis)
        for pos, (idx, sgn) in enumerate(zip(indices, variance)):
            for other in range(4):
                gamma = self._gamma.get((idx, axis, other) if sgn > 0 else (other, axis, idx))
                if gamma is None:
                    continue
                changed = list(indices)
                changed[pos] = other
                term = tensor(*changed)
                if not term.is_zero():
                    scaled = term.scale(gamma)
                    result = result + scaled if sgn > 0 else result - scaled
        return result

    def lie(self, vector, metric):
        dxi = {(a, c): self.covariant(lambda k: vector[k], (1,), (c,), a) for a in range(4) for c in range(4)}

        def comp(a, b):
            parts = []
            for c in range(4):
                vc = vector[c]
                if not vc.is_zero():
                    parts.append(vc * self.covariant(lambda i, j: metric[i][j], (-1, -1), (a, b), c))
                if not metric[c][b].is_zero() and not dxi[a, c].is_zero():
                    parts.append(metric[c][b] * dxi[a, c])
                if not metric[a][c].is_zero() and not dxi[b, c].is_zero():
                    parts.append(metric[a][c] * dxi[b, c])
            return _sum_modes(self, parts)

        return _symmetric_matrix(comp)

    def _degree_product(self, x, y, degree):
        parts = []
        if x is y:
            for d in range((degree + 1) // 2):
                parts.append((x.degree(d) * x.degree(degree - d)).scale(2))
            if degree % 2 == 0:
                half = x.degree(degree // 2)
                parts.append(half * half)
        else:
            for d in range(degree + 1):
                parts.append(x.degree(d) * y.degree(degree - d))
        return _sum_modes(self, parts)

    def _relabeling(self, x, spin, factor):
        out = {}
        for (slots, ell, _, power), vec in x.shift(-2).constant().terms.items():
            if ell >= 2:
                out[(slots, ell, spin, power)] = {a: s.scale(factor) for a, s in vec.items()}
        return Modes(self, out)

    def _boost(self, x):
        out = {}
        for key, vec in x.shift(-2).constant().terms.items():
            if key and key[1] == 1:
                inv = -acb(1) / self.nu(key[0])
                out[key] = {a: s.scale(inv) for a, s in vec.items()}
        return Modes(self, out)

    def gauge(self, metric, degree, block_powers=None):
        h = _symmetric_matrix(lambda a, b: metric[a][b].degree(degree))
        det = self._degree_product(metric[2][3], metric[3][2], degree) - self._degree_product(metric[2][2], metric[3][3], degree)
        if block_powers is not None:
            power_map = dict(block_powers)
            for m in (*[h[a][b] for a in range(4) for b in range(a, 4)], det):
                for k in m.terms:
                    if k:
                        blk = (k[0], k[1])
                        power_map[blk] = max(power_map.get(blk, 0), k[3])
            h = _symmetric_matrix(lambda a, b: h[a][b].filter_powers(power_map))
            det = det.filter_powers(power_map)
        t = h[1][1].scale(-self.half).integrate()
        dt_p, dt_m = self.d(t, 2), self.d(t, 3)
        vp = (h[1][2] + dt_p).shift(-2).integrate()
        vm = (h[1][3] + dt_m).shift(-2).integrate()
        radial = det.shift(-3).scale(fmpq(1, 4)) - (self.d(vm, 2) + self.d(vp, 3)).shift(1).scale(self.half)
        Yp = self._boost(h[0][2] + dt_p.scale(self.f) + self.d(radial, 2))
        Ym = self._boost(h[0][3] + dt_m.scale(self.f) + self.d(radial, 3))
        if degree > 2:
            Yp = Yp + self._relabeling(h[2][2], 1, -self.half)
            Ym = Ym + self._relabeling(h[3][3], -1, self.half)
        div = self.d(Ym, 2) + self.d(Yp, 3)
        res = (h[0][1] + self.d(t, 0) + self.d(t, 1).scale(self.f) + self.d(radial, 1) - div.scale(self.half)).constant()
        T = Modes(self, {k: {a: s.scale(acb(1) / self.nu(k[0])) for a, s in vec.items()}
                         for k, vec in res.terms.items() if k})
        half_lap = Modes(self, {k: {a: s.scale(-(k[1] * (k[1] + 1) // 2)) for a, s in vec.items()}
                                for k, vec in T.terms.items() if k and k[1] != 0})
        return [
            t + T,
            radial + half_lap - div.shift(1).scale(self.half),
            vm + Ym - self.d(T, 3).shift(-1),
            vp + Yp - self.d(T, 2).shift(-1),
        ]

    def _apply_flow(self, metric, vector, degree):
        result, current = metric, metric
        for k in range(1, self.max_order // degree + 1):
            truncated = _symmetric_matrix(lambda a, b: current[a][b].at_most(self.max_order - degree))
            current = self.lie(vector, truncated)
            weight = acb(fmpq(-1 if k % 2 else 1, factorial(k)))
            result = _symmetric_matrix(lambda a, b: result[a][b] + current[a][b].scale(weight))
        return result

    def _add_metric_block(self, target, slots, ell, parity, h_out_by_alpha, power=0):
        places = ((((0, 0), "uu", 0), ((0, 1), "ur", 0), ((1, 1), "rr", 0), ((2, 3), "trace", 0)) if parity == "E"
                  else (((0, 2), "uodd", 1), ((0, 3), "uodd", -1), ((1, 2), "rodd", 1), ((1, 3), "rodd", -1)))
        for (a, b), comp, spin in places:
            vec = {alpha: h[comp] for alpha, h in h_out_by_alpha.items() if comp in h and not h[comp].is_exact_zero()}
            if vec:
                mode = Modes(self, {(slots, ell, spin, power): vec})
                target[a][b] = target[b][a] = target[a][b] + mode

    def _einstein_stress(self, degree):
        h = self.h_rw
        bg_inv = _symmetric_matrix(
            lambda a, b: Modes(self, {(): {(): self._bg_inverse[a, b]}}) if (a, b) in self._bg_inverse else self.zero
        )
        inv = [bg_inv]
        h_deg = [None] + [_symmetric_matrix(lambda a, b: h[a][b].degree(j)) for j in range(1, degree)]
        left = [None]
        for j in range(1, degree):
            left.append([[_sum_modes(self, (h_deg[j][c][b].scale(self._bg_inverse[a, c])
                                            for c in range(4) if (a, c) in self._bg_inverse))
                          for b in range(4)] for a in range(4)])
        for k in range(1, degree):
            inv.append(_symmetric_matrix(
                lambda a, b: -_sum_modes(self, (left[j][a][c] * inv[k - j][c][b]
                                                for j in range(1, k + 1) for c in range(4)))
            ))

        dh = {}
        for c in range(4):
            for a in range(4):
                for b in range(a, 4):
                    dh[c, a, b] = self.covariant(lambda i, j: h[i][j], (-1, -1), (a, b), c)

        def get_dh(c, a, b):
            return dh[c, a, b] if a <= b else dh[c, b, a]

        lowered = {}
        for m in range(4):
            for n in range(m, 4):
                full_s = [get_dh(m, s, n) + get_dh(n, s, m) - get_dh(s, m, n) for s in range(4)]
                lowered[m, n] = [None] + [[fs.degree(j) for fs in full_s] for j in range(1, degree)]

        C = [None] * (degree + 1)
        tr = [None] * (degree + 1)
        for k in range(1, degree + 1):
            Ck = {}
            j_hi = min(k, degree - 1)
            for m in range(4):
                for n in range(m, 4):
                    for l in range(4):
                        val = _sum_modes(self, (inv[k - j][l][s] * lowered[m, n][j][s]
                                                for j in range(1, j_hi + 1) for s in range(4))).scale(self.half)
                        Ck[l, m, n] = Ck[l, n, m] = val
            C[k] = Ck
            tr[k] = [_sum_modes(self, (Ck[l, l, m] for l in range(4))) for m in range(4)]

        Cd, td = C[degree], tr[degree]
        R = {}
        for m, n in ALL_SYM:
            div = _sum_modes(self, (self.covariant(lambda a, b, c: Cd[a, b, c], (1, -1, -1), (l, m, n), l) for l in range(4)))
            grad = self.covariant(lambda a: td[a], (-1,), (m,), n)
            quad = (
                _sum_modes(self, (tr[a][s] * C[degree - a][s, m, n] for a in range(1, degree) for s in range(4)))
                - _sum_modes(self, (C[a][l, n, s] * C[degree - a][s, l, m]
                                    for a in range(1, degree) for l in range(4) for s in range(4)))
            )
            R[m, n] = div - grad + quad
        scalar = _sum_modes(self, (R[min(a, b), max(a, b)].scale(c) for (a, b), c in self._bg_inverse.items()))
        T = {}
        for m, n in STRESS:
            g_mn = R[m, n] - scalar.scale(self._bg_metric[m, n]).scale(self.half) if (m, n) in self._bg_metric else R[m, n]
            T[m, n] = -g_mn
        return T

    def _static_stress_for(self, T_out, slots, ell, parity, power=0):
        min_floor = -self.depth
        alphas = self.space(slots, ell).component_ids()
        z = Laurent.zero(floor=min_floor)
        out = {}
        for alpha in alphas:
            if parity == "O":
                u_p = T_out[0, 2].vec(slots, ell, 1, power).get(alpha, z)
                u_m = T_out[0, 3].vec(slots, ell, -1, power).get(alpha, z)
                r_p = T_out[1, 2].vec(slots, ell, 1, power).get(alpha, z)
                r_m = T_out[1, 3].vec(slots, ell, -1, power).get(alpha, z)
                t_m = (u_p + u_m).scale(self.half)
                r_m_s = (r_p + r_m).scale(self.half) - t_m.div_f(min_floor)
                out[alpha] = {"t-": t_m, "r-": r_m_s}
            else:
                uu = T_out[0, 0].vec(slots, ell, 0, power).get(alpha, z)
                ur = T_out[0, 1].vec(slots, ell, 0, power).get(alpha, z)
                rr_u = T_out[1, 1].vec(slots, ell, 0, power).get(alpha, z)
                uu_f = uu.div_f(min_floor)
                tr = ur - uu_f
                rr = rr_u - (ur.scale(2) - uu_f).div_f(min_floor)
                comp = {"tt": uu, "tr": tr, "rr": rr}
                if ell >= 1:
                    u_p = T_out[0, 2].vec(slots, ell, 1, power).get(alpha, z)
                    u_m = T_out[0, 3].vec(slots, ell, -1, power).get(alpha, z)
                    r_p = T_out[1, 2].vec(slots, ell, 1, power).get(alpha, z)
                    r_m = T_out[1, 3].vec(slots, ell, -1, power).get(alpha, z)
                    comp["r+"] = ((r_m - r_p) - (u_m - u_p).div_f(min_floor)).scale(self.half)
                if ell >= 2:
                    pp = T_out[2, 2].vec(slots, ell, 2, power).get(alpha, z)
                    mm = T_out[3, 3].vec(slots, ell, -2, power).get(alpha, z)
                    comp["tf+"] = (pp + mm).scale(self.half)
                out[alpha] = comp
        return out


    def add_parents(self, parent_amps, parent_shears):
        from numeric.modes import ModeKey

        h1 = [[self.zero] * 4 for _ in range(4)]
        for s in self.active_slots:
            p = self.parents[s - 1]
            ell, parity = p["l"], p["parity"]
            slots = (s,)
            key = ModeKey(slots, ell, parity)
            nu = self.nu(slots)
            amp = parent_amps[key]
            U = _outgoing_jost(ell, nu, self.depth).scale(amp)
            P = U.scale(nu) + U.dr().mul_f()
            self.U[key] = {(): U}
            self.P[key] = {(): P}
            self.shears[key] = {(): parent_shears[key]}
            self.powers[key] = 0
            h_out = _rw_outgoing_metric(ell, parity, nu, U, P, {}, -self.depth)
            self._add_metric_block(h1, slots, ell, parity, {(): h_out}, power=0)
        self.h_rw = _symmetric_matrix(lambda a, b: self.h_rw[a][b] + h1[a][b])
        self.g_bondi = _symmetric_matrix(lambda a, b: self.g_bondi[a][b] + h1[a][b].truncate(self.bondi_floor))
        if self.max_order >= 2:
            xi1 = self.gauge(self.g_bondi, 1)
            self.vectors.append(xi1)
            self.g_bondi = self._apply_flow(self.g_bondi, xi1, 1)

    def evaluate_delta(self, delta_pieces, space, target_power=0):
        result = {alpha: Laurent.zero() for alpha in space.component_ids()}
        if not delta_pieces:
            return result
        for p, terms in delta_pieces.items():
            for factors, entries in terms:
                if sum(self.powers.get(mkey, 0) for mkey, _ in factors) != target_power:
                    continue
                factor_sign = 1
                if self.sign < 0:
                    for mkey, _ in factors:
                        factor_sign *= PARITY_SIGN[mkey.parity]
                series_by_alphas = {}
                for alpha_out, alphas_in, raw_val in entries:
                    if alphas_in not in series_by_alphas:
                        prod_ser = Laurent.const(1)
                        for (mkey, kind), a_in in zip(factors, alphas_in):
                            src = (self.U if kind == "q" else self.P)[mkey].get(a_in)
                            if src is None:
                                prod_ser = Laurent.zero()
                                break
                            prod_ser = prod_ser * src
                        series_by_alphas[alphas_in] = prod_ser
                    prod_ser = series_by_alphas[alphas_in]
                    if prod_ser.is_exact_zero():
                        continue
                    c = decode_acb(raw_val)
                    if factor_sign < 0:
                        c = -c
                    result[alpha_out] = result[alpha_out] + prod_ser.scale(c).shift(p)
        return result

    def radiation_stress(self, slots, ell, target_power=0):
        sset = set(slots)
        by_sub = {}
        for mkey, shear_vec in self.shears.items():
            if len(mkey.slots) < len(slots) and set(mkey.slots) < sset:
                by_sub.setdefault(mkey.slots, []).append((mkey, shear_vec))
        nu_sq = self.nu(slots) ** 2
        out = {alpha: acb(0) for alpha in self.space(slots, ell).component_ids()}
        for sub_a, list_a in by_sub.items():
            sub_b = tuple(sorted(sset - set(sub_a)))
            if sub_a > sub_b or sub_b not in by_sub:
                continue
            list_b = by_sub[sub_b]
            weight = -(nu_sq - self.nu(sub_a) * self.nu(sub_b)) / 2
            for left_sub, left_list, right_sub, right_list in ((sub_a, list_a, sub_b, list_b),
                                                               (sub_b, list_b, sub_a, list_a)):
                for mk_l, sh_l in left_list:
                    pl = self.powers.get(mk_l, 0)
                    sgn_l = PARITY_SIGN[mk_l.parity]
                    for mk_r, sh_r in right_list:
                        if pl + self.powers.get(mk_r, 0) != target_power:
                            continue
                        vdict = self.vertex(left_sub, mk_l.ell, 2, right_sub, mk_r.ell, -2, slots, ell)
                        if not vdict:
                            continue
                        for (al, ar), outs in vdict.items():
                            sl = sh_l.get(al)
                            sr = sh_r.get(ar)
                            if sl is None or sr is None or sl.is_zero() or sr.is_zero():
                                continue
                            pair = sl * sr * weight
                            if sgn_l < 0:
                                pair = -pair
                            for ao, vcoef in outs:
                                out[ao] = out[ao] + pair * vcoef
        return out

    def matching_constant(self, key, delta_pieces, top_power=0, resonant=False):
        slots, ell, parity = key.slots, key.ell, key.parity
        space = self.space(slots, ell)
        if resonant:
            return ({alpha: acb(0) for alpha in space.component_ids()},
                    {alpha: Laurent.zero() for alpha in space.component_ids()})
        nu = self.nu(slots)
        delta_raw = self.evaluate_delta(delta_pieces, space, top_power)
        deg = len(slots)
        ind_g = self.g_bondi
        components = (
            ("uu", 0, 0, 0), ("ur", 0, 1, 0), ("rr", 1, 1, 0), ("trace", 2, 3, 0),
            ("u+", 0, 2, 1), ("u-", 0, 3, -1), ("r+", 1, 2, 1), ("r-", 1, 3, -1),
            ("++", 2, 2, 2), ("--", 3, 3, -2),
        )
        by_alpha = {alpha: {} for alpha in space.component_ids()}
        for name, a, b, spin in components:
            vec = ind_g[a][b].vec(slots, ell, spin, top_power)
            for alpha, ser in vec.items():
                by_alpha[alpha][name] = ser
        rad = self.radiation_stress(slots, ell, top_power) if (parity == "E" and (self.sign > 0 or deg == 2)) else None
        lam = (ell - 1) * (ell + 2) // 2
        flux_den = nu * lam * (lam + 1)
        eta = PARITY_SIGN[parity]
        C = {}
        delta_chain = {}
        for alpha in space.component_ids():
            val = mp_constant(ell, parity, nu, by_alpha[alpha])
            if rad is not None:
                val = val - rad[alpha] / flux_den
            if self.sign > 0:
                C[alpha] = delta_raw[alpha].coeff(0) + val
                delta_chain[alpha] = delta_raw[alpha]
            else:
                C[alpha] = delta_raw[alpha].coeff(0) + (val if eta > 0 else -val)
                delta_chain[alpha] = delta_raw[alpha] if eta > 0 else -delta_raw[alpha]
        return C, delta_chain

    def advance_order(self, degree, amps, shears, delta_map, powers=None, resonant=()):
        from numeric.modes import ModeKey

        if degree >= self.max_order:
            return
        powers = powers or {}
        T_out = self._einstein_stress(degree)
        h_d = [[self.zero] * 4 for _ in range(4)]
        subsets = sorted({
            slots for slots in self._reachable_subsets(degree)
        })
        block_powers = {}
        for slots in subsets:
            nu = self.nu(slots)
            sub_parents = [self.parents[s - 1] for s in slots]
            for J in sorted(self.reachable_ells(slots)):
                parity = parity_of(sub_parents, J)
                if J == 0 and parity == "O":
                    continue
                if J <= 1:
                    p_low = max((k[3] for comp in T_out.values() for k in comp.terms
                                 if k and k[0] == slots and k[1] == J), default=0)
                    block_powers[(slots, J)] = p_low
                    T_static = self._static_stress_for(T_out, slots, J, parity, p_low)
                    h_by_alpha = {alpha: _low_outgoing_metric(J, parity, nu, T_a, -self.depth)
                                  for alpha, T_a in T_static.items()}
                    self._add_metric_block(h_d, slots, J, parity, h_by_alpha, power=p_low)
                else:
                    key = ModeKey(slots, J, parity)
                    p = powers.get(key, 0)
                    self.powers[key] = p
                    block_powers[(slots, J)] = p
                    amp_vec = amps[key]
                    U_reg, P_reg, h_by_alpha = {}, {}, {}
                    if key in resonant:
                        jost = _outgoing_jost(J, nu, self.depth)
                        for alpha in self.space(slots, J).component_ids():
                            U_h = jost.scale(amp_vec[alpha])
                            P_h = U_h.scale(nu) + U_h.dr().mul_f()
                            h_by_alpha[alpha] = _rw_outgoing_metric(J, parity, nu, U_h, P_h, {}, -self.depth)
                            U_reg[alpha], P_reg[alpha] = U_h, P_h
                    else:
                        T_static = self._static_stress_for(T_out, slots, J, parity, p)
                        delta_vec = delta_map[key]
                        for alpha, T_a in T_static.items():
                            S_raw = _master_source(J, parity, nu, T_a, -self.depth)
                            d_ser = delta_vec[alpha]
                            u0 = amp_vec[alpha] + d_ser.coeff(0)
                            U_h = _outgoing_profile(J, nu, u0, S_raw, self.depth)
                            P_h = U_h.scale(nu) + U_h.dr().mul_f()
                            h_by_alpha[alpha] = _rw_outgoing_metric(J, parity, nu, U_h, P_h, T_a, -self.depth)
                            diff = U_h - d_ser
                            u_coeffs = {p: c for p, c in diff.coeffs.items() if p < 0}
                            if not amp_vec[alpha].is_zero():
                                u_coeffs[0] = amp_vec[alpha]
                            U = Laurent(u_coeffs, floor=diff.floor)
                            U_reg[alpha] = U
                            P_reg[alpha] = U.scale(nu) + U.dr().mul_f()
                    self.U[key] = U_reg
                    self.P[key] = P_reg
                    self.shears[key] = shears[key]
                    self._add_metric_block(h_d, slots, J, parity, h_by_alpha, power=p)
        self.h_rw = _symmetric_matrix(lambda a, b: self.h_rw[a][b] + h_d[a][b])
        pushed = _symmetric_matrix(lambda a, b: h_d[a][b].truncate(self.bondi_floor))
        for j, xi in enumerate(self.vectors, 1):
            pushed = self._apply_flow(pushed, xi, j)
        self.g_bondi = _symmetric_matrix(lambda a, b: self.g_bondi[a][b] + pushed[a][b])
        xi_d = self.gauge(self.g_bondi, degree, block_powers if any(block_powers.values()) else None)
        self.vectors.append(xi_d)
        self.g_bondi = self._apply_flow(self.g_bondi, xi_d, degree)

    def _reachable_subsets(self, degree):
        from itertools import combinations
        found = set()
        for tslots in self.targets:
            if len(tslots) > degree:
                for sub in combinations(tslots, degree):
                    if set(sub) <= self.active_set:
                        found.add(sub)
        return found


class BondiHierarchy:
    def __init__(self, parents, frequencies, targets, parent_out_amps, parent_in_amps, parent_shears):
        all_slots = tuple(range(1, len(parents) + 1))
        max_order = max((len(slots) for slots in targets), default=1)
        depth = 4 * max_order * (max_order - 1) // 2 + 4 * max_order + 6
        self.parents = parents
        self.scattering_slots = {i + 1 for i, p in enumerate(parents) if p.get("boundary_condition") == "scattering"}
        self.out = BondiChain(parents, frequencies, targets, all_slots, sign=+1, depth=depth)
        self.out.add_parents(parent_out_amps, parent_shears)
        self.inc = None
        if len(self.scattering_slots) >= 2:
            scat_targets = {}
            for tslots, tells in targets.items():
                if set(tslots) <= self.scattering_slots:
                    scat_targets.setdefault(tslots, set()).update(tells)
                else:
                    from itertools import combinations
                    sub_scat = sorted(s for s in tslots if s in self.scattering_slots)
                    for d in range(2, len(sub_scat) + 1):
                        for sub in combinations(sub_scat, d):
                            sel_ells = [parents[s - 1]["l"] for s in sub]
                            comp_ells = [parents[s - 1]["l"] for s in tslots if s not in sub]
                            lo_sel, hi_sel = least_total(sel_ells), sum(sel_ells)
                            lo_comp, hi_comp = least_total(comp_ells), sum(comp_ells)
                            for target_ell in tells:
                                lo = max(2, lo_sel, target_ell - hi_comp, lo_comp - target_ell)
                                hi = min(hi_sel, target_ell + hi_comp)
                                scat_targets.setdefault(sub, set()).update(range(lo, hi + 1))
            if scat_targets:
                scat_targets = {k: tuple(sorted(v)) for k, v in scat_targets.items()}
                self.inc = BondiChain(parents, frequencies, scat_targets, sorted(self.scattering_slots), sign=-1, depth=depth)
                inc_amps = {k: PARITY_SIGN[k.parity] * parent_in_amps[k]
                            for k in parent_in_amps if k.slots[0] in self.scattering_slots}
                inc_shears = {k: acb(PARITY_SIGN[k.parity])
                              for k in parent_in_amps if k.slots[0] in self.scattering_slots}
                self.inc.add_parents(inc_amps, inc_shears)

    def is_all_scattering(self, slots):
        return self.inc is not None and set(slots) <= self.scattering_slots

    def matching_constants(self, key, delta_pieces, top_power=0, resonant=False):
        C_out, delta_out = self.out.matching_constant(key, delta_pieces, top_power, resonant)
        if not resonant and self.is_all_scattering(key.slots):
            C_in, delta_in = self.inc.matching_constant(key, delta_pieces, 0, False)
        else:
            space = self.out.space(key.slots, key.ell)
            C_in = {alpha: acb(0) for alpha in space.component_ids()}
            delta_in = None
        return C_out, C_in, delta_out, delta_in

    def advance_order(self, degree, out_amps, in_amps, shears, delta_out, delta_in, powers=None, resonant=()):
        self.out.advance_order(degree, out_amps, shears, delta_out, powers=powers, resonant=resonant)
        if self.inc is not None and degree < self.inc.max_order:
            inc_amps = {k: {a: PARITY_SIGN[k.parity] * v for a, v in vec.items()}
                        for k, vec in in_amps.items() if self.is_all_scattering(k.slots)}
            inc_shears = {k: {a: acb(0) for a in vec} for k, vec in inc_amps.items()}
            self.inc.advance_order(degree, inc_amps, inc_shears, delta_in)
