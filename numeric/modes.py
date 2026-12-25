from copy import copy
from functools import cached_property
from dataclasses import dataclass
from typing import NamedTuple
from time import monotonic

from flint import acb, acb_mat, acb_series, arb, ctx, fmpq, fmpq_poly

from numeric.angular import AngularValue, coupling_space
from numeric.bondi import gamma_factor
from numeric.evaluate import decode_acb, encode_acb
from numeric.series import horizon_equation, jost_state, phase_key, regular_profile
from numeric.transport import PoleSystem, transport

MODE_SETTINGS = ("budget_digits", "circle_digits", "homogeneous_digits", "homogeneous_transport_order",
                 "working_precision_digits", "transport_precision_digits", "contour_points",
                 "laplace_start", "watson_order", "watson_overlaps", "contour_cancellation_digits")
MATCH_RADIUS = 2


@dataclass(frozen=True)
class ModeKey:
    slots: tuple
    ell: int
    parity: str

    def __post_init__(self):
        object.__setattr__(self, "slots", tuple(sorted(self.slots)))

    def __str__(self):
        slots = "_".join(map(str, self.slots))
        return f"{slots}:{self.ell}:{self.parity}"



def record(z):
    return {"real": z.real.str(ctx.dps, radius=True), "imag": z.imag.str(ctx.dps, radius=True)}


def vector_records(values):
    return [{"alpha": list(alpha), "value": record(value)} for alpha, value in sorted(values.items())]


def potential_over_f(ell):
    r = fmpq_poly([0, 1])
    return ell * (ell + 1) * r - 3, r**3


def principal_part(numerator, denominator, pole):
    x = fmpq_poly([0, 1])
    n, d = numerator(x + pole).coeffs(), denominator(x + pole).coeffs()
    m = next(j for j, value in enumerate(d) if value)
    e, c = d[m:], []
    for k in range(m):
        rhs = n[k] if k < len(n) else 0
        rhs -= sum(e[j] * c[k - j] for j in range(1, min(k + 1, len(e))))
        c.append(rhs / e[0])
    return {m - k: value for k, value in enumerate(c)}


def _up(value):
    return arb(value.upper())


def _growth(lam, frequency_bound, terms):
    ratio = _up(arb(lam) / terms)
    lead = terms - 2 * frequency_bound
    mid = 2 - 4 * frequency_bound - ratio
    constant = -(2 * frequency_bound + ratio)
    return _up((-mid + (mid * mid - 4 * lead * constant).sqrt()) / (2 * lead))


def tail_majorant(lam, frequency_bound, terms, last, before):
    if not terms > 2 * frequency_bound:
        return None
    u = _growth(arb(lam), frequency_bound, terms)
    theta = 1 + u
    largest = max(_up(abs(last)), _up(theta * abs(before)), _up(theta * abs(last - before) / u))
    return theta, largest


def _truncation(theta, largest, size, slope_size, frequency_bound, terms):
    rate = _up(theta * size)
    if not rate < 1:
        return None
    tail = _up(largest * theta * size**terms / (1 - rate))
    slope = _up(largest * theta * size**(terms - 1) * (terms / (1 - rate) + rate / (1 - rate)**2))
    return tail, _up(frequency_bound * tail + slope_size * slope)


def horizon_series(ell, exponent, x, digits, *, tangent=False, rstar=0):
    kappa = exponent.to_acb()
    lam = ell * (ell + 1)
    l0, l1 = acb(lam - 3), acb(3)
    s, size = _up(abs(kappa)), _up(abs(x))
    radial_slope = x * (1 - x)**2
    slope_size = _up(abs(radial_slope))
    epsilon = arb(10)**(-digits)
    tolerance = epsilon / (1 + epsilon)
    recent, older, difference = acb(1), acb(0), acb(1)
    value, slope, power = acb(1), acb(0), acb(1)
    if tangent:
        drecent = dolder = ddifference = dvalue = dslope = acb(0)
        disk = abs(kappa.imag).lower() / 2
        disk_s = _up(s + disk)
        envelope = envelope_difference = arb(1)
    k = 0
    while True:
        k += 1
        difference_in_frequency = k + 2 * exponent
        if difference_in_frequency.is_zero:
            raise ZeroDivisionError(f"the regular horizon Frobenius solution has an exact pole at k={k}, κ={exponent}")
        pivot = difference_in_frequency.to_acb()
        source = l0 * recent + l1 * older
        difference = ((k - 2) * difference - 2 * kappa * recent + source / k) / pivot
        current = recent + difference
        if tangent:
            dsource = l0 * drecent + l1 * dolder
            ddifference = ((k - 2) * ddifference - 2 * (kappa * drecent + current) + dsource / k) / pivot
            dcurrent = drecent + ddifference
            dslope += k * dcurrent * power
            lower_pivot = (abs(pivot).lower() - 2 * disk).lower()
            envelope_difference = _up((abs(k - 2) * envelope_difference + (2 * disk_s + arb(lam)/k) * envelope)
                                      / lower_pivot)
            envelope = _up(envelope + envelope_difference)
        slope += k * current * power
        power *= x
        value += current * power
        older, recent = recent, current
        if tangent:
            dvalue += dcurrent * power
            dolder, drecent = drecent, dcurrent
        terms = k + 1
        if tangent:
            if not terms > 2 * disk_s:
                continue
            u = _growth(lam, disk_s, terms)
            theta = 1 + u
            largest = max(envelope, _up(theta * envelope_difference / u))
            tail = _truncation(theta, largest, size, slope_size, disk_s, terms)
        else:
            majorant = tail_majorant(lam, s, terms, recent, older)
            if majorant is None:
                continue
            theta, largest = majorant
            tail = _truncation(theta, largest, size, slope_size, s, terms)
        if tail is None:
            continue
        p = kappa * value + radial_slope * slope
        norm = max(abs(value).lower(), abs(p).lower())
        if not max(tail) <= tolerance * norm:
            continue
        derivative = None
        if tangent:
            dp = value + kappa * dvalue + radial_slope * dslope
            tangent_norm = max(norm, abs(dvalue + rstar * value).lower(), abs(dp + rstar * p).lower())
            if not max(tail) * (1 / disk + abs(rstar)) <= tolerance * tangent_norm:
                continue
            derivative = dvalue, dp
        report = {"method": "horizon_series", "terms": terms, "theta": theta.str(20, radius=True),
                  "majorant": largest.str(20, radius=True), "tail": tail,
                  "truncation_bound_log10": float((max(tail) / norm).log().mid() / arb(10).log().mid())}
        return (value, p), derivative, report


def wronskian(x, y):
    return x[0, 0] * y[1, 0] - y[0, 0] * x[1, 0]


def sizes(x):
    q, p = abs(x[0, 0]), abs(x[1, 0])
    return max(q.upper(), p.upper()), (q + p).upper()


def determinant_scale(x, y):
    (x_max, x_sum), (y_max, y_sum) = sizes(x), sizes(y)
    return x_max * y_sum + x_sum * y_max


def condition(x, y):
    return determinant_scale(x, y) / abs(wronskian(x, y))


def state_identity(nu, ell):
    return str(nu.real), str(nu.imag), ell


class StateKey(NamedTuple):
    real: str
    imag: str
    ell: int
    endpoint: str
    sign: int
    lip: object
    match: object
    prec: int
    settings: tuple

    @property
    def identity(self):
        return self[:3]


def circle_radius(frequency):
    return min(fmpq(abs(frequency.imag)) / 16, fmpq(3, 64))


class Mode:
    def __init__(self, slots, parents, ell, parity, settings, homogeneous_states, *, frequency, operators):
        self.slots = tuple(sorted(slots))
        self.ell = ell
        self.parity = parity
        self.settings = settings
        self.frequency = frequency
        self.key = ModeKey(self.slots, ell, parity)
        self.leaf_ells = tuple(parents[slot - 1]["l"] for slot in self.slots)
        self.degree = len(self.slots)
        self.operators = operators
        self.potential_over_f, self.potential = self._potentials()
        self.homogeneous_digits = settings["homogeneous_digits"]
        self.homogeneous_transport_order = settings["homogeneous_transport_order"]
        self.match = acb(MATCH_RADIUS)
        self.homogeneous_states = homogeneous_states if homogeneous_states is not None else {}

    def _potentials(self):
        key = ("potential", self.ell)
        if key not in self.operators:
            numerator, denominator = potential_over_f(self.ell)
            r = fmpq_poly([0, 1])
            self.operators[key] = (numerator, denominator), ((r - 1) * numerator, r * denominator)
        return self.operators[key]

    @cached_property
    def space(self):
        return coupling_space(self.slots, self.leaf_ells, self.ell)

    @cached_property
    def alpha_ids(self):
        return self.space.component_ids()

    def regular_profile(self, exponent, source, amplitude, order, *, previous=None):
        key = ("horizon equation", self.ell, ctx.prec)
        if key not in self.operators:
            self.operators[key] = horizon_equation(self.potential)
        return regular_profile(self.operators[key], exponent, source, amplitude, order, previous=previous)

    @property
    def nu(self):
        return self.frequency.to_acb()

    def system(self, tangent):
        key = ("radial system", self.ell, self.frequency, ctx.prec, tangent)
        if key in self.operators:
            return self.operators[key]
        nu = self.nu
        numerator, denominator = self.potential_over_f
        exact = [fmpq(0), fmpq(1)]

        def matrix(inverse_f, potential):
            lower = nu**2 * inverse_f + potential
            if tangent:
                return acb_mat([[0, inverse_f, 0, 0], [lower, 0, 0, 0],
                                [0, 0, 0, inverse_f], [2 * nu * inverse_f, 0, lower, 0]])
            return acb_mat([[0, inverse_f], [lower, 0]])

        residues = {(1, 1): matrix(1, 0)}
        for power, coefficient in principal_part(numerator, denominator, exact[0]).items():
            if coefficient:
                residues[0, power] = matrix(0, acb(coefficient))
        self.operators[key] = PoleSystem(matrix(1, 0), [acb(x) for x in exact], residues)
        return self.operators[key]

    def sides(self):
        return (1, -1) if self.frequency.imag == 0 else (None,)

    def _basis_state(self, endpoint, opposite=False, side=None, tangent=False):
        if endpoint == "horizon":
            sign = 1 if opposite else -1
            lip = None
            settings = (self.homogeneous_digits,)
        else:
            sign = -1 if opposite else 1
            signed_imag = sign * self.frequency.imag
            lip = sign * side if side is not None else (1 if signed_imag > 0 else -1)
            settings = (self.homogeneous_digits, self.homogeneous_transport_order)
        key = StateKey(*state_identity(self.frequency, self.ell), endpoint, sign, lip,
                       encode_acb(self.match), ctx.prec, settings)
        packet = self.homogeneous_states.get(key)
        if packet is None or tangent and packet[1] is None:
            exponent = sign * self.frequency
            kappa = exponent.to_acb()
            if endpoint == "horizon":
                started = monotonic()
                rstar = self.match + (self.match - 1).log()
                state, sensitivity, report = horizon_series(self.ell, exponent, 1 - 1 / self.match,
                    self.homogeneous_digits, tangent=tangent, rstar=rstar)
                phase = (kappa * rstar).exp()
                report["tail_bound"] = [(abs(phase) * bound).str(5, radius=True) for bound in report.pop("tail")]
                report["seconds"] = monotonic() - started
                reports = [report]
            else:
                started = monotonic()
                argument = lip * arb.pi() if self.frequency.imag == 0 and kappa.real < 0 else kappa.arg()
                angle = lip * 3 * arb.pi() / 4 - argument / 2
                point, rstar, state, sensitivity, report = jost_state(
                    self.ell, self.potential, kappa, acb(0, angle).exp(),
                    self.homogeneous_digits, tangent)
                phase = (kappa * rstar).exp()
                report.update(frequency_sign=sign, computed_lip=lip, seconds=monotonic() - started)
                reports = [report]
            values = [phase * y for y in state]
            if tangent:
                values.extend(sign * phase * (dy + rstar * y) for y, dy in zip(state, sensitivity))
            column = acb_mat([[value] for value in values])
            if endpoint == "infinity":
                staging = acb(MATCH_RADIUS, lip)
                system = self.system(tangent)
                column, report = transport(system, column, point, staging, self.homogeneous_transport_order, self.nu)
                reports.append(report)
                if staging != self.match:
                    column, report = transport(system, column, staging, self.match, self.homogeneous_transport_order, self.nu)
                    reports.append(report)
            field = tuple(encode_acb(column[j, 0]) for j in (0, 1))
            derivative = tuple(encode_acb(column[j, 0]) for j in (2, 3)) if tangent else None
            packet = field, derivative, reports
            self.homogeneous_states[key] = packet
        field, derivative, reports = packet
        y = acb_mat([[decode_acb(v)] for v in field])
        z = acb_mat([[decode_acb(v)] for v in derivative]) if tangent else None
        return y, z, reports

    def infinity_connection(self, boundary):
        h, _, hr = self._basis_state("horizon")
        incoming, _, ir = self._basis_state("infinity", True)
        out = wronskian(h, incoming) / (-2 * self.nu)
        if boundary == "qnm":
            return acb_mat([[out], [0]]), hr + ir, None
        outgoing, _, sr = self._basis_state("infinity")
        w = wronskian(h, outgoing)
        return acb_mat([[out], [w / (2 * self.nu)]]), hr + sr + ir, w

    def connection(self, need_horizon, side=None):
        h, _, hr = self._basis_state("horizon")
        o, _, sr = self._basis_state("infinity", side=side)
        w = wronskian(h, o)
        coefficients, reports = None, hr + sr
        if need_horizon:
            up, _, ur = self._basis_state("horizon", True)
            a = wronskian(o, up) / (2 * self.nu)
            coefficients = acb_mat([[a], [w / (2 * self.nu)]])
            reports += ur
        return w, coefficients, reports

    def _wronskian_sensitivity(self):
        h, dh, _ = self._basis_state("horizon", tangent=True)
        o, do, _ = self._basis_state("infinity", tangent=True)
        return wronskian(dh, o) + wronskian(h, do), h, dh, o, do

    def wronskian_derivative(self):
        derivative, _, _, _, _ = self._wronskian_sensitivity()
        return derivative, {"method": "differentiated_radial_solutions", "wronskian_derivative": record(derivative)}

    def resonant_amplification(self, need_horizon):
        derivative, h, dh, o, do = self._wronskian_sensitivity()
        (hmax, hsum), (omax, osum) = sizes(h), sizes(o)
        (dhmax, dhsum), (domax, dosum) = sizes(dh), sizes(do)
        numerator = max(hmax, dhmax) * osum + dhsum * omax + hmax * dosum + hsum * max(omax, domax)
        reach = numerator / abs(derivative)
        if need_horizon:
            up = self._basis_state("horizon", True)[0]
            reach += condition(o, up)
        return arb(1), _up(reach)

    def normalization_condition(self, boundary, reflected=True):
        h = self._basis_state("horizon")[0]
        if boundary == "qnm":
            return _up(condition(h, self._basis_state("infinity", True)[0]))
        out = self._basis_state("infinity")[0]
        denominator = abs(wronskian(h, out))
        relative = determinant_scale(h, out) / denominator
        if reflected:
            inc = self._basis_state("infinity", True)[0]
            reflected_error = (determinant_scale(h, inc) + abs(wronskian(h, inc)) * relative) / denominator
            relative = max(_up(relative), _up(reflected_error))
        return _up(relative)

    def amplification(self, need_horizon):
        h = self._basis_state("horizon")[0]
        o = self._basis_state("infinity", side=self.sides()[0])[0]
        k = condition(h, o)
        if not need_horizon:
            return arb(1), _up(k)
        up = self._basis_state("horizon", True)[0]
        a = abs(wronskian(o, up) / (2 * self.nu))
        alpha = abs(wronskian(h, o) / (2 * self.nu))
        kappa = determinant_scale(o, up) / abs(2 * self.nu)
        reach = max(arb(1), _up(alpha)) * (kappa + a * k)
        return max(arb(1), _up(2 * a * alpha)), max(_up(k), _up(reach))


class Hierarchy:
    def __init__(self,bank,parents,settings,plan,homogeneous_states,*,frequencies):
        self.bank=bank
        self.parents=parents
        self.settings=settings
        self.plan=plan
        self.modes={}
        self.operators={}
        self.frequencies=frequencies
        self.source_families={}
        self.homogeneous_states = homogeneous_states if homogeneous_states is not None else {}
        self.amplitudes={}
        self.in_amplitudes={}
        self.shears={}
        self.one_sided={}
        self.one_sided_shears={}
        self.delta_pieces={}
        self.profiles={}
        self.profile_packets={}
        self.source_maps={}
        self.local_source_keys = None
        self.equal={}
        self.class_records={}
        self.resonant=set()
        self.secular_inputs=set()
        self.degrees={}
        self.mode_errors={}

    def degree(self,key):
        return self.degrees.get(key,0)

    def add_mode(self,slots,ell,parity):
        key=ModeKey(tuple(slots),ell,parity)
        if key in self.modes:
            return self.modes[key]
        mode=Mode(slots,self.parents,ell,parity,self.plan.get(key,self.settings),
                  self.homogeneous_states,frequency=self.frequencies.get(tuple(sorted(slots))),operators=self.operators)
        self.modes[mode.key]=mode
        return mode

    def parent(self,slot):
        parent=self.parents[slot-1]
        mode=self.add_mode((slot,),parent["l"],parent["parity"])
        horizon_ingoing=phase_key(((slot,-1),))
        infinity_incoming=phase_key(((slot,-2),))
        bc = parent["boundary_condition"]
        connection,reports,wronskian=mode.infinity_connection(bc)
        outgoing_amplitude,incoming_amplitude=connection[0,0],connection[1,0]
        g_out = gamma_factor(parent["l"], parent["parity"], mode.frequency)
        g_in = gamma_factor(parent["l"], parent["parity"], -mode.frequency)
        reference=outgoing_amplitude if bc=="qnm" else incoming_amplitude
        if reference.contains(0):
            raise ZeroDivisionError("Parent "+bc+" has no bounded unit infinity normalization")
        if bc=="qnm":
            a_out, a_in, a_H, sigma = g_out, acb(0), g_out / reference, acb(1)
            infinity={():{():a_out}}
        else:
            a_in = g_in
            a_H = g_in / reference
            a_out = g_in * outgoing_amplitude / reference
            sigma = a_out / g_out
            infinity={():{():a_out}, infinity_incoming:{():a_in}}
        horizon={horizon_ingoing:{():a_H}}
        self.amplitudes[mode.key]={"horizon":horizon,"infinity":infinity}
        self.in_amplitudes[mode.key]={():a_in}
        self.shears[mode.key]={():sigma}
        self.mode_errors[mode.key] = {(): float(abs(sigma).upper()) * (10.0 ** (-mode.settings["homogeneous_digits"]))}
        result={"horizon_phase_amplitudes":phase_vector_records(horizon),
                "infinity_phase_amplitudes":phase_vector_records(infinity),
                "shear_amplitudes":vector_records({():sigma}),
                "homogeneous_transport":reports,
                "settings":{name:mode.settings[name] for name in MODE_SETTINGS if name in mode.settings}}
        if wronskian is not None:
            result["wronskian"] = record(wronskian)
        return mode.key,result

    def prepare_profile(self, key, order):
        if order is not None:
            self.profile(key, order)

    def shift_profile(self, key, delta_horizon):
        depth = self.profile_depth(key)
        if depth < 0 or not any(not v.is_zero() for v in delta_horizon.values()):
            return
        mode = self.modes[key]
        old_q, old_p = self.profile(key, depth)
        mode_dps = mode.settings.get("working_precision_digits", ctx.dps)
        with ctx.workdps(mode_dps):
            ctx.cap = max(ctx.cap, depth + 4)
            q_hom, p_hom = mode.regular_profile(-mode.frequency, None, acb(1), depth)
            zero = acb_series([], prec=depth + 4)
            q_values, p_values = {}, {}
            for alpha in mode.alpha_ids:
                shift = delta_horizon.get(alpha, acb(0))
                qv = old_q.components.get((alpha,), zero)
                pv = old_p.components.get((alpha,), zero)
                q_values[alpha] = qv + q_hom * shift if not shift.is_zero() else qv
                p_values[alpha] = pv + p_hom * shift if not shift.is_zero() else pv
            self.profiles[key] = depth, (AngularValue.vector(mode.space, q_values, variance="out"),
                                         AngularValue.vector(mode.space, p_values, variance="out"))
            self.profile_packets.pop(key, None)

    def profile_depth(self, key):
        return max(self.profiles.get(key, (-1,))[0], self.profile_packets.get(key, (-1,))[0])

    def receive_profile(self, key, packet):
        if packet[0] > self.profile_depth(key):
            self.profiles.pop(key, None)
            self.profile_packets[key] = packet

    def profile_packet(self, key, order):
        packet = self.profile_packets.get(key)
        if packet is None or packet[0] < order:
            q, p = self.profile(key, order)
            retained = self.profiles[key][0]
            q, p = q.components, p.components
            def coefficients(values, alpha):
                series = values.get((alpha,))
                return () if series is None else tuple(encode_acb(c) for c in series.coeffs()[:retained + 1])
            rows = tuple((alpha, coefficients(q, alpha), coefficients(p, alpha)) for (alpha,) in sorted(q.keys() | p.keys()))
            packet = retained, rows
            self.profile_packets[key] = packet
        return packet

    def release_profiles(self, keys):
        for key in keys:
            self.profiles.pop(key, None)
            self.profile_packets.pop(key, None)
            self.source_maps.pop(key, None)
            self.source_families.pop(key, None)

    def profile(self, key, order):
        mode = self.modes[key]
        ctx.cap = max(ctx.cap, order + 4)
        packet = self.profile_packets.get(key)
        if key not in self.profiles and packet is not None:
            retained, rows = packet
            width = retained + 4
            ctx.cap = max(ctx.cap, width)
            q, p = {}, {}
            for alpha, q_row, p_row in rows:
                if q_row:
                    q[alpha] = acb_series([decode_acb(c) for c in q_row], prec=width)
                if p_row:
                    p[alpha] = acb_series([decode_acb(c) for c in p_row], prec=width)
            self.profiles[key] = retained, (AngularValue.vector(mode.space, q, variance="out"),
                                            AngularValue.vector(mode.space, p, variance="out"))
        previous = self.profiles.get(key)
        if previous is None or previous[0] < order:
            if key in self.equal:
                solved, _ = self.equal[key]
                result = tuple(mapped_profile(profile, mode.space) for profile in self.profile(solved, order))
                order = self.profiles[solved][0]
            else:
                mode_dps = mode.settings.get("working_precision_digits", ctx.dps)
                with ctx.workdps(mode_dps):
                    source = {} if mode.degree == 1 or key in self.resonant else self.source(mode, order).components
                    horizon_key = phase_key((slot, -1) for slot in key.slots)
                    amplitudes = self.amplitudes[key]["horizon"][horizon_key]
                    q_values, p_values = {}, {}
                    zero = acb_series([], prec=order + 4)
                    for alpha in mode.alpha_ids:
                        prefix = None
                        if previous is not None:
                            retained, (old_q, old_p) = previous
                            prefix = retained, old_q.components.get((alpha,), zero), old_p.components.get((alpha,), zero)
                        q_values[alpha], p_values[alpha] = mode.regular_profile(
                            -mode.frequency, source.get((alpha,)), amplitudes.get(alpha, acb(0)), order, previous=prefix)
                    result = (AngularValue.vector(mode.space, q_values, variance="out"),
                              AngularValue.vector(mode.space, p_values, variance="out"))
            self.profiles[key] = order, result
            self.profile_packets.pop(key, None)
        return self.profiles[key][1]

    def source(self,mode,order):
        from numeric.family import Family
        family = self.source_families.pop(mode.key, None)
        if family is None:
            family=Family(self.bank,self.parents,mode.slots,mode.ell,mode.parity,self.frequencies)
            family.maps=self.source_maps.get(mode.key)
            if family.parities in self.class_records:
                family.classes=bound_classes(self.class_records[family.parities],family)
        secular = mode.key in self.secular_inputs
        shift = family.horizon_pole_order()
        source=family.source(lambda key: self.profile(key, order + shift), order+4, self.degree if secular else None)
        if family.classes is not None:
            self.remember_classes(family.parities, family.classes)
        if family.maps is not None and (self.local_source_keys is None or mode.key in self.local_source_keys):
            family.maps.decoded.clear()
            self.source_maps[mode.key] = family.maps
        return source

    def remember_classes(self, parities, classes):
        if parities not in self.class_records:
            self.class_records[parities] = bound_classes(classes, None)

def bound_classes(classes,family):
    bound=copy(classes)
    bound.family,bound.counts=family,None
    return bound


def mapped_profile(profile, space):
    return AngularValue.vector(space, {alpha: value for (alpha,), value in profile.components.items()}, variance="out")


def phase_vector_records(values):
    return [{"phase":[[slot,weight] for slot,weight in phase],
             "amplitudes":vector_records(amplitudes)}
            for phase,amplitudes in sorted(values.items())]
