from math import ceil, lgamma, log, log10, sqrt

from flint import acb, acb_mat, acb_series, arb, ctx, fmpq

from numeric.evaluate import decode_acb, encode_acb
from numeric.family import Family
from numeric.integrals import IntegralBank
from numeric.modes import MODE_SETTINGS, bound_classes, phase_vector_records, record, vector_records
from numeric.series import phase_key
from numeric.gaussian import GaussianRational, dyadic, gaussian_rational
from numeric.transport import STEP_FRACTION

K_ALLOWANCE = 2


def horizon_profiles(hierarchy, mode, family, bank, opposite, width, factors, top, *, children):
    threads = ctx.threads
    ctx.threads = 1
    try:
        s = acb_series([0, 1], prec=width)
        r = 1 + s
        common = r**(-3 * (mode.degree + 1))
        if not opposite:
            common *= (r * (-2 * mode.frequency).to_acb()).exp()
        exponent = mode.frequency if opposite else -mode.frequency
        order = width - 4
        child = mode.regular_profile(exponent, None, acb(1), order, previous=children.get(opposite))
        children[opposite] = order, *child
        daughter = _unified_factors(mode.frequency, exponent, child[0], s, r)
        products, pole_weights, profiles = {}, {}, []
        zero = acb_series([], prec=width)
        for component in bank.masters:
            names = component.names
            binding = tuple(names[k] for k in bank.parameters[component.block])
            instance = component.block, component.local, binding, component.channels
            if instance not in products:
                state = bank.blocks[component.block][component.local]
                if top is not None and sum(hierarchy.degree(key) for key, _ in component.channels) < top:
                    products[instance] = zero, 0
                else:
                    value, shift = common, 0
                    channels = iter(component.channels)
                    for field, kind in state:
                        if field == "d":
                            factor, power = daughter[kind]
                        else:
                            key, alpha = next(channels)
                            address = key, alpha
                            if address not in factors:
                                _, _, _, nu, _ = family.field(bank.record, field, names)
                                ctx.threads = threads
                                try:
                                    q, _ = hierarchy.profile(key, width - 4)
                                finally:
                                    ctx.threads = 1
                                factors[address] = _unified_factors(nu, -nu, q.components.get((alpha,), zero), s, r)
                            factor, power = factors[address][kind]
                        value = value * factor
                        shift += power
                    products[instance] = value, shift
            value, shift = products[instance]
            pole = bank.pole_position(component)
            if pole == 1:
                shift -= 1
            else:
                if pole not in pole_weights:
                    pole_weights[pole] = 1 / (1 - pole.to_acb() + s)
                value = value * pole_weights[pole]
            profiles.append((value, shift))
        return profiles
    finally:
        ctx.threads = threads


def _unified_factors(nu, exponent, q, s, r):
    regular = q.derivative() + (exponent.to_acb() - 3 / r) * q
    residue = nu + exponent
    v = (regular, 0) if residue.is_zero else (s * regular + residue.to_acb() * q, -1)
    return {"u": (q, 0), "v": v}


def _watson_weights(first, last, exponent, start, opposite):
    log_start = start.log()
    if opposite and first <= 0:
        residue = -start if first == -1 else acb(1)
        gamma_prime = acb_series([1, 1], prec=2).gamma()[1]
        finite = residue * (int(first == -1) + gamma_prime - log_start)
    else:
        z = exponent + first
        if z.real < fmpq(1, 2):
            nearest = z.real + fmpq(1, 2)
            m = int(nearest.p) // int(nearest.q)
            remainder = z - m
            if remainder.is_zero:
                raise ZeroDivisionError(f"the ordinary Watson horizon integral has an exact Gamma pole at z={m}")
            sine = (acb.pi() * remainder.to_acb()).sin()
            gamma = (-1 if m % 2 else 1) * acb.pi() / (sine * (1 - z).to_acb().gamma())
        else:
            gamma = z.to_acb().gamma()
        residue, finite = acb(0), gamma * (-z.to_acb() * log_start).exp()
    weights = {}
    for integer in range(first, last + 1):
        weights[integer] = finite
        z = (exponent + integer).to_acb()
        finite, residue = (z * finite + residue) / start, z * residue / start
    return weights


def watson(profiles, mode, start, count, opposite):
    exponent = GaussianRational() if opposite else -2 * mode.frequency
    shifts = [shift for _, shift in profiles]
    weights = _watson_weights(min(shifts) + 1, max(shifts) + count, exponent, start, opposite)
    seed, residues = [], []
    for profile, shift in profiles:
        finite = sum((c * weights[shift + 1 + n] for n, c in enumerate(profile.coeffs()[:count])), acb(0))
        seed.append(encode_acb(finite))
        if opposite:
            constant = profile[-shift - 1] if shift < 0 else acb(0)
            linear = -profile[0] if shift == -2 else acb(0)
            residues.append((encode_acb(constant), encode_acb(linear)))
    return seed, residues if opposite else None


def watson_capacity(digits, degree, frequency, opposite):
    pole_order = 5 * (degree + 1) + 1
    target = digits * log(10)
    k = max(pole_order, ceil(target))
    log_factorial = lgamma(pole_order)
    while lgamma(k) - log_factorial - (k - pole_order) * log(k) > -target:
        k += 1
    twice_real = 2 * frequency.real
    offset = max(int(opposite), -(-int(twice_real.p) // int(twice_real.q)))
    return k + offset


class WatsonEnvelope:
    def __init__(self, profiles, exponent, opposite, capacity):
        self.exponent, self.opposite = exponent, opposite
        beta = exponent.real + min(1 + shift for _, shift in profiles)
        self.window_offset = -(int(beta.p) // int(beta.q))
        self.minimum = max(1, 1 + int(-beta.p) // int(beta.q))
        self.first = self.minimum
        self.capacity = -1
        self.has_leading = bytearray(len(profiles))
        self.leading_magnitudes, self.leading, self.omitted = {}, [], {}
        self.extend(profiles, capacity)

    def extend(self, profiles, capacity):
        begin = self.capacity + 1
        new_leading = False
        magnitudes = {}
        for row, (profile, shift) in enumerate(profiles):
            power = 1 + shift
            if power not in magnitudes:
                magnitudes[power] = [arb(0)] * (capacity + 1 - begin)
            envelope = magnitudes[power]
            for n in range(begin, min(capacity + 1, profile.length())):
                coefficient = profile[n]
                if coefficient == 0:
                    continue
                magnitude = abs(coefficient)
                envelope[n - begin] = max(envelope[n - begin], magnitude.upper())
                if not self.has_leading[row]:
                    self.has_leading[row] = 1
                    index = n + power
                    leading = self.leading_magnitudes
                    leading[index] = max(leading.get(index, arb(0)), magnitude.lower())
                    self.first = max(self.first, n + 1)
                    new_leading = True

        if new_leading:
            leading = self.leading_magnitudes
            weights = _watson_weights(min(magnitudes), max(leading), self.exponent, acb(1), self.opposite)
            self.leading = [(index, value, weights[index],
                             (int(index == 0) - int(index == -1)) if self.opposite else 0)
                            for index, value in leading.items()]
        first_new = max(begin, self.minimum)
        for power, coefficients in magnitudes.items():
            b = self.exponent.real + power
            gamma = arb(first_new + b).gamma()
            terms = self.omitted.setdefault(power, [])
            for n in range(first_new, capacity + 1):
                terms.append((coefficients[n - begin] * gamma).upper())
                gamma *= n + b
        self.capacity = capacity
        return new_leading

    def last(self, start):
        return max(self.first, start + self.window_offset)

    def select(self, start, tolerance):
        k = arb(start)
        phase_scale = k ** arb(-self.exponent.real)
        log_k = k.log()
        scale = max(((value * abs(weight - residue * log_k) * k**(-index)).lower()
                     for index, value, weight, residue in self.leading), default=arb(0))
        scale = (phase_scale * scale).lower()
        normalization = scale if scale > 0 else arb(1)
        common = phase_scale * k**(-self.first) / normalization
        envelopes = [(k**(-power), terms) for power, terms in self.omitted.items()]
        last = min(self.capacity, self.last(start))
        chosen = least = None
        for n in range(self.first, last + 1):
            magnitude = max((factor * terms[n - self.minimum]).upper() for factor, terms in envelopes)
            error = (magnitude * common).upper()
            if chosen is None and error <= tolerance:
                chosen = n, error
            if least is None or error < least[1]:
                least = n, error
            common /= k
        if chosen is not None:
            count, error = chosen
            return {"terms": count, "leading_size_lower_bound": str(scale),
                    "normalization": "relative" if scale > 0 else "absolute",
                    "first_omitted_estimate": str(error), "least_examined_index": least[0],
                    "least_examined_estimate": str(least[1]), "last_examined_index": last,
                    "regular_profile_order_requested": self.capacity + 1}
        return None


def watson_seeds(hierarchy, mode, family, bank, opposite_needed, top):
    digits = mode.settings["budget_digits"]
    tolerance = arb(10)**(-digits)
    capacity = watson_capacity(digits, mode.degree, mode.frequency, opposite_needed)
    increment = ceil(sqrt(2 * capacity))
    opposite_flags = (False, True) if opposite_needed else (False,)
    start = mode.settings["laplace_minimum_start"]
    children, envelopes = {}, []
    while True:
        width = capacity + 5
        ctx.cap = max(ctx.cap, width)
        factors = {}
        rows = [horizon_profiles(hierarchy, mode, family, bank, opposite, width, factors, top, children=children)
                for opposite in opposite_flags]
        if envelopes:
            new_leading = [overlap.extend(profiles, capacity) for overlap, profiles in zip(envelopes, rows)]
            if any(new_leading):
                start = mode.settings["laplace_minimum_start"]
        else:
            envelopes = [WatsonEnvelope(profiles, GaussianRational() if opposite else -2 * mode.frequency,
                                        opposite, capacity) for opposite, profiles in zip(opposite_flags, rows)]
        del factors
        while True:
            choices = [overlap.select(start, tolerance) for overlap in envelopes]
            if all(choice is not None for choice in choices):
                seeds, residues, reports = [], None, {}
                for opposite, profiles, choice in zip(opposite_flags, rows, choices):
                    seed, residues = watson(profiles, mode, acb(start), choice["terms"], opposite)
                    seeds.append(seed)
                    reports["psi_up" if opposite else "psi_H"] = choice
                return start, seeds, residues, reports
            if any(choice is None and overlap.last(start) <= capacity
                   for choice, overlap in zip(choices, envelopes)):
                start += 1
            else:
                capacity = max(capacity + increment, max(overlap.last(start) for overlap in envelopes))
                increment *= 2
                del rows
                break


def circle_points(digits, pole_radius_lower, radius, max_step):
    rho = radius.real.upper()
    decades = digits + K_ALLOWANCE
    alias = decades * arb(10).log() / (pole_radius_lower / rho).log()
    pi = arb.pi()
    chord = pi / (arb(STEP_FRACTION) / 2).asin()
    arc = 2 * pi * rho / max_step
    minimum = max(alias.lower(), chord.upper(), arc.upper())
    count = int(minimum.ceil().unique_fmpz())
    count += count % 2
    if alias.upper() > count:
        ratio = dyadic(pole_radius_lower) / dyadic(rho)
        threshold = 10**decades
        while ratio**count < threshold:
            count += 2
    return count


def circle(radius, count):
    angle_step = acb(0, 2 * arb.pi() / count)
    log_radius = radius.log()
    angles = [angle_step * j for j in range(count)]
    return [radius * angle.exp() for angle in angles], [log_radius + angle for angle in angles]


def require_h5(wronskian, key):
    if wronskian.contains(0):
        raise ZeroDivisionError(f"The Wronskian {wronskian} for mode {key} contains zero")


NEAR = fmpq(1, 100)


def _real_point(value):
    return dyadic(acb(value).real.mid())


def k_path(poles, start, target, max_step, side):
    poles = tuple(set(poles))
    start, target = _real_point(start), _real_point(target)
    groups = {}
    for pole in poles:
        if target < pole.real < start:
            groups.setdefault(pole.real, []).append(pole.imag)
    detours = []
    for centre, imaginary in sorted(groups.items(), reverse=True):
        signs = {1 if y > 0 else -1 for y in imaginary if y}
        if 0 in imaginary:
            own = side
        elif len(signs) == 1:
            own, = signs
        else:
            continue
        clear2 = min([(centre - target)**2, (start - centre)**2] +
                     [(p.real - centre)**2 + p.imag**2 for p in poles if p.real != centre] +
                     [y*y for y in imaginary if own*y < 0])
        if 0 in imaginary or 4 * min(y*y for y in imaginary) < NEAR**2 * clear2:
            half_width = dyadic(arb(clear2).sqrt().lower()) / 2
            detours.append((centre, half_width, own))
    corners = []
    for i, (centre, width, own) in enumerate(detours):
        if i:
            width = min(width, (detours[i - 1][0] - centre) / 2)
        if i + 1 < len(detours):
            width = min(width, (centre - detours[i + 1][0]) / 2)
        corners.extend((GaussianRational(centre + width), GaussianRational(centre, -own * width),
                        GaussianRational(centre - width)))

    point = GaussianRational(start)
    path = [point.to_acb()]
    largest = gaussian_rational(str(max_step)).real
    for corner in (*corners, GaussianRational(target)):
        delta = corner - point
        remaining = max(abs(delta.real), abs(delta.imag))
        if not remaining:
            continue
        direction = delta / remaining
        while remaining:
            distance2 = min((point - pole).norm for pole in poles)
            step2 = min(largest**2, STEP_FRACTION**2 * distance2) / direction.norm
            if remaining**2 <= step2:
                point, remaining = corner, 0
            else:
                advance = dyadic(arb(step2).sqrt().lower())
                point += direction * advance
                remaining -= advance
            path.append(point.to_acb())
    return path


def k_order(digits, segments):
    rate = -log10(int(STEP_FRACTION.p) / int(STEP_FRACTION.q))
    return max(6, ceil((digits + K_ALLOWANCE + log10(segments)) / rate) - 1)


def configured_radius(configured):
    requested = arb(configured)
    if not requested.is_finite() or requested.lower() <= 0:
        raise ValueError("contour_radius must be positive and finite to define the circle and its logarithm")
    return requested.lower()


def contour_radius(bank, configured):
    requested = configured_radius(configured)
    nonzero = [pole for pole in bank.pole_values if not pole.is_zero]
    nearest = arb(min(pole.norm for pole in nonzero)).sqrt().lower()
    selected = min(requested, (nearest / 4).lower())
    return acb(selected), nearest, {"configured": str(requested), "selected": str(selected),
                                    "nearest_nonzero_k_pole_radius_lower_bound": str(nearest),
                                    "exact_nonzero_k_pole_count": len(nonzero)}


def integral_bank(hierarchy, mode, sources):
    family = Family(hierarchy.bank, hierarchy.parents, mode.slots, mode.ell, mode.parity, hierarchy.frequencies)
    if family.parities in hierarchy.class_records:
        family.classes = bound_classes(hierarchy.class_records[family.parities], family)
    bank = IntegralBank(family, sources=sources)
    return bank


def _error_float(value):
    up = value.upper()
    return float(up) if up > 0 else 0.0


def _dft_mag(samples, freq):
    count = len(samples)
    step = acb(0, -2 * arb.pi() * freq / count).exp()
    weight, total = acb(1), acb(0)
    for value in samples:
        total += value * weight
        weight *= step
    return abs(total / count).upper()


def _circle_abs_errors(samples, mean):
    count = len(samples)
    half = count // 2
    s_max = max((abs(v).upper() for v in samples), default=arb(0))
    ball_abs = _error_float(max(mean.real.rad(), mean.imag.rad()))
    if not (s_max > 0) or half < 4:
        return ball_abs, 0.0, 0.0, 0.0, _error_float(s_max)
    h0 = _dft_mag(samples, half)
    h1 = max(_dft_mag(samples, half - 1), _dft_mag(samples, -(half - 1)))
    h2 = max(_dft_mag(samples, half - 2), _dft_mag(samples, -(half - 2)))
    h3 = max(_dft_mag(samples, half - 3), _dft_mag(samples, -(half - 3)))
    nyq_hi = max(h0, h1)
    nyq_prev = max(h2, h3)
    nyq_abs = _error_float(nyq_hi)
    if nyq_prev > 0 and nyq_hi < arb("0.4") * nyq_prev:
        q2 = _error_float(nyq_hi / nyq_prev)
        alias_abs = nyq_abs * (q2 ** (half / 2.0))
        circle_abs = alias_abs
    else:
        alias_abs = _error_float((nyq_hi * nyq_hi) / s_max)
        circle_abs = nyq_abs
    return ball_abs, circle_abs, alias_abs, nyq_abs, _error_float(s_max)


def stage_d_margin(degree):
    return 10 * (degree - 1) + 4 if degree >= 2 else 0


def solve(hierarchy, mode, need_horizon, own_source=False):
    settings = mode.settings
    resonant = mode.key in hierarchy.resonant
    divisor = resonance = None

    def run_stage_c():
        bank = integral_bank(hierarchy, mode, sources=own_source)
        family = bank.family
        top = family.source_degree(hierarchy.degree, bank.classes) if mode.key in hierarchy.secular_inputs else None
        start_val, seeds_val, residues_val, overlaps_val = watson_seeds(
            hierarchy, mode, family, bank, need_horizon and not resonant, top)
        settings.update(laplace_start=start_val, watson_order=max(row["terms"] for row in overlaps_val.values()),
                        watson_overlaps=overlaps_val)
        radius_val, pole_lo, contour_val = contour_radius(bank, settings["contour_radius"])
        count_val = circle_points(settings["circle_digits"], pole_lo, radius_val, settings["k_max_step"])
        settings["contour_points"] = count_val
        points_val, logs_val = circle(radius_val, count_val)
        eval_report = bank.evaluate(points_val, len(seeds_val) - 1)
        vval_d, sw_d = bank.engine.prepare_factors(ctx.threads)
        return (bank, family, top, start_val, seeds_val, residues_val, overlaps_val,
                radius_val, pole_lo, contour_val, count_val, logs_val, eval_report, vval_d, sw_d)

    (bank, family, top, start, seeds, residues, overlaps,
     radius, pole_radius_lower, contour, count, logs, evaluation, vval_digits, sw_digits) = run_stage_c()
    margin = stage_d_margin(len(mode.slots))
    required_stage_c = settings["budget_digits"] + margin - 4
    if min(vval_digits, sw_digits) < required_stage_c:
        deficit = max(10, ceil(required_stage_c - min(vval_digits, sw_digits)) + 10)
        ctx.dps = settings["working_precision_digits"] + deficit
        settings["working_precision_digits"] = ctx.dps
        (bank, family, top, start, seeds, residues, overlaps,
         radius, pole_radius_lower, contour, count, logs, evaluation, vval_digits, sw_digits) = run_stage_c()

    power = (top or 0) + int(resonant)
    if resonant:
        derivative, resonance = mode.wronskian_derivative()
        divisor = -power * derivative
    start = acb(start)
    if bank.classes is not None:
        hierarchy.remember_classes(family.parities, bank.classes)
    sides = mode.sides()
    first = mode.connection(need_horizon, sides[0])
    if not resonant:
        require_h5(first[0], mode.key)
    connections = [first]
    if len(sides) == 2:
        w, coefficients, reports = first
        conjugate = (acb_mat([[coefficients[i, 0].conjugate()] for i in range(2)])
                     if coefficients is not None else None)
        connections.append((w.conjugate(), conjugate, reports))
    approaches = []
    for side in sides:
        lip = side if side is not None else 1 if mode.frequency.imag > 0 else -1
        path = k_path(bank.pole_values, start, radius, settings["k_max_step"], lip)
        approaches.append([encode_acb(k) for k in path[:-1]])
    digits = settings["budget_digits"]
    order_cap = k_order(digits, max(map(len, approaches)) + 2 * count - 1)
    tolerance = encode_acb(arb(10) ** -(digits + K_ALLOWANCE))
    vval_loss = max(0.0, ctx.dps - vval_digits)
    if need_horizon:
        trans_dps = min(ctx.dps, max(37, digits + margin + 24, ctx.dps - max(0, int(vval_loss) - 2)))
    else:
        trans_dps = min(ctx.dps, max(37, digits + margin))
    trans_bits = 128 if trans_dps <= 37 else int(ceil(trans_dps * 3.3219280948873626)) + 2
    settings["transport_precision_digits"] = trans_dps
    inverse_turn = 1 / (acb(0, 2) * acb.pi())
    turn_weights = [encode_acb(first_log * inverse_turn) for first_log in logs]
    samples, segment_orders, order_cap, taylor_err_enc = bank.engine.transport_actions(
        seeds, residues, approaches, turn_weights, order_cap, tolerance, ctx.threads, trans_bits)
    taylor_rel = _error_float(decode_acb((taylor_err_enc, (0, 0, 0, 0))).real)
    watson_rel = max((_error_float(arb(row["first_omitted_estimate"])) for row in overlaps.values()), default=0.0)
    n_even = sum(1 for slot in mode.slots if hierarchy.parents[slot - 1]["parity"] == "E")
    closs = settings.get("contour_cancellation_digits", 0)
    order_amp = 2 * max(0, len(mode.slots) - 2) + n_even
    trunc_amp_wat = 10.0 ** (closs + order_amp)
    trunc_amp_tay = 10.0 ** (closs + order_amp)
    solutions = [_solve_side(mode, need_horizon, connection, columns, divisor, orders, order_cap,
                             watson_rel, taylor_rel, trunc_amp_wat, trunc_amp_tay, vval_digits, sw_digits)
                 for connection, columns, orders in zip(connections, samples, segment_orders)]
    common = {"coefficient_evaluation": evaluation, "contour": contour,
              "symbolic_masters": bank.symbolic_masters, "instantiated_masters": len(bank.masters),
              "settings": {name: settings[name] for name in MODE_SETTINGS if name in settings}}
    common["settings"]["transport_order_cap"] = order_cap
    if len(solutions) == 1:
        (amplitudes, result, mode_err), = solutions
        common["settings"]["transport_order"] = result["transport"][0]["order"]
    else:
        (upper, upper_record, upper_err), (lower, lower_record, lower_err) = solutions
        mode_err = {alpha: max(upper_err.get(alpha, 0.0), lower_err.get(alpha, 0.0))
                    for alpha in upper_err.keys() | lower_err.keys()}
        amplitudes = {end: {phase: {alpha: (value + lower[end][phase][alpha]) / 2 for alpha, value in vector.items()}
                            for phase, vector in phase_map.items()} for end, phase_map in upper.items()}
        hierarchy.one_sided[mode.key] = {"upper": upper, "lower": lower}
        ue, le = upper_record["error_estimates"], lower_record["error_estimates"]
        merged_errors = {k: (min(ue[k], le[k]) if k.endswith("_digits") else max(ue[k], le[k])) for k in ue}
        result = {"infinity_amplitudes": vector_records(amplitudes["infinity"][()]), "prescription": "lateral_mean",
                  "sides": {"upper": upper_record, "lower": lower_record},
                  "error_estimates": merged_errors}
        common["settings"]["transport_order_by_side"] = {name: row["transport"][0]["order"]
                                                          for name, row in result["sides"].items()}
        if need_horizon:
            result["horizon_phase_amplitudes"] = phase_vector_records(amplitudes["horizon"])
    hierarchy.amplitudes[mode.key] = amplitudes
    hierarchy.mode_errors[mode.key] = mode_err
    delta_pieces = family.delta_pieces
    if delta_pieces is None:
        delta_pieces = family.completion.top_delta_pieces()
        family._completion = None
        family._records.pop("stage", None)
    hierarchy.delta_pieces[mode.key] = delta_pieces
    if own_source:
        family.classes = bank.classes
        hierarchy.source_families[mode.key] = family
    if power:
        hierarchy.degrees[mode.key] = power
        result["secular_power"] = power
    if resonant:
        result["resonance"] = resonance
    return {**result, **common}


def _solve_side(mode, need_horizon, connection, columns, divisor, orders, order_cap,
                watson_rel, taylor_rel, trunc_amp_wat, trunc_amp_tay, vval_digits, sw_digits):
    wronskian, coefficients, homogeneous = connection
    denom = wronskian if divisor is None else divisor
    denom_mag = _error_float(abs(denom).lower()) or _error_float(abs(denom).upper())
    count, integrals = len(columns[0]), []
    col0_stats = {}
    for col_idx, samples in enumerate(columns):
        components = {}
        for j, alpha in enumerate(mode.alpha_ids):
            decoded = [decode_acb(row[j]) for row in samples]
            mean = sum(decoded, acb(0)) / count
            components[alpha] = mean
            if col_idx == 0:
                col0_stats[alpha] = _circle_abs_errors(decoded, mean)
        integrals.append(components)
    infinity = {alpha: value / denom for alpha, value in integrals[0].items()}
    homog_rel = 10.0 ** (-mode.settings["homogeneous_digits"])
    trunc_rel = max(watson_rel * trunc_amp_wat, taylor_rel * trunc_amp_tay, homog_rel)
    alpha_errors = {}
    ball_abs_max = circle_abs_max = alias_abs_max = nyq_abs_max = s_abs_max = 0.0
    for alpha, inf_val in infinity.items():
        b_abs, c_abs, a_abs, n_abs, s_max = col0_stats[alpha]
        ball_abs_max = max(ball_abs_max, b_abs)
        circle_abs_max = max(circle_abs_max, c_abs)
        alias_abs_max = max(alias_abs_max, a_abs)
        nyq_abs_max = max(nyq_abs_max, n_abs)
        s_abs_max = max(s_abs_max, s_max)
        inf_ball = _error_float(max(inf_val.real.rad(), inf_val.imag.rad()))
        inf_mag = _error_float(abs(inf_val).upper())
        c_inf = c_abs / denom_mag if denom_mag > 0 else 0.0
        alpha_errors[alpha] = max(inf_ball, c_inf, trunc_rel * inf_mag)
    vec_scale = max((_error_float(abs(v).upper()) for v in integrals[0].values()), default=0.0)
    if vec_scale > 0:
        ball_rel = ball_abs_max / vec_scale
        circle_rel = circle_abs_max / vec_scale
        alias_rel = alias_abs_max / vec_scale
        nyq_rel = nyq_abs_max / vec_scale
        cancel_max = max(1.0, s_abs_max / vec_scale)
    else:
        ball_rel = circle_rel = alias_rel = nyq_rel = 0.0
        cancel_max = 1.0
    total_rel = max(ball_rel, circle_rel, trunc_rel)
    est_valid = round(-log10(total_rel), 1) if total_rel > 0 else float(mode.settings["transport_precision_digits"])
    errors = {
        "ball_relative": ball_rel,
        "watson_omitted": watson_rel,
        "taylor_relative": taylor_rel,
        "circle_aliasing": alias_rel,
        "circle_nyquist": nyq_rel,
        "circle_cancellation": cancel_max,
        "vval_digits": round(vval_digits, 1),
        "source_weights_digits": round(sw_digits, 1),
        "estimated_valid_digits": est_valid,
    }
    reports = [{"segments": len(orders), "approach_segments": len(orders) - (2 * count - 1),
                "order": max(orders), "order_cap": order_cap, "segment_orders": orders}]
    amplitudes = {"infinity": {(): infinity}}
    result = {"infinity_amplitudes": vector_records(infinity), "wronskian": record(wronskian),
              "physical_overlaps": vector_records(integrals[0]), "transport": reports,
              "homogeneous_transport": homogeneous, "error_estimates": errors}
    if need_horizon:
        horizon = {alpha: coefficients[0, 0] * value for alpha, value in infinity.items()}
        if divisor is None:
            horizon = {alpha: value + integrals[1][alpha] / (2 * mode.nu) for alpha, value in horizon.items()}
            result["opposite_physical_overlaps"] = vector_records(integrals[1])
        amplitudes["horizon"] = {phase_key((slot, -1) for slot in mode.slots): horizon}
        result["horizon_phase_amplitudes"] = phase_vector_records(amplitudes["horizon"])
    return amplitudes, result, alpha_errors
