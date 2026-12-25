from operator import index
from typing import NamedTuple

from flint import acb, acb_series, arb, fmpq_poly



def phase_key(entries):
    weights = {}
    for slot, weight in entries:
        slot = index(slot)
        if slot < 1:
            raise ValueError("Phase slots are positive global parent indices")
        weights[slot] = weights.get(slot, 0) + index(weight)
    return tuple((slot, weight) for slot, weight in sorted(weights.items()) if weight)


def horizon_equation(potential):
    num, den = potential
    r = fmpq_poly([0, 1])
    return tuple([acb(c) for c in poly(r + 1).coeffs()] for poly in (num, den // r**3))


def regular_profile(equation, exponent, source, amplitude, order, *, previous=None):
    numerator, denominator = equation
    width = order + 4
    r = acb_series([1, 1], prec=width)
    forcing = acb_series([], prec=width)
    if source is not None:
        forcing = (r**3 * acb_series(denominator, prec=width)
                   * acb_series([0, *source.coeffs()[1:]], prec=width))
    kappa = exponent.to_acb()
    coefficients, kinetic, old_momentum = [amplitude], [acb(0)], []
    if previous is not None:
        retained, old_q, old_p = previous
        coefficients = [old_q[n] for n in range(retained + 1)]
        old_momentum = [old_p[n] for n in range(retained + 1)]
        kinetic = []
        for n in range(max(0, retained + 2 - len(denominator)), retained + 1):
            value = n * (n + 2 * exponent).to_acb() * coefficients[n]
            if n >= 1:
                value += (n - 1) * (n - 2 + 4 * kappa) * coefficients[n - 1]
            if n >= 2:
                value += 2 * kappa * (n - 2) * coefficients[n - 2]
            kinetic.append(value)
    for n in range(len(coefficients), order + 1):
        rhs = forcing[n]
        for j in range(1, min(n + 1, len(numerator))):
            rhs += numerator[j] * coefficients[n - j]
        for j in range(1, min(n + 1, len(denominator))):
            rhs -= denominator[j] * kinetic[-j]
        kinetic.append(rhs / denominator[0])
        rhs = kinetic[-1] - (n - 1) * (n - 2 + 4 * kappa) * coefficients[n - 1]
        if n >= 2:
            rhs -= 2 * kappa * (n - 2) * coefficients[n - 2]
        pivot = n + 2 * exponent
        if pivot.is_zero:
            raise ZeroDivisionError(f"the regular horizon Frobenius solution has an exact pole at n={n}, κ={exponent}")
        coefficients.append(rhs / (n * pivot.to_acb()))
    q = acb_series(coefficients, prec=width)
    first = len(old_momentum)
    tail_width = width - first
    q_tail = acb_series(coefficients[first:], prec=tail_width) if first else q
    slope = acb_series([n * coefficients[n] for n in range(first, order + 1)], prec=tail_width)
    if first:
        slope -= old_momentum[-1] - kappa * coefficients[first - 1]
    p_tail = kappa * q_tail + slope / r
    p = acb_series(old_momentum + p_tail.coeffs(), prec=width) if first else p_tail
    return q, p


class _JostTerm(NamedTuple):
    q: acb
    p: acb
    residual: tuple
    omitted_p: tuple

    def bounds(self, weights, scale, radial_power, inverse_radius):
        integral = scale * sum(c * w for c, w in zip(self.residual, weights))
        momentum_tail = radial_power * (self.omitted_p[0] + inverse_radius * self.omitted_p[1])
        return integral, momentum_tail


def _jost_terms(potential, kappa, tangent):
    num, den = potential
    shift = den.degree() - num.degree() - 2
    v = fmpq_poly([0] * shift + list(reversed(num.coeffs())))
    d = fmpq_poly(list(reversed(den.coeffs())))
    z = fmpq_poly([0, 1])
    f = 1 - z
    quadratic = z**2 * f**2 * d
    linear = z**2 * f * (1 - 2 * z) * d
    frequency = -2 * z * f * d
    constant = -z**2 * v
    weights = [tuple(acb(poly[j] / d[0]) for poly in (quadratic, linear, frequency, constant))
               for j in range(2, quadratic.degree() + 1)]
    residual = [acb(0)] * len(weights)
    a, previous, older = acb(1), acb(0), acb(0)
    if tangent:
        dresidual = [acb(0)] * len(weights)
        da = dprevious = dolder = acb(0)
    m = 0

    def term(value, before, last_but_one, defect, extra=0):
        p = kappa * value - (m - 1) * before + (m - 2) * last_but_one + extra
        omitted = (abs((m - 1) * before - m * value).upper(), abs(m * value).upper())
        return _JostTerm(value, p, tuple(abs(c).upper() for c in defect), omitted)

    while True:
        residual = residual[1:] + [acb(0)]
        if tangent:
            dresidual = dresidual[1:] + [acb(0)]
        for j, (square, slope, dk, offset) in enumerate(weights):
            coefficient = (square * m + slope + kappa * dk) * m + offset
            residual[j] += coefficient * a
            if tangent:
                dresidual[j] += coefficient * da + dk * m * a
        derivative = term(da, dprevious, dolder, dresidual, a) if tangent else None
        yield term(a, previous, older, residual), derivative
        m += 1
        pivot = 2 * kappa * m
        a, previous, older = residual[0] / pivot, a, previous
        if tangent:
            da, dprevious, dolder = (dresidual[0] - 2 * m * a) / pivot, da, dprevious


def jost_state(ell, potential, kappa, direction, digits, tangent=False):
    magnitude = abs(kappa)
    inverse_frequency = 1 / magnitude.lower()
    frequency_upper = magnitude.upper()
    epsilon = arb(10)**(-digits) / 2
    tolerance = epsilon / (1 + epsilon)
    residual_width = 3
    stream = _jost_terms(potential, kappa, tangent)
    terms = []
    if tangent:
        b = (5 * arb.pi() / 12).cos()
        damping = 1 / (arb(1).exp() * b)
        kernel_derivative = (1 + damping / 2) * inverse_frequency**2
        exponential_derivative = damping * inverse_frequency

    def at_radius(radius):
        point = acb(radius) * direction
        rstar = point + (point - 1).log()
        z, u = 1 / point, 1 / arb(radius)
        psi = (ell * (ell + 1) + 3 * u / 2) * u
        growth = (psi * inverse_frequency).exp()
        residual_weights = [u**j for j in range(residual_width)]
        integral_factor = 1 / (1 - u)
        last_order = int((2 * frequency_upper * radius).upper().ceil().unique_fmpz()) + residual_width + 1
        q = p = dq = dp = acb(0)
        power, omitted_power = acb(1), u
        for order in range(last_order + 1):
            if order == len(terms):
                terms.append(next(stream))
            field, derivative = terms[order]
            q += field.q * power
            p += field.p * power
            if tangent:
                dq += derivative.q * power
                dp += derivative.p * power
            power *= z
            radial_power = omitted_power
            omitted_power *= u
            if order < 2:
                continue
            scale = radial_power * integral_factor / (order + 1)

            integral, momentum_tail = field.bounds(residual_weights, scale, radial_power, u)
            value_error = integral * inverse_frequency * growth
            slope_error = integral + psi * value_error
            momentum_error = frequency_upper * value_error + slope_error + momentum_tail
            error = max(value_error.upper(), momentum_error.upper())
            norm = max(abs(q).lower(), abs(p).lower())
            if not error <= tolerance * norm:
                continue
            tangent_report = {}
            if tangent:
                dintegral, dmomentum_tail = derivative.bounds(residual_weights, scale, radial_power, u)
                dvalue_error = (kernel_derivative * slope_error + inverse_frequency * dintegral) * growth
                dslope_error = exponential_derivative * slope_error + psi * dvalue_error + dintegral
                dmomentum_error = value_error + frequency_upper * dvalue_error + dslope_error + dmomentum_tail
                tangent_error = max(error, (dvalue_error + abs(rstar) * value_error).upper(),
                                    (dmomentum_error + abs(rstar) * momentum_error).upper())
                tangent_norm = max(norm, abs(dq + rstar * q).lower(), abs(dp + rstar * p).lower())
                if not tangent_error <= tolerance * tangent_norm:
                    continue
                relative = (tangent_error / (tangent_norm - tangent_error)).upper()
                tangent_report["augmented_relative_bound"] = relative.str(12, radius=True)
            report = {"method": "jost_seed", "radius": radius, "order": order,
                      "homogeneous_digits": digits, "seed_relative_budget": epsilon.str(12, radius=True),
                      "state_relative_bound": (error / (norm - error)).upper().str(12, radius=True), **tangent_report}
            return point, rstar, (q, p), (dq, dp) if tangent else None, report
        return None

    low = 2
    seed = at_radius(low)
    if seed is not None:
        return seed
    high = max(2 * low, int(inverse_frequency.upper().ceil().unique_fmpz()))
    seed = at_radius(high)
    while seed is None:
        low, high = high, 2 * high
        seed = at_radius(high)
    while high - low > 1:
        middle = (low + high) // 2
        candidate = at_radius(middle)
        if candidate is None:
            low = middle
        else:
            high, seed = middle, candidate
    return seed
