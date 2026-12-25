from time import monotonic

from flint import acb, acb_mat, fmpq

from numeric.gaussian import GaussianRational, dyadic


STEP_FRACTION = fmpq(1, 3)


def walk(poles, start, target, nu):
    def coordinate(z):
        return GaussianRational(dyadic(z.real.mid()), dyadic(z.imag.mid()))

    point = coordinate(start)
    direction = coordinate(target) - point
    remaining = max(abs(direction.real), abs(direction.imag))
    if not remaining:
        return
    direction /= remaining
    length = abs(direction.to_acb()).upper()
    frequency = abs(nu).upper()
    while remaining:
        centre = point.to_acb()
        clearance = min(abs(centre - pole).lower() for pole in poles)
        horizon = abs(centre - 1).lower()
        tortoise_slope = 1 + 1 / ((1 - STEP_FRACTION) * horizon)
        step = min((STEP_FRACTION * clearance).lower(), (1 / (frequency * tortoise_slope)).lower())
        advance = min(remaining, dyadic((step / length).lower()))
        delta = direction * advance
        yield centre, delta.to_acb()
        point += delta
        remaining -= advance


class PoleSystem:
    def __init__(self, constant, poles, residues):
        self.constant, self.poles, self.residues = constant, poles, residues
        self.singularities = [poles[a] for a in sorted({a for a, _ in residues})]
        self.maximum = {a: max(p for b, p in residues if b == a) for a, _ in residues}

    def advance(self, centre, delta, order, initial):
        reciprocal = {a: 1 / (centre - self.poles[a]) for a in self.maximum}
        moments = {(a, p): acb_mat(initial.nrows(), initial.ncols())
                   for a, top in self.maximum.items() for p in range(1, top + 1)}
        coefficient, result, power = initial, acb_mat(initial), acb(1)
        for n in range(order):
            rhs = self.constant * coefficient
            for a, top in self.maximum.items():
                moment = coefficient
                for p in range(1, top + 1):
                    moment = (moment - moments[a, p]) * reciprocal[a]
                    moments[a, p] = moment
                    if (a, p) in self.residues:
                        rhs += self.residues[a, p] * moment
            coefficient = rhs / (n + 1)
            power *= delta
            result += coefficient * power
        return acb_mat([[acb(result[i, j].real.mid(), result[i, j].imag.mid())
                         for j in range(result.ncols())] for i in range(result.nrows())])


def transport(system, initial, start, target, order, nu):
    started = monotonic()
    value, segments = initial, 0
    for centre, delta in walk(system.singularities, start, target, nu):
        value = system.advance(centre, delta, order, value)
        segments += 1
    return value, {"segments": segments, "seconds": monotonic() - started, "order": order}
