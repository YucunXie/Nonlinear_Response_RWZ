from decimal import Decimal

from flint import acb, fmpq


def dyadic(value):
    mantissa, exponent = value.man_exp()
    return fmpq(mantissa) * fmpq(2) ** int(exponent)


def parse_fmpq(value):
    if isinstance(value, fmpq):
        return value
    if isinstance(value, int):
        return fmpq(value)
    text = str(value).strip()
    if "/" in text:
        num, den = text.split("/", 1)
        return fmpq(int(num), int(den))
    d = value if isinstance(value, Decimal) else Decimal(text)
    sign, digits, exp = d.as_tuple()
    if not isinstance(exp, int):
        raise ValueError(f"non-finite rational input: {value!r}")
    num = int("".join(map(str, digits)) or "0")
    if sign:
        num = -num
    return fmpq(num) * (fmpq(10) ** exp)


class GaussianRational:
    __slots__ = ("real", "imag")

    def __init__(self, real=0, imag=0):
        self.real, self.imag = parse_fmpq(real), parse_fmpq(imag)

    @property
    def is_zero(self):
        return self.real == 0 and self.imag == 0

    @property
    def norm(self):
        return self.real * self.real + self.imag * self.imag

    def to_acb(self):
        return acb(self.real, self.imag)

    def __eq__(self, other):
        if isinstance(other, (int, fmpq)):
            other = GaussianRational(other)
        if not isinstance(other, GaussianRational):
            return NotImplemented
        return self.real == other.real and self.imag == other.imag

    def __hash__(self):
        return hash(self.real) if self.imag == 0 else hash((self.real, self.imag))

    def __neg__(self):
        return GaussianRational(-self.real, -self.imag)

    def __add__(self, other):
        other = gaussian_rational(other)
        return GaussianRational(self.real + other.real, self.imag + other.imag)

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-gaussian_rational(other))

    def __rsub__(self, other):
        return gaussian_rational(other) - self

    def __mul__(self, other):
        other = gaussian_rational(other)
        return GaussianRational(self.real * other.real - self.imag * other.imag,
                                self.real * other.imag + self.imag * other.real)

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = gaussian_rational(other)
        norm = other.norm
        return GaussianRational((self.real * other.real + self.imag * other.imag) / norm,
                                (self.imag * other.real - self.real * other.imag) / norm)

    def __rtruediv__(self, other):
        return gaussian_rational(other) / self

    def __repr__(self):
        return f"GaussianRational({self.real}, {self.imag})"


def gaussian_rational(value):
    if isinstance(value, GaussianRational):
        return value
    if isinstance(value, dict):
        return GaussianRational(value["real"], value["imag"])
    return GaussianRational(value)
