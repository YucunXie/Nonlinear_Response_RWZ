from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from functools import cache
import json
from pathlib import Path

from numeric import MARGIN

TABLE_PATH = Path(__file__).resolve().parent / "qnm.json"


def frequency_digits(evaluation):
    return evaluation["significant_digits"] + MARGIN + 10


@cache
def _load_table():
    if not TABLE_PATH.is_file():
        raise FileNotFoundError(f"Missing tabulated QNM file: {TABLE_PATH}")
    data = json.loads(TABLE_PATH.read_text())
    return data["digits"], data["modes"]


def _round_decimal(text, digits):
    with localcontext() as dctx:
        dctx.prec = max(len(text) + 16, digits + 32)
        quantum = Decimal(1).scaleb(-digits)
        rounded = Decimal(text).quantize(quantum, rounding=ROUND_HALF_EVEN)
        if rounded.is_zero():
            rounded = Decimal(0).quantize(quantum)
        return format(rounded, "f")


def schwarzschild_qnm(ell, n, digits):
    if ell < 2 or n < 0:
        raise ValueError(f"Schwarzschild gravitational QNMs require ell >= 2 and n >= 0 (got ell={ell}, n={n})")
    if digits < 1:
        raise ValueError("digits must be positive")
    table_digits, modes = _load_table()
    if digits > table_digits:
        raise ValueError(f"Requested {digits} QNM digits exceeds tabulated {table_digits} digits in qnm.json")
    entry = modes.get(str(ell), {}).get(str(n))
    if entry is None:
        raise KeyError(f"QNM mode (ell={ell}, n={n}) is not in tabulated qnm.json")
    iw = {"real": _round_decimal(entry["real"], digits), "imag": _round_decimal(entry["imag"], digits)}
    meta = {"method": "tabulated Leaver continued fraction", "table_digits": table_digits,
            "serialized_digits": digits}
    return iw, meta
