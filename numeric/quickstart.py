import os
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

from flint import fmpq

from numeric import DEFAULT_THREADS, require_scattering_frequency, thread_count
from numeric.bank import Bank
from numeric.gaussian import parse_fmpq

PACKAGE_DIR = Path(__file__).resolve().parent
STATE = {
    "bank": PACKAGE_DIR.parent / "bank",
    "threads": DEFAULT_THREADS,
    "roots": {},
}


def setup(bank=None, threads=DEFAULT_THREADS, *, build=False):
    if build:
        env = dict(os.environ)
        env.setdefault("PY", sys.executable)
        subprocess.run(["bash", str(PACKAGE_DIR / "build.sh")], cwd=str(PACKAGE_DIR.parent), env=env, check=True)
    target = Path(bank) if bank is not None else PACKAGE_DIR.parent / "bank"
    bank_obj = Bank(target.resolve())
    descriptor = bank_obj.descriptor
    used_threads = thread_count(threads)
    STATE["bank"] = bank_obj.root
    STATE["threads"] = used_threads
    print(f"order <= {descriptor['order']}, threads = {used_threads}")
    return bank_obj.root


def qnm(l, parity, n=0, mirror=0):
    return {"l": l, "parity": parity, "n": n, "mirror": mirror, "boundary_condition": "qnm"}


def _decimal_string(x, sign):
    text = str(x).strip()
    if "/" in text:
        return str(sign * parse_fmpq(text))
    d = Decimal(text)
    return format(d if sign > 0 else d.copy_negate(), "f") if d else "0"


def _frequency(omega):
    if isinstance(omega, (list, tuple)):
        real, imag = omega
    elif isinstance(omega, (str, fmpq, Decimal, int)):
        real, imag = omega, 0
    else:
        real, imag = omega.real, omega.imag
    return {"real": _decimal_string(imag, -1), "imag": _decimal_string(real, 1)}


def scattering(l, parity, omega):
    iw = _frequency(omega)
    require_scattering_frequency(parse_fmpq(iw["real"]), parse_fmpq(iw["imag"]))
    return {"l": l, "parity": parity, "iw": iw, "boundary_condition": "scattering"}


def solve_case(parents, child, m, digits=10, threads=None, name="case"):
    from numeric.driver import evaluate_case

    projections = [{"name": "m" + "_".join(str(x) for x in ms), "parent_m": list(ms)} for ms in m]
    case = {
        "name": name,
        "parents": [dict(p) for p in parents],
        "child": {"l": child[0], "parity": child[1]},
        "projections": projections,
    }
    used_threads = STATE["threads"] if threads is None else threads
    return evaluate_case(case, STATE["bank"], digits=digits, threads=used_threads, roots=STATE["roots"])


def r_hat(parents, child, digits=10, threads=None, *, quiet=False):
    if len(parents) != 2:
        raise ValueError("r_hat requires two parents")
    result = solve_case(parents, child, m=[], digits=digits, threads=threads)
    if not quiet:
        report(result)
    return result["reduced_readout"]["R_hat"]


def projected_strain(parents, child, m, digits=10, threads=None, *, quiet=False):
    if m is None or len(m) == 0:
        raise ValueError("projected_strain requires at least one magnetic tuple")
    result = solve_case(parents, child, m=m, digits=digits, threads=threads)
    if not quiet:
        report(result)
    return {tuple(row["parent_m"]): row["strain_per_parent_strain"] for row in result["projections"]}


def ball(text):
    middle, separator, radius = str(text).strip().strip("[]").partition("+/-")
    return Decimal(middle.strip() or "0"), Decimal(radius.strip()) if separator else Decimal(0)


def _part(midpoint, radius, digits):
    if midpoint.is_zero() and radius:
        return f"[+/- {radius}]"
    if midpoint.is_finite() and midpoint:
        exp = midpoint.adjusted()
        if exp < -3 or exp >= 6:
            return format(midpoint, f"+.{max(0, digits - 1)}e")
        places = max(0, digits - 1 - exp)
        return format(midpoint, f"+.{places}f")
    return format(midpoint, f"+.{digits}f")


def _text(number, digits, omega=False):
    real, imag = ball(number["real"]), ball(number["imag"])
    if omega:
        real, imag = imag, (real[0].copy_negate(), real[1])
    return _part(real[0], real[1], digits) + " " + _part(imag[0], imag[1], digits) + " i"


def describe(parent):
    if parent["boundary_condition"] == "qnm" and "n" in parent:
        kind = f"qnm n={parent['n']}{' mirror' if parent.get('mirror') else ''}"
    else:
        imag = _decimal_string(parent["iw"]["real"], -1)
        sign = "" if imag.startswith("-") else "+"
        kind = f"{parent['boundary_condition']} omega={parent['iw']['imag']}{sign}{imag}i"
    return f"(l={parent['l']}, {parent['parity']}, {kind})"


def _print_near(result, digits):
    for entry in result.get("near_resonance", ()):
        print(f"    Near resonance at field {entry['mode']}, detuning {_text(entry['detuning'], digits)} "
              f"from omega_q = {_text(entry['resonant_iw'], digits, omega=True)}")
    reduced = result["reduced_readout"]
    hat = reduced.get("residue_estimate", {}).get("R_hat")
    if hat is not None:
        print(f"    R_hat residue estimate = {_text(hat, digits)}")
    for projection in result["projections"]:
        if "residue_estimate" not in projection:
            continue
        ms = tuple(projection["parent_m"])
        for label, number in projection["residue_estimate"].items():
            print(f"    At m = {ms}, residue estimate for {label} = {_text(number, digits)}")


def report(result):
    meta = result["metadata"]
    digits = meta["evaluation_settings"]["significant_digits"]
    reduced = result["reduced_readout"]
    parents, child = reduced["parents"], reduced["child"]
    print("Parents " + " x ".join(describe(p) for p in parents) + f" -> daughter (L={child['l']}, {child['parity']})")
    displayed = []
    answer = {}
    power = reduced.get("secular_power", 0)
    if power:
        print(f"    (u/M)^{power} exp(-i omega u)")
    if "R_hat" in reduced:
        displayed.append(reduced["R_hat"])
        print("    R_hat = " + _text(reduced["R_hat"], digits))
        if not result["projections"]:
            answer = reduced["R_hat"]
    else:
        for part in reduced["reduced_shear"]:
            alpha, number = tuple(part["alpha"]), part["value"]
            print(f"    Reduced shear at coupling {alpha} = {_text(number, digits)}")
            displayed.append(number)
            if not result["projections"]:
                answer[alpha] = number
    for projection in result["projections"]:
        ms, number = tuple(projection["parent_m"]), projection["strain_per_parent_strain"]
        print(f"    R_labeled at m = {ms} = {_text(number, digits)}")
        displayed.append(number)
        answer[ms] = number
    for side_name, side in result.get("one_sided", {}).items():
        print(f"    {side_name.capitalize()} lateral value")
        side_reduced = side["reduced_readout"]
        if "R_hat" in side_reduced:
            print("        R_hat = " + _text(side_reduced["R_hat"], digits))
        else:
            for part in side_reduced["reduced_shear"]:
                print(f"        Reduced shear at coupling {tuple(part['alpha'])} = {_text(part['value'], digits)}")
        for projection in side["projections"]:
            print(f"        R_labeled at m = {tuple(projection['parent_m'])}: "
                  f"{_text(projection['strain_per_parent_strain'], digits)}")
    _print_near(result, digits)
    est = [row["estimated_valid_digits"] for row in (reduced, *result["projections"])
           if row.get("estimated_valid_digits") is not None]
    est_note = f", est. {min(est):.1f} valid digits" if est else ""
    radii = [ball(component)[1] for number in displayed for component in number.values()]
    radius = f", maximum arithmetic radius {max(radii)}" if radii else ""
    print(f"    Target {digits} significant digits{est_note}, {meta['working_precision_digits']} working digits"
          f"{radius}, {result.get('seconds', 0.0):.1f} s.")
    return answer
