from math import log10, prod

from flint import acb, arb

from numeric.angular import cg_component, coupling_space
from numeric.modes import ModeKey, record, vector_records


PARENT_AMPLITUDE_CONVENTION = "labeled_parent_amplitudes_v1"


def _valid_digits(value, rel_error):
    mag = abs(value).upper()
    if not (mag > 0):
        return None
    ball_rel = float((max(value.real.rad(), value.imag.rad()) / mag).upper())
    total = max(ball_rel, rel_error)
    if total <= 0:
        return None
    return round(max(0.0, -log10(total)), 1)


def _spin_factor(ell):
    return arb((ell - 1) * ell * (ell + 1) * (ell + 2)).sqrt()


def incoming_strain_sign(parents):
    odd_incoming = sum(parent["parity"] == "O" and parent["boundary_condition"] == "scattering"
                       for parent in parents)
    return (-1) ** odd_incoming


def _projection(space, values, projection, sign, power, detuning, value_errors):
    numbers = tuple(projection["parent_m"])
    magnetic = dict(zip(space.slots, numbers))
    projected = acb(0)
    term_sum = arb(0)
    abs_err = 0.0
    for alpha, value in values.items():
        cg = cg_component(space, alpha, magnetic).to_acb()
        term = value * cg
        projected += term
        term_sum += abs(term).upper()
        abs_err += float(abs(cg).upper()) * value_errors.get(alpha, 0.0)
    physical = sign * projected
    mag = abs(physical).upper()
    mag_f = float(mag) if mag > 0 else 0.0
    cancel = float((term_sum / mag).upper()) if mag > 0 and term_sum > 0 else 1.0
    rel_err = abs_err / mag_f if mag_f > 0 else 0.0
    result = {"parent_m": list(numbers), "distinct_slot_coefficient": record(projected),
              "strain_per_parent_strain": record(physical),
              "estimated_valid_digits": _valid_digits(physical, rel_err)}
    if cancel > 10.0:
        result["projection_cancellation_digits"] = round(log10(cancel), 1)
    if power:
        result["secular_power"] = power
    if detuning is not None:
        result["residue_estimate"] = {"strain_per_parent_strain": record(detuning * physical)}
    return result


def radiative_readout(hierarchy, case, shears=None, detuning=None):
    parents, child = hierarchy.parents, case["child"]
    ells = tuple(parent["l"] for parent in parents)
    slots = tuple(range(1, len(parents) + 1))
    ell = child["l"]
    key = ModeKey(slots, ell, child["parity"])
    space = coupling_space(slots, ells, ell)
    power = hierarchy.degree(key)
    normalization = _spin_factor(ell) / (prod(_spin_factor(l) for l in ells) * 2**power)
    norm_f = float(normalization.upper())
    raw_errors = hierarchy.mode_errors.get(key, {})
    value_errors = {alpha: err * norm_f for alpha, err in raw_errors.items()}
    outgoing = hierarchy.shears[key] if shears is None else shears
    values = {alpha: outgoing.get(alpha, acb(0)) * normalization for alpha in space.component_ids()}
    reduced = {"parent_amplitude_convention": PARENT_AMPLITUDE_CONVENTION,
               "parents": parents, "child": child, "daughter_iw": record(hierarchy.modes[key].nu),
               "reduced_shear": vector_records(values)}
    if power:
        reduced["secular_power"] = power
    if len(parents) == 2:
        scale = arb(2 * ell + 1).sqrt()
        ratio = values[()] * scale
        if (ells[0] - ells[1]) % 2:
            ratio = -ratio
        ratio_mag = abs(ratio).upper()
        ratio_rel = (value_errors.get((), 0.0) * float(scale.upper())) / float(ratio_mag) if ratio_mag > 0 else 0.0
        reduced["R_hat"] = record(ratio)
        reduced["estimated_valid_digits"] = _valid_digits(ratio, ratio_rel)
        if detuning is not None:
            reduced["residue_estimate"] = {"R_hat": record(detuning * ratio)}
    else:
        vec_mag = max((float(abs(v).upper()) for v in values.values()), default=0.0)
        if vec_mag > 0.0:
            vec_err = max((max(float(max(v.real.rad(), v.imag.rad()).upper()), value_errors.get(a, 0.0))
                           for a, v in values.items()), default=0.0)
            if vec_err > 0.0:
                reduced["estimated_valid_digits"] = round(max(0.0, -log10(vec_err / vec_mag)), 1)
    sign = incoming_strain_sign(parents)
    rows = [{**_projection(space, values, projection, sign, power, detuning, value_errors),
             "projection_name": projection.get("name", str(index))}
            for index, projection in enumerate(case.get("projections", ()))]
    return {"reduced_readout": reduced, "projections": rows}
