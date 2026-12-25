import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from decimal import Decimal
from hashlib import sha256
from itertools import combinations
from math import lgamma, log, log10, sqrt
from multiprocessing import get_context
from pathlib import Path
from tempfile import mkdtemp
from urllib.parse import quote

from flint import acb, arb, ctx, fmpq

from numeric import MARGIN, exact_integer, require_scattering_frequency, thread_count
from numeric.angular import angular_scope, least_total, parity_of, relative_domain
from numeric.bank import Bank
from numeric.bondi import BondiHierarchy, gamma_factor
from numeric.evaluate import decode_acb, encode_acb
from numeric.family import Family
from numeric.gaussian import GaussianRational, gaussian_rational
from numeric.integrals import contour_geometry, contour_structure
from numeric.modes import (
    Hierarchy,
    Mode,
    ModeKey,
    circle_radius,
    phase_vector_records,
    record,
    state_identity,
    vector_records,
)
from numeric.qnm import frequency_digits, schwarzschild_qnm
from numeric.readout import radiative_readout
from numeric.series import phase_key
from numeric.solve import configured_radius, solve, stage_d_margin, watson_capacity
from numeric.transport import STEP_FRACTION


def write(path, data):
    path = Path(path)
    pending = path.with_name("." + path.name + ".partial")
    with pending.open("x") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")
    os.replace(pending, path)


ORDER_DOWN = 4
THETA = int(STEP_FRACTION.p) / int(STEP_FRACTION.q)
RATE = 1
REACH = 7 / 2


def order_loss(order, n_even, max_ell):
    if order <= 1:
        return 0
    return 18 * (order - 1) - 2 + 4 * n_even + 3 * max(0, max_ell - 2)


def radial_order(digits, multipole):
    root = sqrt(multipole * (multipole + 1))
    order = 1
    while ((lgamma(order + 2 + root) - lgamma(order + 2) - lgamma(root + 1)) / log(10)
           + (order + 1) * log10(THETA) + 1 > -digits):
        order += 1
    return order


def mode_settings(budget, circle, homogeneous, working, plan, key):
    return {"budget_digits": budget, "circle_digits": circle, "homogeneous_digits": homogeneous,
            "working_precision_digits": working,
            "homogeneous_transport_order": radial_order(homogeneous, key.ell),
            "laplace_minimum_start": plan.minimum_start[key.slots]}


def _integer_decades(square):
    if square <= 1:
        return 0
    low, high = 0, 1
    while square > 10**(2 * high):
        low, high = high, 2 * high
    while high - low > 1:
        middle = (high + low) // 2
        if square > 10**(2 * middle):
            low = middle
        else:
            high = middle
    return high


def _condition_digits(bound):
    upper = bound.upper()
    if upper <= 1:
        return 0
    return int((upper.log() / arb(10).log()).upper().ceil().unique_fmpz())


class CasePlan:
    def __init__(self, case):
        self.case = case
        self.order = len(case["parents"])
        self.full = tuple(range(1, self.order + 1))
        self.by_order = {}
        self.by_mask = {}
        self.parent_ell = {slot: case["parents"][slot - 1]["l"] for slot in self.full}
        for degree in range(1, self.order + 1):
            keys = []
            for mask in combinations(self.full, degree):
                selected = [case["parents"][slot - 1] for slot in mask]
                if degree == 1:
                    labels = (selected[0]["l"],)
                elif degree == self.order:
                    labels = (case["child"]["l"],)
                else:
                    labels = relative_domain([p["l"] for p in selected],
                                             [ell for slot, ell in self.parent_ell.items() if slot not in mask],
                                             case["child"]["l"])
                modes = tuple(ModeKey(mask, ell, parity_of(selected, ell)) for ell in labels)
                self.by_mask[mask] = modes
                keys.extend(modes)
            self.by_order[degree] = tuple(keys)
        self.keys = tuple(k for keys in self.by_order.values() for k in keys)
        self.families = {"".join(sorted(case["parents"][i - 1]["parity"] for i in k.slots))
                         for k in self.keys if len(k.slots) > 1}

    def bind(self, parents, final_horizon):
        by_slot = {slot: gaussian_rational(p["iw"]) for slot, p in zip(self.full, parents)}
        identities = {i: (p["parity"], p["l"], by_slot[i], p["boundary_condition"]) for i, p in zip(self.full, parents)}
        self.frequencies = {(): GaussianRational()}
        positive, negative = {(): fmpq(0)}, {(): fmpq(0)}
        self.minimum_start = {}
        start_clearance = 0
        for degree in range(1, self.order + 1):
            for mask in combinations(self.full, degree):
                prefix, nu = mask[:-1], by_slot[mask[-1]]
                self.frequencies[mask] = self.frequencies[prefix] + nu
                positive[mask] = positive[prefix] + max(0, nu.real)
                negative[mask] = negative[prefix] + max(0, -nu.real)
                bound = 2 * max(positive[mask], negative[mask])
                start = int(bound.p) // int(bound.q) + 1
                self.minimum_start[mask] = start
                if degree > 1 and self.by_mask.get(mask):
                    start_clearance = max(start_clearance, _integer_decades((max(1, bound)/(start-bound))**2))
        self.real_masks = tuple(mask for mask, nu in self.frequencies.items() if len(mask) > 1 and nu.imag == 0)
        self.real_fields = tuple(mask for mask in self.real_masks if self.by_mask.get(mask))
        self._require_domain(parents)
        self.representative, first = {}, {}
        for key in self.keys:
            identity = key.ell, key.parity, tuple(identities[i] for i in key.slots)
            self.representative[key] = first.setdefault(identity, key)
        self.distinct = tuple(first.values())

        known = {}
        for slot, parent in zip(self.full, parents):
            if parent["boundary_condition"] == "qnm":
                nu = by_slot[slot]
                known.setdefault(parent["l"], set()).update((nu, GaussianRational(nu.real, -nu.imag)))
        self.resonant, self.near = set(), {}
        for key in self.distinct:
            if len(key.slots) == 1 or all(parents[i - 1]["boundary_condition"] == "scattering" for i in key.slots):
                continue
            nu = self.frequencies[key.slots]
            candidates = known.get(key.ell, ())
            if nu in candidates:
                self.resonant.add(key)
                continue
            neighbours = [q for q in candidates if (nu - q).norm < circle_radius(q)**2]
            if neighbours:
                q = min(neighbours, key=lambda q: ((nu-q).norm, q.real, q.imag))
                self.near[key] = q, (nu - q) * GaussianRational(0, -1)
        for key, first in self.representative.items():
            if first in self.resonant:
                self.resonant.add(key)
            elif first in self.near:
                self.near[key] = self.near[first]

        self.dependencies = {}
        self.readers = {key: set() for key in self.keys}
        reachable = {}
        self.secular_inputs = set()
        for key in self.keys:
            groups = {}
            for n in range(1, len(key.slots)):
                for subset in combinations(key.slots, n):
                    complement = tuple(i for i in key.slots if i not in subset)
                    address = (subset, complement, key.ell)
                    if address not in reachable:
                        domain = relative_domain([self.parent_ell[i] for i in subset],
                                                 [self.parent_ell[i] for i in complement], key.ell)
                        reachable[address] = tuple(k for k in self.by_mask[subset] if k.ell in domain)
                    groups[subset] = reachable[address]
            lower = tuple(k for members in groups.values() for k in members)
            self.dependencies[key] = lower
            if self.representative[key] == key:
                for k in lower:
                    self.readers[self.representative[k]].add(key)
            if any(k in self.resonant or k in self.secular_inputs for k in lower):
                self.secular_inputs.add(key)
        self.need_horizon = {k: bool(self.readers[self.representative[k]]) or
                                (len(k.slots) == self.order and final_horizon) for k in self.keys}
        self.own_source = {k: bool(self.readers[self.representative[k]]) and k not in self.resonant for k in self.keys}
        cancellation = max((_integer_decades(len(mask)**2 * max(by_slot[i].norm for i in mask) / nu.norm)
                            for mask, nu in self.frequencies.items() if mask), default=0)
        self.geometry_digits = max(start_clearance, cancellation, self._corridor_digits(), self._radial_digits())
        self.detuning, self.residue_reason = self._residue_detuning()

    def _radial_digits(self):
        digits = 0
        for mask, keys in self.by_mask.items():
            if not keys:
                continue
            nu = self.frequencies[mask]
            twice = 2 * nu
            shifted = twice.real + fmpq(1, 2)
            nearest = int(shifted.p) // int(shifted.q)
            clearance = (twice - nearest).norm
            digits = max(digits, _integer_decades(nu.norm))
            if clearance:
                digits = max(digits, _integer_decades(max(1, twice.norm) / clearance))
        return digits

    def contour_digits(self, configured, bank, parents):
        losses, nearest, structures = {}, {}, {}
        for mask, nu in self.frequencies.items():
            if not mask:
                continue
            nearest[mask] = min([nu.norm] + [nearest[mask[:i] + mask[i+1:]] for i in range(len(mask)) if len(mask) > 1])
            if len(mask) == 1:
                continue
            for key in self.by_mask.get(mask, ()):
                family = Family(bank, parents, mask, key.ell, key.parity, self.frequencies)
                if family.parities not in structures:
                    structures[family.parities] = contour_structure(bank, family.parities)
                power, pole_norm = contour_geometry(family, structures[family.parities], 4 * nearest[mask])
                radius = configured
                if pole_norm is not None:
                    radius = min(radius, (arb(pole_norm).sqrt().lower() / 4).lower())
                losses[mask] = max(losses.get(mask, 0), _condition_digits((1 / radius) ** power))
        return losses

    def _require_domain(self, parents):
        for i, p in zip(self.full, parents):
            nu = self.frequencies[(i,)]
            if p["boundary_condition"] == "scattering":
                require_scattering_frequency(nu.real, nu.imag, f"Scattering parent {i}")
            elif nu.real <= 0:
                raise ValueError(f"QNM parent {i} needs Im omega < 0")
            elif nu.imag == 0:
                raise ValueError(f"Parent {i} has zero Re omega")
        for mask in self.real_masks:
            nu = self.frequencies[mask]
            if nu.real <= 0:
                reason = "static source at zero frequency" if nu.is_zero else "negative real sum of i*omega"
                raise ValueError(f"Parents {mask} have a {reason} outside the retarded construction")

    def _corridor_digits(self):
        groups = {}
        for nu in self.frequencies.values():
            pole = 2 * nu if nu.real > 0 else -2 * nu
            if pole.real > 0 and 100 * abs(pole.imag) <= pole.real:
                groups.setdefault(pole.real, set()).add(pole.imag)
        digits, previous = 0, None
        for centre, transverse in sorted(groups.items()):
            signs = {int(y > 0) - int(y < 0) for y in transverse}
            if len(signs) > 1:
                for y in transverse:
                    if y:
                        digits = max(digits, _integer_decades((centre/y)**2))
            if previous is not None:
                old, old_y = previous
                gap = centre - old
                near = max(min(abs(y) for y in transverse), min(abs(y) for y in old_y))
                if near <= gap:
                    digits = max(digits, _integer_decades((centre/gap)**2))
                elif gap < 2 * near:
                    for side in (old_y, transverse):
                        finite = [abs(y) for y in side if y]
                        if finite:
                            digits = max(digits, _integer_decades((centre/min(finite))**2))
            previous = centre, transverse
        return digits

    def _residue_detuning(self):
        if not self.near:
            return None, None
        if self.real_masks:
            return None, "a purely imaginary summed omega"
        if self.resonant:
            return None, "an exact resonance"
        shifts = {shift for _, shift in self.near.values()}
        if len(shifts) != 1:
            return None, "multiple distinct detunings"
        shift, = shifts
        masks = [frozenset(key.slots) for key in self.near]
        if any(not a & b or a <= b or b <= a for a, b in combinations(masks, 2)):
            return None, "another near-resonant field in the same product or chain"
        if any(mask < frozenset(slots) and nu.imag == shift.real
               for mask in masks for slots, nu in self.frequencies.items()):
            return None, "a purely imaginary field frequency at resonance"
        return shift, None

    def profile_demands(self, settings, bank, parents):
        self.profile_order, self.profile_last, self.local_source_last, self.horizon_pole_order = {}, {}, {}, {}
        shift_cache = {}
        local_orders = {degree for degree, keys in self.by_order.items()
                        if ctx.threads == 1 or sum(self.representative[k] == k for k in keys) == 1}
        for key in reversed(self.distinct):
            degree = len(key.slots)
            if degree == 1:
                continue
            opposite = self.need_horizon[key] and key not in self.resonant
            order = watson_capacity(settings[key]["budget_digits"], degree, self.frequencies[key.slots], opposite) + 1
            last = degree
            local = degree if degree in local_orders else 0
            if key not in self.resonant:
                if key in self.profile_order:
                    parities = "".join(sorted(parents[s - 1]["parity"] for s in key.slots))
                    cache_key = (parities, key.parity)
                    if cache_key not in shift_cache:
                        shift_cache[cache_key] = bank.read_json(parities, "source", key.parity).get("horizon_pole_order", 0)
                    self.horizon_pole_order[key] = shift_cache[cache_key]
                    order = max(order, self.profile_order[key] + shift_cache[cache_key])
                last = max(last, self.profile_last.get(key, 0))
                local = max(local, self.local_source_last.get(key, 0))
            for lower in self.dependencies[key]:
                first = self.representative[lower]
                self.profile_order[first] = max(self.profile_order.get(first, 0), order)
                self.profile_last[first] = max(self.profile_last.get(first, 0), last)
                if local and len(first.slots) > 1 and first not in self.resonant:
                    self.local_source_last[first] = max(self.local_source_last.get(first, 0), local)
        self.release_after, self.release_maps_after = {}, {}
        for key in self.keys:
            first = self.representative[key]
            if first in self.profile_last:
                self.release_after.setdefault(self.profile_last[first], []).append(key)
        for key, degree in self.local_source_last.items():
            self.release_maps_after.setdefault(degree, []).append(key)

    def closure(self, keys):
        needed = {lower for key in keys for lower in self.dependencies[key]}
        for degree in range(max(len(key.slots) for key in keys) - 1, 0, -1):
            owners = {self.representative[k] for k in needed if len(k.slots) == degree}
            needed.update(owners)
            for owner in owners - self.resonant:
                needed.update(self.dependencies[owner])
        return tuple(k for k in self.keys if k in needed)


def budgets(evaluation, parents, plan, bank):
    requested = exact_integer(evaluation["significant_digits"], "significant_digits")
    if requested < 1:
        raise ValueError("significant_digits must be positive")
    pilot_base = max(24, requested + MARGIN + 12, plan.geometry_digits + requested + 8)
    ctx.dps = pilot_base
    circle_loss = plan.contour_digits(configured_radius(evaluation["contour_radius"]), bank, parents)
    states, operators, settings, losses = {}, {}, {}, {}
    working = 0
    for key in plan.distinct:
        deg = len(key.slots)
        n_even = sum(1 for slot in key.slots if parents[slot - 1]["parity"] == "E")
        max_ell = max(parents[slot - 1]["l"] for slot in key.slots)
        base = requested + MARGIN + ORDER_DOWN * (plan.order - deg)
        pilot_dps = max(base + 12, plan.geometry_digits + base + 6)
        ctx.dps = pilot_dps
        preliminary = mode_settings(base, base, base, pilot_dps, plan, key)
        mode = Mode(key.slots, parents, key.ell, key.parity, preliminary, states,
                    frequency=plan.frequencies[key.slots], operators=operators)
        if deg == 1:
            gain = arb(1)
            condition = mode.normalization_condition(parents[key.slots[0] - 1]["boundary_condition"],
                                                     reflected=bool(plan.readers[key]))
        elif key in plan.resonant:
            gain, condition = mode.resonant_amplification(plan.need_horizon[key])
        else:
            gain, condition = mode.amplification(plan.need_horizon[key])
        g, k_cond = _condition_digits(gain), _condition_digits(condition)
        closs = circle_loss.get(key.slots, 0)
        circle_d = base + g + closs
        order_amp = 2 * max(0, deg - 2) + n_even
        budget_d = base + g + closs + order_amp if deg >= 2 else base
        homog_d = base + k_cond
        loss = order_loss(deg, n_even, max_ell)
        losses[key] = loss
        horizon_extra = 22 if (deg >= 2 and plan.need_horizon[key]) else 0
        mode_work = max(
            base + max(g, k_cond) + loss + 6 + horizon_extra,
            budget_d + stage_d_margin(deg) + (loss * 3 // 5) + horizon_extra,
            homog_d + plan.geometry_digits + 6,
        )
        settings[key] = mode_settings(budget_d, circle_d, homog_d, mode_work, plan, key)
        working = max(working, mode_work)
    plan.profile_demands(settings, bank, parents)
    need_input = {k: (settings[k]["budget_digits"] + stage_d_margin(len(k.slots)) + 8
                      if len(k.slots) >= 2 else 0)
                  for k in plan.distinct}
    for key in reversed(plan.distinct):
        if len(key.slots) < 2:
            continue
        req_out = need_input[key]
        for lower in plan.dependencies[key]:
            first = plan.representative[lower]
            lo_deg = len(first.slots)
            lo_shift = plan.horizon_pole_order.get(first, 0)
            series_loss = 18 + 2 * lo_shift
            if lo_deg >= 2:
                need_hor = req_out + series_loss
                need_input[first] = max(need_input[first], need_hor + 12)
                need_work = max(need_hor + 24 + (losses[first] // 2), need_hor + losses[first] + 8)
            else:
                need_work = req_out + series_loss
            if need_work > settings[first]["working_precision_digits"]:
                settings[first]["working_precision_digits"] = need_work
                working = max(working, need_work)
    common = {**evaluation, "significant_digits": requested,
              "pole_coordinate_digits": plan.geometry_digits, "working_precision_digits": working,
              "contour_cancellation_digits": max(circle_loss.values(), default=0),
              "k_max_step": REACH / RATE}
    by_key = {key: {**common, **settings[first], "contour_cancellation_digits": circle_loss.get(key.slots, 0)}
              for key, first in plan.representative.items()}
    ctx.dps = working
    valid_precs = set()
    for s in settings.values():
        with ctx.workdps(s["working_precision_digits"]):
            valid_precs.add(ctx.prec)
    states = {sk: packet for sk, packet in states.items() if sk.prec in valid_precs}
    return common, by_key, states


CASE_KEYS = {"name", "parents", "child", "projections"}
PARENT_KEYS = {"qnm": {"l", "parity", "boundary_condition", "n", "mirror"},
               "scattering": {"l", "parity", "boundary_condition", "iw"}}
CHILD_KEYS = {"l", "parity"}
PROJECTION_KEYS = {"name", "parent_m"}


def known_keys(record, allowed, label):
    if unknown := sorted(set(record) - allowed):
        raise ValueError(f"{label} has unknown keys {unknown}. Its keys are {sorted(allowed)}.")


def normalize(case):
    known_keys(case, CASE_KEYS, f"Case {case.get('name')!r}")
    if not isinstance(case.get("name"), str) or not case["name"].strip():
        raise ValueError("Case name must be a nonempty string")
    if len(case["parents"]) < 2:
        raise ValueError("A case has at least two parents")
    parents = []
    for slot, parent in enumerate(case["parents"], 1):
        if "m" in parent:
            raise ValueError("Parent magnetic projections belong in case.projections")
        ell = exact_integer(parent["l"], "Parent ell")
        if ell < 2:
            raise ValueError("Invalid radiative parent")
        boundary = parent.get("boundary_condition")
        if boundary not in ("qnm", "scattering"):
            raise ValueError("Parent boundary_condition must be qnm or scattering")
        parent = dict(parent, l=ell)
        if boundary == "qnm":
            if "iw" in parent or "omega" in parent:
                raise ValueError(f"Remove the iw or omega override from QNM parent {slot}. "
                                 "Its l, n and optional mirror select its frequency.")
            known_keys(parent, PARENT_KEYS[boundary], f"QNM parent {slot}")
            n = exact_integer(parent.get("n"), f"QNM parent {slot} overtone n")
            if n < 0:
                raise ValueError(f"QNM parent {slot} overtone n must be nonnegative")
            mirror = exact_integer(parent.get("mirror", 0), f"QNM parent {slot} mirror flag")
            if mirror not in (0, 1):
                raise ValueError(f"QNM parent {slot} mirror flag must be 0 (ordinary) or 1 (mirror)")
            parent.update(n=n, mirror=mirror)
        else:
            known_keys(parent, PARENT_KEYS[boundary], f"Scattering parent {slot}")
            if "iw" not in parent:
                raise ValueError(f"Supply iw = i omega for scattering parent {slot}. "
                                 "Its incident omega must be real and nonzero.")
            nu = gaussian_rational(parent["iw"])
            require_scattering_frequency(nu.real, nu.imag, f"Scattering parent {slot}")
        if parent["parity"] not in ("E", "O"):
            raise ValueError("Parent parity must be E or O")
        parents.append(parent)
    order = len(parents)
    result = {**case, "parents": parents}
    if "m" in case["child"]:
        raise ValueError("Daughter m belongs in case.projections")
    known_keys(case["child"], CHILD_KEYS, "The daughter")
    child_ell = exact_integer(case["child"]["l"], "Daughter ell")
    if child_ell < 2:
        raise ValueError("Radiative daughters require ell >= 2")
    if case["child"]["parity"] not in ("E", "O"):
        raise ValueError("Daughter parity must be E or O")
    result["child"] = dict(case["child"], l=child_ell)
    projections = []
    for projection in case.get("projections", ()):
        known_keys(projection, PROJECTION_KEYS, "A projection")
        parent_m = tuple(exact_integer(m, "Parent projection m") for m in projection["parent_m"])
        if len(parent_m) != order:
            raise ValueError("Projection parent_m count must equal the number of parents")
        if any(abs(m) > parent["l"] for parent, m in zip(parents, parent_m)):
            raise ValueError("Invalid parent magnetic projection")
        total_m = sum(parent_m)
        if abs(total_m) > result["child"]["l"]:
            raise ValueError("Daughter projection has abs(m)>ell")
        projections.append({**projection, "parent_m": parent_m})
    result["projections"] = projections
    ells = [p["l"] for p in parents]
    if not least_total(ells) <= child_ell <= sum(ells):
        raise ValueError("Requested daughter has no reduced CG channels")
    if parity_of(parents, child_ell) != result["child"]["parity"]:
        raise ValueError("Requested daughter violates angular parity")
    return result


def frequencies(case, evaluation, roots=None):
    if roots is None:
        roots = {}
    parents = []
    for parent in case["parents"]:
        if parent["boundary_condition"] == "qnm":
            key = parent["l"], parent["n"], frequency_digits(evaluation)
            if key not in roots:
                roots[key] = schwarzschild_qnm(*key)
            iw, metadata = roots[key]
            if parent["mirror"]:
                iw = {**iw, "imag": format(Decimal(iw["imag"]).copy_negate(), "f")}
            parents.append(dict(parent, iw=iw, iw_source="qnm_table", iw_metadata=metadata))
        else:
            parents.append(dict(parent, iw_source="case_input"))
    return parents


def case_directory(name):
    if re.fullmatch(r"[A-Za-z0-9_.-]+", name) and name not in (".", "..") and len(name) <= 240:
        return name
    escaped = "~" + quote(name, safe="")
    if len(escaped) <= 240:
        return escaped
    return "~long-" + sha256(name.encode("utf-8")).hexdigest()


def output_metadata(case, bank, evaluation, plan, threads, final_horizon, directory):
    metadata = {
        "case": case["name"],
        "case_directory": Path(directory).name if directory is not None else None,
        "working_precision_digits": evaluation["working_precision_digits"],
        "evaluation_settings": evaluation,
        "execution_settings": {"arithmetic_threads": threads, "final_horizon": final_horizon},
        "accuracy_target": {"type": "relative", "significant_digits": evaluation["significant_digits"]},
        "bank": {"order": bank.descriptor["order"], "inventory": bank.families()},
    }
    if plan.real_fields:
        metadata["lateral_mean_slots"] = plan.real_fields
    if plan.residue_reason:
        metadata["residue_exclusion"] = plan.residue_reason
    return metadata


def shares(threads, count):
    workers = min(threads, count)
    return [threads // workers + int(j < threads % workers) for j in range(workers)]


def _map_phases(phases, relabel):
    return {phase_key((relabel[slot], weight) for slot, weight in phase): vector for phase, vector in phases.items()}


def _equal_record(result, first, relabel):
    def part(record):
        other = dict(record)
        for field in ("horizon_phase_amplitudes", "infinity_phase_amplitudes"):
            if field in record:
                other[field] = [{**row, "phase": [[relabel[slot], weight] for slot, weight in row["phase"]]}
                                for row in record[field]]
        return other
    other = part(result)
    if "sides" in other:
        other["sides"] = {name: part(row) for name, row in other["sides"].items()}
    other["equals"] = str(first)
    return other


def _equal_mode(hierarchy, plan, key, records):
    first = plan.representative[key]
    relabel = dict(zip(first.slots, key.slots))
    hierarchy.add_mode(key.slots, key.ell, key.parity)
    hierarchy.amplitudes[key] = {end: _map_phases(phases, relabel) for end, phases in hierarchy.amplitudes[first].items()}
    if first in hierarchy.in_amplitudes:
        hierarchy.in_amplitudes[key] = hierarchy.in_amplitudes[first]
    if first in hierarchy.shears:
        hierarchy.shears[key] = hierarchy.shears[first]
    if first in hierarchy.one_sided_shears:
        hierarchy.one_sided_shears[key] = hierarchy.one_sided_shears[first]
    hierarchy.equal[key] = first, relabel
    if first in hierarchy.mode_errors:
        hierarchy.mode_errors[key] = hierarchy.mode_errors[first]
    if first in hierarchy.degrees:
        hierarchy.degrees[key] = hierarchy.degrees[first]
    return _equal_record(records[first], first, relabel)


def _balls(amplitudes, convert):
    return {end: {phase: {alpha: convert(value) for alpha, value in vector.items()} for phase, vector in phases.items()}
            for end, phases in amplitudes.items()}


def _apply_bondi_matching(hierarchy, case_plan, k, record_k, bondi):
    mode = hierarchy.modes[k]
    resonant = k in case_plan.resonant
    top_power = hierarchy.degree(k)
    all_scat = (not resonant) and bondi.is_all_scattering(k.slots)
    if all_scat:
        ctx.dps = mode.settings["working_precision_digits"]
        conn, _, _ = mode.infinity_connection("scattering")
        a_out_h, a_in_h = conn[0, 0], conn[1, 0]
        ratio = a_out_h / a_in_h
        inv_a_in = acb(1) / a_in_h
    else:
        ratio = inv_a_in = acb(0)
    ctx.dps = hierarchy.settings["working_precision_digits"]
    delta_p = hierarchy.delta_pieces.pop(k, {})
    C_out, C_in, delta_out_k, delta_in_k = bondi.matching_constants(k, delta_p, top_power=top_power, resonant=resonant)
    g_out = gamma_factor(k.ell, k.parity, mode.frequency)
    g_mag = float(abs(g_out).lower()) or float(abs(g_out).upper())
    bare_out = hierarchy.amplitudes[k]["infinity"][()]
    phys_out, phys_in, phys_shear, delta_H = {}, {}, {}, {}
    mode_err = dict(hierarchy.mode_errors.get(k, {}))
    for alpha in mode.alpha_ids:
        c_out = C_out[alpha]
        c_in = C_in[alpha]
        a_out = bare_out[alpha] - ratio * c_in
        a_in = -c_in
        sigma = (a_out + c_out) / g_out
        phys_out[alpha] = a_out
        phys_in[alpha] = a_in
        phys_shear[alpha] = sigma
        delta_H[alpha] = -c_in * inv_a_in
        sigma_ball = float(max(sigma.real.rad(), sigma.imag.rad()).upper())
        scaled_err = mode_err.get(alpha, 0.0) / g_mag if g_mag > 0 else 0.0
        mode_err[alpha] = max(scaled_err, sigma_ball)
    hierarchy.amplitudes[k]["infinity"][()] = phys_out
    hierarchy.in_amplitudes[k] = phys_in
    hierarchy.shears[k] = phys_shear
    hierarchy.mode_errors[k] = mode_err
    if k in hierarchy.one_sided:
        side_shears = {}
        for side_name, side_amps in hierarchy.one_sided[k].items():
            side_out = side_amps["infinity"][()]
            s_vec = {alpha: (side_out[alpha] + C_out[alpha]) / g_out for alpha in mode.alpha_ids}
            side_shears[side_name] = s_vec
            record_k["sides"][side_name]["shear_amplitudes"] = vector_records(s_vec)
        hierarchy.one_sided_shears[k] = side_shears
    if case_plan.need_horizon[k] and all_scat:
        horizon_key = phase_key((slot, -1) for slot in k.slots)
        bare_H = hierarchy.amplitudes[k]["horizon"][horizon_key]
        hierarchy.amplitudes[k]["horizon"][horizon_key] = {alpha: bare_H[alpha] + delta_H[alpha]
                                                           for alpha in mode.alpha_ids}
        hierarchy.shift_profile(k, delta_H)
        record_k["horizon_phase_amplitudes"] = phase_vector_records(hierarchy.amplitudes[k]["horizon"])
    record_k["infinity_amplitudes"] = vector_records(phys_out)
    record_k["shear_amplitudes"] = vector_records(phys_shear)
    record_k["bondi_matching"] = {"C_out": vector_records(C_out), "C_in": vector_records(C_in)}
    if all_scat:
        record_k["incoming_amplitudes"] = vector_records(phys_in)
    return delta_out_k, delta_in_k


def _solve_worker(bank, parents, settings, by_key, states, frequencies_, horizon_amplitudes, profiles, equal, resonant, degrees,
                  secular, tasks, threads, future_states, future_profiles):
    ctx.dps = settings["working_precision_digits"]
    ctx.threads = threads
    with angular_scope():
        frequencies_ = {slots: GaussianRational(*value) for slots, value in frequencies_.items()}
        hierarchy = Hierarchy(bank, parents, settings, by_key, states, frequencies=frequencies_)
        hierarchy.equal, hierarchy.resonant, hierarchy.degrees, hierarchy.secular_inputs = equal, resonant, degrees, secular
        hierarchy.profile_packets = profiles
        for key in horizon_amplitudes.keys() | equal.keys():
            hierarchy.add_mode(key.slots, key.ell, key.parity)
        hierarchy.amplitudes = {k: _balls(value, decode_acb) for k, value in horizon_amplitudes.items()}
        rows, extensions = [], {}
        original = set(states)
        for key, need_horizon, own_source, order, last_inputs in tasks:
            mode = hierarchy.add_mode(key.slots, key.ell, key.parity)
            ctx.dps = mode.settings["working_precision_digits"]
            row = solve(hierarchy, mode, need_horizon, own_source)
            hierarchy.prepare_profile(key, order)
            prepared = hierarchy.profile_packet(key, order) if order is not None else None
            one_sided = (
                {name: _balls(amps, encode_acb) for name, amps in hierarchy.one_sided[key].items()}
                if key in hierarchy.one_sided else None
            )
            rows.append((key, row, _balls(hierarchy.amplitudes[key], encode_acb), prepared,
                         hierarchy.degree(key), hierarchy.mode_errors.get(key, {}),
                         hierarchy.delta_pieces.pop(key, {}), one_sided))
            for lower in last_inputs:
                if lower in future_profiles and hierarchy.profile_depth(lower) > future_profiles[lower]:
                    extensions[lower] = hierarchy.profile_packet(lower, hierarchy.profile_depth(lower))
            hierarchy.release_profiles((key, *last_inputs))
        return rows, {k: v for k, v in states.items() if k not in original and k.identity in future_states}, extensions


def solve_order(hierarchy, case_plan, degree, threads, bondi, verbose):
    keys = case_plan.by_order[degree]
    distinct = [k for k in keys if case_plan.representative[k] == k]
    records = {}
    if not distinct:
        return records
    for key in keys:
        hierarchy.add_mode(key.slots, key.ell, key.parity)
    split = shares(threads, len(distinct))
    if len(split) == 1:
        for k in distinct:
            mode = hierarchy.add_mode(k.slots, k.ell, k.parity)
            ctx.dps = mode.settings["working_precision_digits"]
            records[k] = solve(hierarchy, mode, case_plan.need_horizon[k], case_plan.own_source[k])
            bumped = records[k]["settings"]["working_precision_digits"]
            if bumped > hierarchy.plan[k]["working_precision_digits"]:
                hierarchy.plan[k]["working_precision_digits"] = bumped
            if bumped > hierarchy.settings["working_precision_digits"]:
                hierarchy.settings["working_precision_digits"] = bumped
            hierarchy.prepare_profile(k, case_plan.profile_order.get(k))
    else:
        future_states = {state_identity(case_plan.frequencies[k.slots], k.ell) for k in case_plan.distinct
                         if len(k.slots) > degree}
        horizon_inputs = {k: _balls({"horizon": hierarchy.amplitudes[k]["horizon"]}, encode_acb)
                          for k in case_plan.closure(distinct) if case_plan.representative[k] == k}
        main_mod = sys.modules.get("__main__")
        saved_main_file = getattr(main_mod, "__file__", None) if getattr(main_mod, "__spec__", None) is None else None
        if saved_main_file is not None:
            main_mod.__file__ = None
        pool = ProcessPoolExecutor(max_workers=len(split), mp_context=get_context("spawn"))
        try:
            futures = {}
            for j, share in enumerate(split):
                batch = distinct[j::len(split)]
                last_use = {k: number for number, mode in enumerate(batch) for k in case_plan.closure((mode,))}
                lower = tuple(last_use)
                release = [[] for _ in batch]
                for k, number in last_use.items():
                    release[number].append(k)
                direct = {case_plan.representative[k] for mode in batch for k in case_plan.dependencies[mode]}
                direct.update(k for k in lower if k in case_plan.profile_order and
                              hierarchy.profile_depth(k) > case_plan.profile_order[k])
                profiles = {k: hierarchy.profile_packet(k, case_plan.profile_order[k]) for k in direct}
                future_profiles = {k: max(case_plan.profile_order[k], hierarchy.profile_depth(k))
                                   for k in lower if case_plan.profile_last.get(k, 0) > degree}
                horizon_amplitudes = {k: horizon_inputs[k] for k in lower if k in horizon_inputs}
                scope = set(lower) | set(batch)
                subsets = {subset for k in scope for n in range(1, len(k.slots)+1) for subset in combinations(k.slots, n)}
                nus = {s: (str(case_plan.frequencies[s].real), str(case_plan.frequencies[s].imag)) for s in subsets}
                ids = {state_identity(case_plan.frequencies[k.slots], k.ell) for k in batch}
                packets = {k: v for k, v in hierarchy.homogeneous_states.items() if k.identity in ids}
                tasks = [(k, case_plan.need_horizon[k], case_plan.own_source[k], case_plan.profile_order.get(k), releases)
                         for k, releases in zip(batch, release)]
                future = pool.submit(_solve_worker, hierarchy.bank, hierarchy.parents, hierarchy.settings,
                    {k: hierarchy.plan[k] for k in scope}, packets, nus, horizon_amplitudes, profiles,
                    {k: hierarchy.equal[k] for k in lower if k in hierarchy.equal}, case_plan.resonant & scope,
                    {k: hierarchy.degrees[k] for k in lower if k in hierarchy.degrees}, case_plan.secular_inputs & scope,
                    tasks, share, future_states & ids, future_profiles)
                futures[future] = j
            if saved_main_file is not None:
                main_mod.__file__ = saved_main_file
                saved_main_file = None
            extensions = [None] * len(split)
            for future in as_completed(futures):
                rows, states, extensions[futures[future]] = future.result()
                hierarchy.homogeneous_states.update(states)
                for k, row, amplitudes, prepared, power, mode_err, delta_p, one_sided in rows:
                    hierarchy.amplitudes[k] = _balls(amplitudes, decode_acb)
                    hierarchy.mode_errors[k] = mode_err
                    hierarchy.delta_pieces[k] = delta_p
                    bumped = row["settings"]["working_precision_digits"]
                    if bumped > hierarchy.plan[k]["working_precision_digits"]:
                        hierarchy.plan[k]["working_precision_digits"] = bumped
                        hierarchy.modes[k].settings["working_precision_digits"] = bumped
                    if bumped > hierarchy.settings["working_precision_digits"]:
                        hierarchy.settings["working_precision_digits"] = bumped
                    if one_sided is not None:
                        hierarchy.one_sided[k] = {name: _balls(amps, decode_acb) for name, amps in one_sided.items()}
                    if prepared is not None:
                        hierarchy.receive_profile(k, prepared)
                    if power:
                        hierarchy.degrees[k] = power
                    records[k] = row
        except BaseException:
            if saved_main_file is not None:
                main_mod.__file__ = saved_main_file
            for process in list((pool._processes or {}).values()):
                process.terminate()
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        pool.shutdown()
        for packets in extensions:
            for k, packet in packets.items():
                hierarchy.receive_profile(k, packet)
    delta_out_order, delta_in_order = {}, {}
    for k in distinct:
        d_out, d_in = _apply_bondi_matching(hierarchy, case_plan, k, records[k], bondi)
        delta_out_order[k] = d_out
        if d_in is not None:
            delta_in_order[k] = d_in
    for k in keys:
        if k not in records:
            first = case_plan.representative[k]
            records[k] = _equal_mode(hierarchy, case_plan, k, records)
            delta_out_order[k] = delta_out_order[first]
            if first in delta_in_order:
                delta_in_order[k] = delta_in_order[first]
        elif verbose:
            print(json.dumps({"case": case_plan.case["name"], "field": str(k),
                              "shear_amplitudes": records[k]["shear_amplitudes"]}), flush=True)
    if degree < case_plan.order:
        ctx.dps = hierarchy.settings["working_precision_digits"]
        bondi.advance_order(
            degree,
            {k: hierarchy.amplitudes[k]["infinity"][()] for k in keys},
            {k: hierarchy.in_amplitudes[k] for k in keys},
            {k: hierarchy.shears[k] for k in keys},
            delta_out_order,
            delta_in_order,
            powers={k: hierarchy.degree(k) for k in keys},
            resonant=case_plan.resonant & set(keys),
        )
    hierarchy.release_profiles(case_plan.release_after.get(degree, ()))
    for k in case_plan.release_maps_after.get(degree, ()):
        hierarchy.source_maps.pop(k, None)
    return {str(k): records[k] for k in keys}


@contextmanager
def _evaluation_scope():
    precision, cap, threads = ctx.prec, ctx.cap, ctx.threads
    try:
        with angular_scope():
            yield
    finally:
        ctx.prec, ctx.cap, ctx.threads = precision, cap, threads


@_evaluation_scope()
def evaluate(case, bank, options, directory=None, plan=None, roots=None, verbose=False):
    threads = options["arithmetic_threads"]
    if plan is None:
        case = normalize(case)
        plan = CasePlan(case)
        threads = thread_count(threads)
    final_horizon = options["final_horizon"]
    ctx.threads = threads
    parents = frequencies(case, options["evaluation"], roots)
    plan.bind(parents, final_horizon)
    evaluation, settings, states = budgets(options["evaluation"], parents, plan, bank)
    hierarchy = Hierarchy(bank, parents, evaluation, settings, states, frequencies=plan.frequencies)
    hierarchy.resonant, hierarchy.secular_inputs = plan.resonant, plan.secular_inputs
    hierarchy.local_source_keys = plan.local_source_last.keys()
    near_output = {"near_resonance": [{"mode": str(k), "resonant_iw": record(q.to_acb()), "detuning": record(d.to_acb())}
                 for k, (q, d) in sorted(plan.near.items(), key=lambda item: str(item[0]))]} if plan.near else {}
    records = {}
    for k in plan.by_order[1]:
        if plan.representative[k] == k:
            ctx.dps = settings[k]["working_precision_digits"]
            _, records[k] = hierarchy.parent(k.slots[0])
            hierarchy.prepare_profile(k, plan.profile_order.get(k))
        else:
            records[k] = _equal_mode(hierarchy, plan, k, records)
    if directory is not None:
        write(directory / "parents.json", {"modes": {str(k): value for k, value in records.items()}})
    targets = {mask: tuple(sorted({k.ell for k in keys}))
               for mask, keys in plan.by_mask.items() if len(mask) >= 2 and keys}
    parent_keys = plan.by_order[1]
    ctx.dps = evaluation["working_precision_digits"]
    bondi = BondiHierarchy(
        parents, plan.frequencies, targets,
        {k: hierarchy.amplitudes[k]["infinity"][()][()] for k in parent_keys},
        {k: hierarchy.in_amplitudes[k][()] for k in parent_keys},
        {k: hierarchy.shears[k][()] for k in parent_keys},
    )
    for degree in range(2, plan.order + 1):
        started = time.monotonic()
        modes = solve_order(hierarchy, plan, degree, threads, bondi, verbose=verbose)
        if directory is not None:
            write(directory / f"order{degree}.json", {"modes": modes, "seconds": time.monotonic() - started, "settings": evaluation})
    metadata = output_metadata(case, bank, evaluation, plan, threads, final_horizon, directory)
    ctx.dps = evaluation["working_precision_digits"]
    detuning = plan.detuning.to_acb() if plan.detuning is not None else None
    top, = plan.by_order[plan.order]
    answers = radiative_readout(hierarchy, case, detuning=detuning)
    if top in hierarchy.one_sided_shears:
        answers["one_sided"] = {name: radiative_readout(hierarchy, case, shears=shears, detuning=detuning)
                                for name, shears in hierarchy.one_sided_shears[top].items()}
    result = {"metadata": metadata, **answers, **near_output}
    if directory is not None:
        write(directory / "responses.json", result)
    return result


def evaluate_case(case, bank, *, digits=10, threads=None, contour_radius="0.3",
                  final_horizon=False, roots=None, verbose=False):
    digits = exact_integer(digits, "digits")
    if digits < 1:
        raise ValueError("digits must be positive")
    normalized = normalize(case)
    plan = CasePlan(normalized)
    selected = Bank(bank).snapshot(plan.families)
    options = {
        "arithmetic_threads": thread_count(threads),
        "final_horizon": final_horizon,
        "evaluation": {"significant_digits": digits, "contour_radius": contour_radius},
    }
    started = time.monotonic()
    result = evaluate(normalized, selected, options, plan=plan, roots=roots, verbose=verbose)
    result["seconds"] = time.monotonic() - started
    return result


def read(path):
    return json.loads(Path(path).read_text(), parse_float=str)


DEFAULTS = {"output_root": "output", "arithmetic_threads": None, "final_horizon": False}
EVALUATION_DEFAULTS = {"contour_radius": "0.3"}


def configuration(args):
    numeric = read(args.config)["numeric"]
    known_keys(numeric, DEFAULTS.keys() | {"evaluation", "cases"}, "numeric")
    known_keys(numeric["evaluation"], EVALUATION_DEFAULTS.keys() | {"significant_digits"}, "numeric.evaluation")
    settings = {**DEFAULTS, **numeric, "evaluation": {**EVALUATION_DEFAULTS, **numeric["evaluation"]}}
    if args.threads is not None:
        settings["arithmetic_threads"] = args.threads
    settings["arithmetic_threads"] = thread_count(settings["arithmetic_threads"])
    if args.digits is not None:
        settings["evaluation"]["significant_digits"] = args.digits
    settings["evaluation"]["significant_digits"] = exact_integer(
        settings["evaluation"]["significant_digits"], "significant_digits")
    if settings["evaluation"]["significant_digits"] < 1:
        raise ValueError("significant_digits must be positive")
    return settings


def main(args):
    settings = configuration(args)
    cases = settings["cases"]
    if args.case:
        if len(set(args.case)) != len(args.case):
            raise ValueError("A case may be selected only once")
        requested = set(args.case)
        cases = [case for case in cases if case["name"] in requested]
        if requested != {case["name"] for case in cases}:
            raise ValueError("Unknown case name")
    if len({case["name"] for case in cases}) != len(cases):
        raise ValueError("Selected case names must be unique")
    plans = [CasePlan(normalize(case)) for case in cases]
    bank = Bank(args.bank)
    if args.stage == "plan":
        required = {name for plan in plans for name in plan.families}
        selected = bank.snapshot(required)
        print(json.dumps({"inventory": selected.families(),
                          "cases": [{"name": plan.case["name"], "order": plan.order, "channels_by_order":
                                     {str(p): len(plan.by_order[p]) for p in range(2, plan.order + 1)}}
                                    for plan in plans]}, indent=2))
        return 0
    banks = [bank.snapshot(plan.families) for plan in plans]
    output = Path(args.output or settings["output_root"])
    output.mkdir(parents=True, exist_ok=True)
    directories = [output / case_directory(plan.case["name"]) for plan in plans]
    if existing := [str(directory) for directory in directories if directory.exists()]:
        raise FileExistsError(f"Case outputs exist already: {existing}")
    roots = {}
    for plan, selected, directory in zip(plans, banks, directories):
        staging = Path(mkdtemp(prefix=".case-", dir=output))
        pending = staging / directory.name
        pending.mkdir()
        try:
            evaluate(plan.case, selected, settings, pending, plan, roots)
        except BaseException:
            failed = output / f"{directory.name}.failed{staging.name.removeprefix('.case')}"
            pending.rename(failed)
            staging.rmdir()
            print(f"numeric: the partial output of case {plan.case['name']!r} is in {failed}", file=sys.stderr)
            raise
        pending.rename(directory)
        staging.rmdir()
    return 0


def cli(argv=None):
    pkg_dir = Path(__file__).resolve().parent
    cwd_bank = Path("bank")
    default_bank = cwd_bank if (cwd_bank / "bank.json").is_file() else pkg_dir.parent / "bank"
    default_config = pkg_dir / "config.json"
    parser = argparse.ArgumentParser(
        description='Plan angular channels or evaluate radiative strain for daughters with ell >= 2.'
    )
    parser.add_argument("stage", nargs="?", default="plan", choices=("plan", "all"),
                        help="plan lists angular channel counts. all evaluates the selected cases.")
    parser.add_argument("--config", type=Path, default=default_config, help="JSON case configuration file")
    parser.add_argument("--bank", type=Path, default=default_bank, help="Directory containing bank.json")
    parser.add_argument("--output", type=Path, help="Override numeric.output_root for case results")
    parser.add_argument("--case", action="append", help="Select a named case. Repeat to select multiple cases.")
    parser.add_argument("--threads", type=int, help="Override numeric.arithmetic_threads for case evaluation (1-64)")
    parser.add_argument("--digits", type=int,
                        help="Override the relative target in numeric.evaluation.significant_digits")
    return main(parser.parse_args(argv))
