from itertools import product

from flint import acb_series, ctx

from numeric.angular import (
    AngularValue,
    Leg,
    ONE,
    SurdSum,
    bind_leaf,
    coupling_space,
    least_total,
    merge,
    parity_of,
    relative_domain,
)
from numeric.bank import Bank, Program, image_name, slots as local_slots
from numeric.classes import ClassMaps
from numeric.evaluate import Kernel
from numeric.gaussian import gaussian_rational


def mode_key(slots, ell, parity):
    from numeric.modes import ModeKey
    return ModeKey(tuple(slots), ell, parity)


class Family:
    def __init__(self, root, parents, slots, ell, parity, frequencies=None):
        self.bank = Bank(root)
        self.slots = tuple(sorted(slots, key=lambda j: (parents[j - 1]["parity"], j)))
        self.parents = [parents[j - 1] for j in self.slots]
        self.parities = "".join(p["parity"] for p in self.parents)
        self.order, self.ell, self.parity = len(self.parents), ell, parity
        self.final = "lam_" + "_".join(str(i + 1) for i in range(self.order))
        self.base = {"lam_" + str(i + 1): p["l"] for i, p in enumerate(self.parents)}
        self.base[self.final] = ell
        self.local_slot = {slot: i for i, slot in enumerate(self.slots)}
        self.frequencies = {} if frequencies is None else frequencies
        self.parent_nu = tuple(self.frequencies[(slot,)] if frequencies is not None else gaussian_rational(p["iw"])
                               for slot, p in zip(self.slots, self.parents))
        self.parent_identity = tuple((p["parity"], p["l"], nu.real, nu.imag, p.get("boundary_condition"))
                                     for p, nu in zip(self.parents, self.parent_nu))
        self.frequency = self.subset_frequency((1 << self.order) - 1)
        self.key = mode_key(self.slots, ell, parity)
        self.space = coupling_space(self.slots, tuple(p["l"] for p in self.parents), ell)
        self._records, self._group, self._completion = {}, None, None
        self._domains = {}
        self._fields = {}
        self.maps = None
        self.classes = None
        self.delta_pieces = None

    @property
    def group(self):
        if self._group is None:
            record = (next(iter(self._records.values()))[0] if self._records else
                      self.bank.read_json(self.parities, "reduction"))
            self._group = [tuple(sigma) for sigma in record["group"]]
        return self._group

    @property
    def completion(self):
        if self._completion is None:
            from numeric.completion import Stage
            self._completion = Stage(self)
            self._completion.run()
        return self._completion

    def record(self, kind):
        if kind not in self._records:
            record, tables = self.bank.read(self.parities, kind, self.parity, mapped=("variable_image",))
            program = None if kind == "source" else Program(self.bank.program_path(self.parities, kind, self.parity))
            self._records[kind] = (record, tables, program)
        return self._records[kind]

    def subset_frequency(self, mask):
        local = local_slots(mask)
        slots = tuple(sorted(self.slots[i] for i in local))
        if slots not in self.frequencies:
            self.frequencies[slots] = sum((self.parent_nu[i] for i in local), gaussian_rational(0))
        return self.frequencies[slots]

    def coupling_space(self, mask, ell):
        local = local_slots(mask)
        return coupling_space(tuple(self.slots[i] for i in local), tuple(self.parents[i]["l"] for i in local), ell)

    def domain(self, name):
        if name not in self._domains:
            selected = {int(i) - 1 for i in name[4:].split("_")}
            complement = [p["l"] for i, p in enumerate(self.parents) if i not in selected]
            self._domains[name] = tuple(relative_domain([self.parents[i]["l"] for i in selected], complement, self.ell))
        return self._domains[name]

    def contexts(self, names):
        base = dict(self.base)
        missing = sorted(set(names) - base.keys())
        for values in product(*(self.domain(name) for name in missing)):
            yield {**base, **dict(zip(missing, values))}

    def field(self, record, key, ells):
        row = record["fields"][key]
        if key == "d":
            ell = self.ell
        else:
            ell = ells[row["multipole"]] if isinstance(row["multipole"], str) else row["multipole"]
        address = (key, ell)
        if address not in self._fields:
            self._fields[address] = self._field(row, key, ell)
        return self._fields[address]

    def _field(self, row, key, ell):
        mask = (1 << self.order) - 1 if key == "d" else row["mask"]
        parity = self.parity if key == "d" else row["parity"]
        local = local_slots(mask)
        slots = tuple(self.slots[i] for i in local)
        return mode_key(slots, ell, parity), ell, parity, self.subset_frequency(mask), self.coupling_space(mask, ell)

    def allowed(self, record, key, ells):
        row = record["fields"][key]
        mask = (1 << self.order) - 1 if key == "d" else row["mask"]
        parents = [self.parents[i] for i in local_slots(mask)]
        ell = self.ell if key == "d" else ells[row["multipole"]] if isinstance(row["multipole"], str) else row["multipole"]
        multipoles = [p["l"] for p in parents]
        return least_total(multipoles) <= ell <= sum(multipoles) and parity_of(parents, ell) == (
            self.parity if key == "d" else row["parity"])

    def names(self, record, monomial, class_names=None):
        result = set()
        for index in record["monomials"][monomial]:
            result |= self.variable_names(record, index, class_names)
        return result

    def variable_names(self, record, index, class_names=None):
        result = set()
        var = record["variables"][index]
        tag = var[0]
        if tag == "leaf":
            factors, target = record["leaves"][var[1]]
            result.update(l for _, l, _ in factors)
            result.add(target[1])
        elif tag == "class":
            result.update(class_names[var[1]])
        elif tag == "image":
            result.update(image_name(name, self.group[var[2]]) for name in class_names[var[1]])
        elif var[1] != "d":
            result.add(record["fields"][var[1]]["multipole"])
        return {name for name in result if isinstance(name, str) and name not in self.base}

    def angular(self, record, monomial, ells):
        return self.leaves(record, record["monomials"][monomial], ells)

    def bound_leaves(self, leaves, ells):
        value = AngularValue.scalar(ONE)
        slot_ells = tuple(p["l"] for p in self.parents)

        def ell(l):
            return ells[l] if isinstance(l, str) else l

        for leaf in leaves:
            value = value * bind_leaf(leaf, ell, self.slots, slot_ells)
        return value

    def leaves(self, record, indices, ells):
        return self.bound_leaves([record["leaves"][var[1]] for var in (record["variables"][i] for i in indices)
                                  if var[0] == "leaf"], ells)

    def states(self, record, monomial):
        return [(var[1], var[0]) for i in record["monomials"][monomial]
                if (var := record["variables"][i])[0] not in ("leaf", "class", "image")]

    def kernels(self, program, depth, sigmas):
        return {s: Kernel(program, self, depth, self.group[s] if s else None) for s in sorted(sigmas)}

    def source_classes(self):
        record, _, _ = self.record("source")
        return {(var[1], 0) if var[0] == "class" else (var[1], var[2])
                for var in record["variables"] if var[0] in ("class", "image")}

    def _bound(self, record, class_names=None):
        scopes = {}
        for monomial in range(len(record["monomials"])):
            scopes.setdefault(tuple(sorted(self.names(record, monomial, class_names))), []).append(monomial)
        bound = []
        for scope, monomials in scopes.items():
            for ells in self.contexts(scope):
                selected = [m for m in monomials if all(self.allowed(record, key, ells) for key, _ in self.states(record, m))]
                if selected:
                    bound.append((ells, selected))
        return bound

    def _degree(self, record, monomial, ells, degree):
        return sum(degree(self.field(record, key, ells)[0]) for key, _ in self.states(record, monomial))

    def source_degree(self, degree, classes=None):
        record, _, _ = self.record("source")
        class_names = None
        if any(var[0] in ("class", "image") for var in record["variables"]):
            if classes is None:
                classes = self.classes if self.classes is not None else ClassMaps(self)
            class_names = classes.names
        return max((self._degree(record, m, ells, degree)
                    for ells, selected in self._bound(record, class_names) for m in selected), default=0)

    def horizon_pole_order(self):
        return self.record("source")[0].get("horizon_pole_order", 0)

    def source(self, profiles, width, degree=None):
        record, tables, _ = self.record("source")
        shift = record.get("horizon_pole_order", 0)
        full_width = width + shift
        ctx.cap = max(ctx.cap, full_width)
        classes = maps = class_names = None
        if any(var[0] in ("class", "image") for var in record["variables"]):
            if self.classes is None:
                self.classes = ClassMaps(self)
            classes = self.classes
            class_names = classes.names
            maps = self.maps
            if maps is None:
                reduction = self.record("reduction")[2]
                wanted = sorted(self.source_classes())
                maps = classes.evaluate(self.kernels(reduction, 0, {s for _, s in wanted}), wanted, ctx.threads)
                self.maps = maps
        terms = [(None if pole < 0 else record["poles"][pole], power) for pole, power in tables["terms"].tolist()]
        bound = self._bound(record, class_names)
        if degree is not None:
            top = max((self._degree(record, m, ells, degree) for ells, selected in bound for m in selected), default=0)
            bound = [(ells, kept) for ells, selected in bound
                     if (kept := [m for m in selected if self._degree(record, m, ells, degree) == top])]
        blocks = {(Leg(self.space, "out"),): {}}
        weights = {}
        for ells, selected in bound:
            groups = {}
            for m in selected:
                pole, power = terms[m]
                kind = "poly" if pole is None else pole
                address = (kind, power)
                if address not in weights:
                    weights[address] = _pole_series(kind, power, full_width, shift)
                radial = weights[address]
                angular = (classes.angular(record, m, ells, maps) if classes
                           else self.angular(record, m, ells).map(SurdSum.to_acb))
                term = AngularValue.scalar(radial) * angular
                group = groups.setdefault(tuple(self.states(record, m)), {})
                for legs, components in term.blocks.items():
                    merge(group, legs, components)
            for states, group in groups.items():
                term = AngularValue(blocks=group)
                for key, kind in states:
                    q, p = profiles(self.field(record, key, ells)[0])
                    term = term * (q if kind == "q" else p)
                for legs, components in term.blocks.items():
                    merge(blocks, legs, components)
        if shift:
            for components in blocks.values():
                for alpha, series in components.items():
                    components[alpha] = acb_series(series.coeffs()[shift:full_width], prec=width)
        return AngularValue(blocks=blocks)


def _pole_series(kind, power, width, shift=0):
    if kind == "1":
        return acb_series([0] * (shift - power) + [1], prec=width)
    prefactor = acb_series([0] * shift + [1], prec=width)
    if kind == "poly":
        return prefactor * acb_series([1, 1], prec=width) ** power
    return prefactor / acb_series([1, 1], prec=width) ** power
