from itertools import product

import numpy as np

from numeric._classes import class_maps, class_plan
from numeric.angular import AngularValue, Leg, SurdSum, _leg_order, parity_of
from numeric.bank import image_mask, image_name, mask_words, slots
from numeric.evaluate import decode_acb, encode_acb, int64_flat


class ClassInstances:
    def __init__(self, axes, positions, starts, balls, zeros):
        self.axes, self.balls, self.zeros = axes, balls, zeros
        self.starts = np.frombuffer(starts, dtype=np.int64)
        self.positions = None if positions is None else np.frombuffer(positions, dtype=np.int64)
        self._slot_map = None

    def live_items(self):
        starts = self.starts
        if self.positions is None:
            for k in range(len(starts) - 1):
                yield k, self.spaces(k), int(starts[k]), int(starts[k + 1])
        else:
            for k, pos in enumerate(self.positions.tolist()):
                yield pos, self.spaces(pos), int(starts[k]), int(starts[k + 1])

    def spaces(self, index):
        return tuple(values[(index // stride) % len(values)] for stride, values in self.axes)

    def __getitem__(self, index):
        if self.positions is None:
            if 0 <= index < len(self.starts) - 1:
                return self.spaces(index), self.balls, int(self.starts[index]), int(self.starts[index + 1])
        else:
            if self._slot_map is None:
                self._slot_map = {int(pos): k for k, pos in enumerate(self.positions)}
            k = self._slot_map.get(index)
            if k is not None:
                return self.spaces(index), self.balls, int(self.starts[k]), int(self.starts[k + 1])
        spaces = self.spaces(index)
        if None in spaces:
            return None
        return self.zeros.setdefault(spaces, (spaces, None, 0, 0))


class Maps:
    def __init__(self, values, names, free, domains, ordinal=None):
        self.values, self.names, self.free, self.domains = values, names, free, domains
        self.layouts, self.ordered_layouts, self.decoded = {}, {}, {}
        free_number = {name: j for j, name in enumerate(free)}
        if ordinal is None:
            ordinal = {name: {ell: j for j, ell in enumerate(domain)} for name, domain in domains.items()}
        self.bindings = {}
        for c, binding in names.items():
            stride, rows = 1, []
            for name in sorted(binding, key=free_number.__getitem__):
                rows.append((name, ordinal[name], stride))
                stride *= len(domains[name])
            self.bindings[c] = rows

    def at(self, c, ells):
        index = sum(ordinal[ells[name]] * stride for name, ordinal, stride in self.bindings[c])
        if (c, index) not in self.decoded:
            value = self.values[c][index]
            if value is not None:
                spaces, balls, start, _ = value
                legs, ids = self.layout(spaces)
                components = {} if balls is None else {
                    alphas: decode_acb(balls[start + i]) for i, alphas in enumerate(ids)
                }
                value = AngularValue(legs, components)
            self.decoded[c, index] = value
        return self.decoded[c, index]

    def layout(self, spaces):
        if spaces not in self.layouts:
            legs = [Leg(sp, "in") for sp in spaces[:-1]] + [Leg(spaces[-1], "out")]
            self.layouts[spaces] = legs, tuple(sp.component_ids() for sp in spaces)
        legs, axes = self.layouts[spaces]
        return legs, product(*axes)

    def ordered_layout(self, spaces):
        if spaces not in self.ordered_layouts:
            legs = [Leg(sp, "in") for sp in spaces[:-1]] + [Leg(spaces[-1], "out")]
            dims = tuple(len(sp.component_ids()) for sp in spaces)
            order = tuple(sorted(range(len(legs)), key=lambda i: _leg_order(legs[i])))
            self.ordered_layouts[spaces] = (tuple(legs[i] for i in order), dims, order)
        return self.ordered_layouts[spaces]


def _spread(lists, index):
    lengths = np.array([len(x) for x in lists], dtype=np.int64)
    first = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    values = np.array([v for x in lists for v in x], dtype=np.int64)
    counts = lengths[index]
    start = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    return start, values[np.repeat(first[index] - start[:-1], counts) + np.arange(start[-1], dtype=np.int64)]


class ClassMaps:
    MAPPED = ("terms", "products")
    PLACEHOLDERS = ("obj",)

    def __init__(self, family):
        self.family = family
        self.counts = None
        self.record, self._tables = family.bank.read(family.parities, "classes", mapped=self.MAPPED)
        record, tables = self.record, self._tables
        fields, variables, monomials = record["fields"], record["variables"], record["monomials"]
        descriptions = {(row["mask"], None if isinstance(row["multipole"], str) else row["multipole"],
                         row["parity"]) for row in fields.values()}
        for src in record["sources"]:
            if src[0] != "record":
                parity = src[1] if src[0] == "top" else src[1][-1]
                descriptions.add((src[-1], None, parity))
        descriptions = {(image_mask(mask, sigma), ell, parity) for mask, ell, parity in descriptions
                        for sigma in family.group}
        self.legs = sorted(descriptions, key=lambda row: (row[1] is not None, row[0], row[2],
                                                           row[1] if row[1] is not None else -1))
        self.leg_number = {row: j for j, row in enumerate(self.legs)}
        self._field_by_mask = {(field["mask"], field["parity"]): key for key, field in fields.items()
                               if isinstance(field["multipole"], str)}
        self._multipoles = {mask: "lam_" + "_".join(str(i + 1) for i in slots(mask)) for mask, _, _ in self.legs}

        def kind(i):
            return variables[i][0]

        def out_leg(src):
            if src[0] == "record":
                return self.leg(fields[src[1]])
            parity = src[1] if src[0] == "top" else src[1][-1]
            return self.mask_leg(src[-1], parity)

        sources = [out_leg(src) for src in record["sources"]]
        out = [sources[source] for _, source in record["nodes"]]
        self.parts = {(src[-1], src[1]) for src in record["sources"] if src[0] == "top"}

        def in_legs(monomial):
            return sorted(leg for leg in {self.leg(fields[variables[i][1]]) for i in monomials[monomial]
                                          if kind(i) not in ("leaf", "class", "piece")} if self.mask_of(leg))

        patterns, own, flat = (np.asarray(tables[name], dtype=np.int64).reshape(-1, 4) for name in ("patterns", "own", "flat"))
        self.counts_of = (len(patterns), len(own), len(flat))
        rows = np.concatenate([patterns, own, flat])
        outs = np.concatenate([np.asarray(sources, dtype=np.int64)[patterns[:, 0]],
                               np.asarray(out, dtype=np.int64)[np.concatenate([own[:, 0], flat[:, 0]])]])
        _, first = np.unique(rows[:, 3], return_index=True)
        legs_of = {m: in_legs(m) for m in rows[np.sort(first), 3].tolist()}
        distinct, inverse = np.unique(np.stack([rows[:, 3], outs, rows[:, 1]], axis=1), axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        distinct_legs = [legs_of[m] + [o] for m, o, _ in distinct.tolist()]
        distinct_names = [tuple(self._names(legs)) for legs in distinct_legs]
        self.object_names = [distinct_names[i] for i in inverse.tolist()]
        self.names = [list(names) for names in self.object_names[len(patterns) + len(own):]]
        self.name_list = sorted({name for names in distinct_names for name in names})
        name_number = {name: k for k, name in enumerate(self.name_list)}
        object_leg_start, object_leg = _spread(distinct_legs, inverse)
        object_name_start, object_name = _spread([[name_number[name] for name in names] for names in distinct_names], inverse)
        codes = {"leaf": 1, "class": 2, "piece": 1}
        kinds = [codes.get(v[0], 0) for v in variables]
        keys = [v[1] if v[0] == "class" else -1 for v in variables]


        self.structure = {
            "sizes": int64_flat([len(patterns), len(own), len(flat)]),
            "monomial_start": int64_flat(np.concatenate([[0], np.cumsum([len(m) for m in monomials])])),
            "monomial_variable": int64_flat([i for m in monomials for i in m]),
            "variable_kind": int64_flat(kinds), "variable_key": int64_flat(keys),
            "object_leg_start": int64_flat(object_leg_start), "object_leg": int64_flat(object_leg),
            "object_name_start": int64_flat(object_name_start), "object_name": int64_flat(object_name)}
        self._kind, self._functions_tables = kind, None

    @property
    def functions(self):
        if self._functions_tables is None:
            kind, variables = self._kind, self.record["variables"]
            has = np.array([kind(i) in self.PLACEHOLDERS for i in range(len(variables))], dtype=np.int64)
            starts = self.structure["monomial_start"]
            counts = np.add.reduceat(np.concatenate([has[self.structure["monomial_variable"]], [0]]), starts[:-1]) \
                if len(starts) > 1 else np.zeros(0, dtype=np.int64)
            self.placeholder_monomial = (counts * (np.diff(starts) > 0)) > 0
            self._functions_tables = self._functions(self.counts_of[1], self.counts_of[2], kind)
        return self._functions_tables

    def _functions(self, nown, nflat, kind):
        record, tables = self.record, self._tables
        monomials, nodes = record["monomials"], record["nodes"]
        own_rows, flat_rows = (np.asarray(tables[name], dtype=np.int64).reshape(-1, 4) for name in ("own", "flat"))
        first = np.cumsum([0, self.counts_of[0], nown, nflat])
        def functions(rows):
            if not len(rows):
                return int64_flat([]), int64_flat([]), int64_flat([0]), int64_flat([])
            _, head, inverse = np.unique(rows[:, [0, 3]], axis=0, return_index=True, return_inverse=True)
            rank = np.empty(len(head), dtype=np.int64)
            rank[np.argsort(head)] = np.arange(len(head))
            number = rank[inverse.reshape(-1)]
            order = np.argsort(number, kind="stable")
            start = np.concatenate([[0], np.cumsum(np.bincount(number, minlength=len(head)))])
            return number, order, start, np.sort(head)

        own_number, own_order, own_start, own_head = functions(own_rows)
        group_number, group_order, group_start, group_head = functions(flat_rows)
        placeholder = self.placeholder_monomial
        composing = placeholder[own_rows[own_head, 3]] if len(own_head) else np.zeros(0, dtype=bool)
        kept = own_rows[:, 1] >= 0 if len(own_rows) else np.zeros(0, dtype=bool)
        any_kept = np.bincount(own_number, weights=kept, minlength=len(own_head)) > 0
        composed = np.array([kind_ == "composed" for kind_, _ in nodes], dtype=bool)
        group_index = {(int(n), int(m)): g for g, (n, m) in enumerate(flat_rows[group_head][:, [0, 3]].tolist())}
        group_own = np.full(len(group_head), -1, dtype=np.int64)
        for os in np.nonzero(~composing)[0].tolist():
            node, monomial = own_rows[own_head[os], [0, 3]].tolist()
            group = group_index.get((node, monomial))
            if group is not None:
                group_own[group] = os
        dropped = composed[flat_rows[group_head, 0]] if len(group_head) else np.zeros(0, dtype=bool)
        hit = group_own >= 0
        group_own[hit] = np.where(dropped[hit] & ~any_kept[group_own[hit]], -1, group_own[hit])
        own_classes = own_order + int(first[1])
        group_classes = group_order + int(first[2])
        combos = {}
        if composing.any():
            child_nodes = np.asarray(tables["child_nodes"]).reshape(-1, 2)
            low = np.searchsorted(child_nodes[:, 0], own_head, side="left")
            high = np.searchsorted(child_nodes[:, 0], own_head, side="right")
            monomials_of = {}
            for n, m in group_index:
                monomials_of.setdefault(n, []).append(m)
            number = {tuple(sorted(m)): i for i, m in enumerate(monomials)}
            for os in np.nonzero(composing)[0].tolist():
                n, mu = int(own_rows[own_head[os], 0]), int(own_rows[own_head[os], 3])
                kids = child_nodes[low[os]:high[os], 1].tolist()
                state = [v for v in monomials[mu] if kind(v) not in self.PLACEHOLDERS]
                for ms in product(*[monomials_of.get(k, []) for k in kids]):
                    target = number.get(tuple(sorted(state + [v for m in ms for v in monomials[m]])))
                    if (n, target) in group_index:
                        combos.setdefault(group_index[n, target], []).append((os, [group_index[k, m] for k, m in zip(kids, ms)]))
        def piece(f):
            return own_classes[own_start[f]:own_start[f + 1]]
        has_own = group_own >= 0
        sizes = np.where(has_own, (own_start[1:] - own_start[:-1])[np.maximum(group_own, 0)] if len(own_head) else 0, 0)
        ends = np.cumsum(sizes)
        lead = np.repeat(own_start[np.maximum(group_own, 0)] - (ends - sizes), sizes) if len(own_head) else int64_flat([])
        alone_succ = own_classes[lead + np.arange(int(ends[-1]) if len(ends) else 0)] if len(lead) else int64_flat([])
        if combos:
            succ = []
            for g in range(len(group_head)):
                if g in combos:
                    parts = ([piece(group_own[g])] if has_own[g] else []) + [piece(f) for f, _ in combos[g]] + \
                        [group_classes[group_start[k]:group_start[k + 1]] for _, kids in combos[g] for k in kids]
                    succ.append(np.unique(np.concatenate(parts)))
                    sizes[g] = len(succ[-1])
                else:
                    succ.append(alone_succ[ends[g] - sizes[g]:ends[g]])
        else:
            succ = [alone_succ]
        flat_combos = [q for g in sorted(combos) for q in combos[g]]
        combo_count = np.zeros(len(group_head), dtype=np.int64)
        for g, qs in combos.items():
            combo_count[g] = len(qs)
        key_pole = np.concatenate([np.full(self.counts_of[0], -1, dtype=np.int64), own_rows[:, 1], flat_rows[:, 1]])
        key_power = np.concatenate([np.zeros(self.counts_of[0], dtype=np.int64), own_rows[:, 2], flat_rows[:, 2]])
        return {
            "rep_first": int64_flat(first), "group_of": int64_flat(group_number), "succ_start": int64_flat(np.concatenate([[0], np.cumsum(sizes)])),
            "succ": int64_flat(np.concatenate(succ + [int64_flat([])])), "group_start": int64_flat(group_start), "group_class": int64_flat(group_classes),
            "key_pole": int64_flat(key_pole), "key_power": int64_flat(key_power), "group_dropped": int64_flat(dropped), "group_own": group_own,
            "combo_start": int64_flat(np.concatenate([[0], np.cumsum(combo_count)])), "combo_own": int64_flat([os for os, _ in flat_combos]),
            "combo_child_start": int64_flat(np.concatenate([[0], np.cumsum([len(kids) for _, kids in flat_combos])])),
            "combo_child": int64_flat([k for _, kids in flat_combos for k in kids]),
            "own_start": int64_flat(own_start), "own_class": int64_flat(own_classes)}


    def multipole(self, mask):
        if mask not in self._multipoles:
            self._multipoles[mask] = "lam_" + "_".join(str(i + 1) for i in slots(mask))
        return self._multipoles[mask]

    def mask_leg(self, mask, parity):
        return self.leg_number[mask, None, parity]

    def leg(self, field):
        ell = field["multipole"]
        return self.leg_number[field["mask"], None if isinstance(ell, str) else ell, field["parity"]]

    def mask_of(self, leg):
        return self.legs[leg][0]

    def parity_of_leg(self, leg):
        return self.legs[leg][2]

    def space(self, leg, ells):
        mask, fixed, _ = self.legs[leg]
        ell = ells[self.multipole(mask)] if fixed is None else fixed
        return self.family.coupling_space(mask, ell)

    def restricted(self, leg):
        mask = self.mask_of(leg)
        return all(m & ~mask for m, _ in self.parts)

    def exists(self, leg, ell):
        if not self.restricted(leg):
            return True
        mask = self.mask_of(leg)
        parents = [self.family.parents[i] for i in range(self.family.order) if mask >> i & 1]
        return parity_of(parents, ell) == self.parity_of_leg(leg)

    def _names(self, legs):
        result = {self.multipole(self.mask_of(leg)) for leg in legs if self.legs[leg][1] is None}
        return sorted(name for name in result if name not in self.family.base)

    def _leg_of(self, leg_value, legs):
        space = leg_value.space
        mask = sum(1 << self.family.local_slot[slot] for slot in space.slots)
        for leg in legs:
            if self.mask_of(leg) == mask and self.legs[leg][1] in (None, space.ell):
                return leg
        return None

    def _tensor(self, value, legs, ells, space):
        if not value:
            return None
        ((block, components),) = value.blocks.items()
        mapped = [self._leg_of(leg, legs) for leg in block]
        if None in mapped or len(mapped) != len(legs):
            raise ValueError(f"The open legs {mapped} of a monomial's leaves differ from its entry legs {legs}")
        position = [legs.index(leg) for leg in mapped]
        ids = [space(leg, ells).component_ids() for leg in legs]
        return [components.get(tuple(alphas[p] for p in position), 0) for alphas in product(*ids)]

    def angular(self, record, monomial, ells, maps):
        value = self.family.angular(record, monomial, ells).map(SurdSum.to_acb)
        for i in record["monomials"][monomial]:
            var = record["variables"][i]
            tag = var[0]
            if tag in ("class", "image"):
                factor = maps.at((var[1], 0) if tag == "class" else (var[1], var[2]), ells)
                if factor is None:
                    return AngularValue(blocks={})
                value = value * factor
        return value


    def evaluate(self, kernels, wanted, threads):
        family, record = self.family, self.record
        variables = record["variables"]
        first = next(iter(kernels.values()))
        free = [name for name, _ in first.free]
        bit = {name: j for j, name in enumerate(free)}
        domains = dict(first.free)
        def column(data):
            return np.frombuffer(data, dtype=np.int64)
        masks = {}

        def mask(names):
            if names not in masks:
                masks[names] = sum(1 << bit[name] for name in names)
            return masks[names]

        sigmas = sorted({s for _, s in wanted})
        group = [family.group[s] for s in sigmas]
        place = {s: j for j, s in enumerate(sigmas)}
        flat_first = self.counts_of[0] + self.counts_of[1]
        legs_total = len(self.legs)
        functions = self.functions
        plan = class_plan(dict(self.structure, **{name: self._tables[name] for name in self.MAPPED},
                               group_of=functions["group_of"], succ_start=functions["succ_start"], succ=functions["succ"],
                               image=int64_flat([[self.image_leg(leg, sigma) for leg in range(legs_total)] for sigma in group]),
                               name_image=int64_flat([[bit.get(image_name(name, sigma), -1) for name in self.name_list]
                                                 for sigma in group]),
                               wanted=int64_flat([(flat_first + c, place[s]) for c, s in wanted])), len(sigmas), len(free), threads)
        multipoles = [self.multipole(mask) if fixed is None else None for mask, fixed, _ in self.legs]
        spaces = {}

        def space(leg, ells):
            key = (leg, ells[multipoles[leg]] if multipoles[leg] is not None else None)
            if key not in spaces:
                spaces[key] = self.space(leg, ells)
            return spaces[key]

        def physical(legs, ells):
            return all(self.exists(leg, ells[multipoles[leg]] if multipoles[leg] is not None else self.legs[leg][1])
                       for leg in legs)

        leaf_sigma, variable_start, leaf_variable, leg_start, leaf_leg = (
            column(plan[name]).tolist() for name in ("leaf_sigma", "leaf_variable_start", "leaf_variable", "leaf_leg_start", "leaf_leg"))
        leaf_mask, leaf_base, leaf_start, leaves = [], [], [], []
        nleaf = 0
        fields = record["fields"]
        imaged_variables, physical_tensors, piece_numbers = {}, {}, {}

        def image_variable(s, i):
            if (s, i) not in imaged_variables:
                var = variables[i]
                imaged_variables[s, i] = (self.image_leaf(record["leaves"][var[1]], group[s])
                                          if var[0] == "leaf" else self.image_piece(var, group[s]))
            return imaged_variables[s, i]

        for j, s in enumerate(leaf_sigma):
            chosen = leaf_variable[variable_start[j]:variable_start[j + 1]]
            data = [image_variable(s, i) for i in chosen if variables[i][0] == "leaf"]
            pieces = [image_variable(s, i) for i in chosen if variables[i][0] != "leaf"]
            legs = leaf_leg[leg_start[j]:leg_start[j + 1]]
            signature = (tuple(legs),
                         tuple((tuple(map(tuple, factors)), tuple(target)) for factors, target in data),
                         tuple((key, power, tuple(map(tuple, mu))) for _, key, power, mu in pieces))
            leaf_base.append(len(leaf_start))
            if signature in physical_tensors:
                previous = physical_tensors[signature]
                leaf_mask.append(leaf_mask[previous])
                leaf_start.extend(leaf_start[leaf_base[previous]:leaf_base[previous + 1]])
                continue
            physical_tensors[signature] = j
            names = set()
            for factors, target in data:
                names |= {l for _, l, _ in factors} | {target[1]}
            coordinates = []
            for key, power, mu in signature[2]:
                names |= {fields[y]["multipole"] for y, _ in mu} | {fields[key]["multipole"]}
                coordinate = key, power, tuple(sorted(mu))
                if coordinate not in piece_numbers:
                    piece_numbers[coordinate] = family.completion.piece_number(*coordinate)
                coordinates.append(piece_numbers[coordinate])
            names = sorted((name for name in names if isinstance(name, str) and name not in family.base), key=bit.get)
            leaf_mask.append(mask(tuple(names)))
            for values in product(*[domains[name] for name in reversed(names)]):
                ells = dict(family.base, **dict(zip(reversed(names), values)))
                if not physical(legs, ells):
                    leaf_start.append(-1)
                    continue
                if len(coordinates) == 1 and not data:
                    tensor = family.completion.piece_view(coordinates[0], ells, tuple(self.mask_of(leg) for leg in legs))
                    leaf_start.append(-1 if tensor is None else nleaf)
                    if tensor is not None:
                        view, size = tensor
                        leaves.append(view)
                        nleaf += size
                    continue
                value = family.bound_leaves(data, ells)
                if pieces:
                    value = value.map(SurdSum.to_acb) if data else None
                for number in coordinates:
                    piece = family.completion.bound_piece(number, ells)
                    if piece is None:
                        value = AngularValue(blocks={})
                        break
                    value = piece if value is None else value * piece
                tensor = self._tensor(value, legs, ells, space)
                leaf_start.append(-1 if tensor is None else nleaf)
                if tensor is not None:
                    leaves += [encode_acb(x.to_acb() if isinstance(x, SurdSum) else x) for x in tensor]
                    nleaf += len(tensor)
        leaf_base.append(len(leaf_start))
        leg_free, leg_dim_start, leg_dim = [-1] * legs_total, [0] * (legs_total + 1), []
        leg_spaces = []
        for leg in range(legs_total):
            leg_dim_start[leg] = len(leg_dim)
            name = multipoles[leg]
            if name is None:
                values = [self.legs[leg][1]]
            elif name in bit:
                values = domains[name]
                leg_free[leg] = bit[name]
            else:
                values = [family.base[name]] if name in family.base else []
            geometry = []
            for ell in values:
                sp = space(leg, {name: ell}) if self.exists(leg, ell) else None
                dimension = len(sp.component_ids()) if sp is not None else 0
                geometry.append(sp if dimension else None)
                leg_dim.append(dimension)
            leg_spaces.append(geometry)
        leg_dim_start[legs_total] = len(leg_dim)
        targets = column(plan["targets"]).tolist()
        self.counts = {"wanted": len(wanted), "objects": len(plan["object_sigma"]) // 8,
                       "entries": len(plan["entry_root"]) // 8,
                       "roots": len(plan["roots"]) // 8, "leaf_tensors": len(leaf_sigma), "leaf_values": nleaf,
                       "plan_seconds": dict(zip(("entries", "reach", "sets", "formed", "roots", "rest"),
                                                np.frombuffer(plan["seconds"], dtype=np.float64).tolist()))}
        poles = record["poles"]
        formed, report = class_maps([kernels[s].evaluator for s in sigmas],
                            dict(plan, leaf_mask=np.asarray(mask_words(leaf_mask, len(free)), dtype=np.uint64), leaf_base=int64_flat(leaf_base), leaf_start=int64_flat(leaf_start),
                                 mask_free=int64_flat(leg_free), mask_dim_start=int64_flat(leg_dim_start), mask_dim=int64_flat(leg_dim),
                                 label_kind=int64_flat([0 if name == "0" else 1 for name in poles]),
                                 **functions),
                            leaves, targets, threads)
        self.counts.update(report)
        object_leg_start, object_leg = column(plan["object_leg_start"]), column(plan["object_leg"])
        values, names_of, zeros = {}, {}, {}
        for (c, s), (positions, starts, balls), x in zip(wanted, formed, targets):
            names_of[c, s] = sorted(image_name(name, family.group[s]) for name in self.object_names[flat_first + c])
            stride, strides = 1, {}
            for name in sorted(names_of[c, s], key=bit.get):
                strides[name] = stride
                stride *= len(domains[name])
            legs = object_leg[object_leg_start[x]:object_leg_start[x + 1]].tolist()
            axes = [(strides.get(multipoles[leg], 1), leg_spaces[leg]) for leg in legs]
            values[c, s] = ClassInstances(axes, positions, starts, balls, zeros)
        return Maps(values, names_of, free, domains, first.ordinal)

    def image_leg(self, leg, sigma):
        mask, ell, parity = self.legs[leg]
        return self.leg_number[image_mask(mask, sigma), ell, parity]

    def image_piece(self, variable, sigma):
        _, key, power, mu = variable
        if all(i == j for i, j in enumerate(sigma)):
            return "piece", key, power, mu
        fields = self.record["fields"]

        def moved(k):
            return self._field_by_mask[image_mask(fields[k]["mask"], sigma), fields[k]["parity"]]

        return "piece", moved(key), power, sorted([moved(y), s] for y, s in mu)

    def image_leaf(self, leaf, sigma):
        def name(l):
            return image_name(l, sigma) if isinstance(l, str) else l
        factors, (mask, multipole, spin) = leaf
        return (sorted([image_mask(m, sigma), name(l), s] for m, l, s in factors),
                [image_mask(mask, sigma), name(multipole), spin])
