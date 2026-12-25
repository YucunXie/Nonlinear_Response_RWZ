from dataclasses import dataclass
from functools import reduce
from itertools import product
from math import prod
from operator import or_

import numpy as np
from flint import ctx

from numeric._engine import Engine, image_rules
from numeric.angular import SurdSum
from numeric.bank import PARITIES, TABLES, mask_words, slots as mask_slots
from numeric.classes import ClassMaps, Maps
from numeric.evaluate import Kernel, encode_acb, int64_flat
from numeric.gaussian import gaussian_rational


@dataclass
class MasterComponent:
    index: int
    names: dict
    block: int
    pole: int
    local: int
    combo: int
    channels: tuple


def field_data(family, slots):
    return tuple(family.parent_identity[family.local_slot[j]] for j in sorted(slots))


def signed_sums(nus):
    poles = {sum(nus, gaussian_rational(0))}
    for nu in nus:
        poles |= {pole - 2 * nu for pole in poles}
    return poles


def contour_structure(bank, parities):
    record, tables = bank.read(parities, "reduction", mapped=TABLES["reduction"])
    action, rules, masters = tables["action"], tables["rules"], tables["masters"]
    result = {}
    for bit, parity in enumerate(PARITIES):
        roots = rules[np.unique(action[action[:, 4] == bit, 0])]
        powers = roots[roots[:, 2] == -1, 3]
        order = int(powers.max()) + 1 if len(powers) else 0
        poles = {}
        for b, p in np.unique(masters[(masters[:, 3] >> bit & 1) != 0, :2], axis=0):
            poles.setdefault(b, set()).add(record["poles"][p])
        blocks = [(tuple(k for k, _ in record["blocks"][b][0] if k != "d"), names) for b, names in poles.items()]
        blocks.sort(key=lambda item: -len(item[0]))
        result[parity] = order, blocks
    return record["fields"], result


def contour_geometry(family, structure, all_subset_pole_norm):
    fields, by_parity = structure
    order, blocks = by_parity[family.parity]
    available, nearest = {}, None
    for keys, _ in blocks:
        for key in keys:
            if key not in available:
                name = fields[key]["multipole"]
                contexts = family.contexts((name,) if isinstance(name, str) else ())
                available[key] = any(family.allowed({"fields": fields}, key, ells) for ells in contexts)
        if all(available[key] for key in keys):
            if len(keys) == family.order:
                return order, all_subset_pole_norm
            nus = [family.frequency, *(family.subset_frequency(fields[key]["mask"]) for key in keys)]
            distance = min(k.norm for k in signed_sums(nus) if not k.is_zero)
            nearest = distance if nearest is None else min(nearest, distance)
    return order, nearest


class Images:
    def __init__(self, record):
        self.group = [tuple(sigma) for sigma in record["group"]]
        self.ordinal = {sigma: s for s, sigma in enumerate(self.group)}
        self.offset = np.cumsum([0] + [len(block) for block in record["blocks"]]).tolist()
        self.monomials = record["monomials"]
        self.representative, self.tau = record["representative"], record["tau"]

    def rules(self, tables, rows, sources):
        axis = tables["rules"][tables["rules"][:, 0] == 1]
        inverse_block = np.zeros(int(axis[:, 4].max()) + 1 if len(axis) else 0, dtype=np.int64)
        inverse_block[axis[:, 4]] = axis[:, 1]
        monomials = self.monomials

        def compose(s, t):
            left = self.group[s]
            return self.ordinal[tuple(left[i] for i in self.group[t])]

        out = image_rules({
            "block": int64_flat(tables["block_image"]),
            "state": int64_flat(tables["state_image"]),
            "offset": int64_flat(self.offset),
            "monomial_start": int64_flat(np.cumsum([0] + [len(m) for m in monomials])),
            "monomial_variable": int64_flat([v for m in monomials for v in m]),
            "rules": int64_flat(tables["rules"]),
            "terms": int64_flat(tables["terms"]),
            "entries": int64_flat(tables["entries"]),
            "inverse_block": inverse_block,
            "rows": int64_flat(rows),
        }, sources, len(self.group), compose, tables["variable_image"])

        def column(name, width):
            return np.frombuffer(out[name], dtype=np.int64).reshape(-1, width)

        start = np.frombuffer(out["monomial_start"], dtype=np.int64)
        variables = np.frombuffer(out["monomial_variable"], dtype=np.int64)
        monomials += [variables[a - start[0]:b - start[0]].tolist() for a, b in zip(start[:-1], start[1:])]
        return (column("rules", 5), column("terms", 7), column("entries", 5), column("rows", 5),
                np.frombuffer(out["reached"], dtype=np.int64).astype(bool))


class IntegralBank:
    def __init__(self, family, sources=True):
        self.family = family
        self.sources = sources
        reduction, tables, self.program = family.record("reduction")
        self.record = dict(reduction, monomials=list(reduction["monomials"]))
        self.images = Images(self.record)
        bit = PARITIES.index(family.parity)
        action = tables["action"]
        action = action[action[:, 4] == bit][:, (0, 1, 2, 3, 5)].tolist()
        self.classes = (family.classes if family.classes is not None else ClassMaps(family)) if any(
            var[0] in ("class", "image") for var in reduction["variables"]) else None
        self.blocks = reduction["blocks"]
        fields = reduction["fields"]
        self.parameters = []
        for block in self.blocks:
            names = {fields[key]["multipole"] for key, _ in block[0] if key != "d"}
            self.parameters.append(sorted(name for name in names if isinstance(name, str) and name not in family.base))
        self.poles = reduction["poles"]
        self.master_table = tables["masters"]
        self.master_rows = [tuple(row[:3]) for row in self.master_table.tolist()]
        reached = (self.master_table[:, 3] >> bit & 1).tolist()
        self.symbolic_masters = sum(reached)
        self._field_data, self._position = {}, {}
        self.instances = []
        channels_by_binding = {}
        for index, (block, pole, local) in enumerate(self.master_rows):
            if not reached[index]:
                continue
            for ells in family.contexts(self.parameters[block]):
                binding = block, tuple(ells[name] for name in self.parameters[block])
                if binding not in channels_by_binding:
                    channels_by_binding[binding] = self._channels(block, ells)
                for combo, channels in enumerate(channels_by_binding[binding]):
                    self.instances.append(MasterComponent(index, ells, block, pole, local, combo, channels))
        first, self.rows, self.masters = {}, [], []
        for component in self.instances:
            key = self.value_key(component)
            if key not in first:
                first[key] = len(self.masters)
                self.masters.append(component)
            self.rows.append(first[key])
        rules = tables["rules"].tolist()
        r0 = {b: r for r, (kind, b, p, power, _) in enumerate(rules) if kind == 1 and p == -1 and power == 0}
        blocks = sorted({component.block for component in self.masters})
        seeds = [(r0[self.images.representative[b]], self.images.tau[b], 0, 0, 0) for b in blocks]
        expanded, self.terms, self.entries, rows, reached = self.images.rules(tables, action + seeds, len(action))
        self.action = rows[:len(action)]
        self.r0rule = [-1] * len(self.blocks)
        for b, row in zip(blocks, rows[len(action):].tolist()):
            self.r0rule[b] = row[0]
        seeded = np.zeros(len(expanded), dtype=bool)
        seeded[[r for r in self.r0rule if r >= 0]] = True
        self.rules = expanded.copy()
        self.rules[seeded & ~reached, 4] = expanded[:, 4].max() + 1
        self.patterns, self.pole_values = self._patterns(blocks)
        self.space = family.space
        self.engine, self.depth = None, None

    def _patterns(self, blocks):
        family, fields = self.family, self.record["fields"]
        patterns, poles = [None] * len(self.blocks), {}
        for b in blocks:
            nus = [family.frequency if key == "d" else family.subset_frequency(fields[key]["mask"])
                   for key, _ in reversed(self.blocks[b][0])]
            poles.update(dict.fromkeys(signed_sums(nus)))
            patterns[b] = [encode_acb(nu.to_acb()) for nu in nus]
        return patterns, tuple(poles)

    def pole_position(self, component):
        pole = component.pole
        if pole not in self._position:
            self._position[pole] = gaussian_rational(0 if self.poles[pole] == "0" else 1)
        return self._position[pole]

    def value_key(self, component):
        fields, channel = [], 0
        for key, kind in self.blocks[component.block][component.local]:
            _, ell, parity, _, space = self.family.field(self.record, key, component.names)
            alpha = None
            if key != "d":
                alpha = component.channels[channel][1]
                channel += 1
            if space.slots not in self._field_data:
                self._field_data[space.slots] = field_data(self.family, space.slots)
            fields.append((self._field_data[space.slots], ell, parity, alpha, kind))
        return tuple(sorted(fields)), self.pole_position(component)

    def _channels(self, block, ells):
        fields = []
        for key, _ in self.blocks[block][0]:
            if key == "d":
                continue
            if not self.family.allowed(self.record, key, ells):
                return []
            identity, _, _, _, space = self.family.field(self.record, key, ells)
            fields.append((identity, space))
        sets = [space.component_ids() for _, space in fields]
        return [tuple((identity, alpha) for (identity, _), alpha in zip(fields, alphas)) for alphas in product(*sets)]

    def evaluate(self, points, depth):
        if self.depth != depth:
            kernel = Kernel(self.program, self.family, depth)
            tables, angular, masters, master_shifts, nalpha, mode_space, kernels = self._tables(kernel)
            evaluators = [kernels[s].evaluator if s in kernels else None for s in range(len(self.images.group))]
            self.engine = Engine(evaluators, tables, angular, masters, master_shifts, nalpha, mode_space, self.patterns, ctx.threads)
            self.depth = depth
        points = [encode_acb(k) for k in points]
        counts = self.engine.evaluate(points, ctx.threads)
        if self.classes and self.classes.counts:
            counts["class_maps"] = self.classes.counts
        return counts

    def _tables(self, kernel):
        family, record = self.family, self.record
        free = [name for name, _ in kernel.free]
        bit = {name: j for j, name in enumerate(free)}
        domains = dict(kernel.free)
        space_ids = {}

        def space_id(space):
            return space_ids.setdefault(space, len(space_ids))

        def mask(names):
            return sum(1 << bit[name] for name in names if name in bit)

        keys = sorted(key for key in record["fields"] if key != "d")
        field_id = {key: j for j, key in enumerate(keys)}
        field_free, field_start, ncomp, space = [], [], [], []
        for key in keys:
            name = record["fields"][key]["multipole"]
            field_free.append(bit.get(name, -1))
            field_start.append(len(ncomp))
            for value in (domains[name] if name in bit else [None]):
                ells = dict(family.base) if value is None else dict(family.base, **{name: value})
                if family.allowed(record, key, ells):
                    field_space = family.field(record, key, ells)[4]
                    ncomp.append(len(field_space.component_ids()))
                    space.append(space_id(field_space))
                else:
                    ncomp.append(0)
                    space.append(-1)
        field_start.append(len(ncomp))
        state_fields, state_start, block_start = [], [0], [0]
        for block in self.blocks:
            for state in block:
                state_fields += [field_id[key] for key, _ in state if key != "d"]
                state_start.append(len(state_fields))
            block_start.append(len(state_start) - 1)
        rules, terms, entries, action, smasters = self.rules, self.terms, self.entries, self.action, self.master_table

        monomials, variables = record["monomials"], record["variables"]
        class_names = self.classes.names if self.classes else None
        variable_mask = [mask(family.variable_names(record, i, class_names)) for i in range(len(variables))]
        variable_leaf = [var[0] in ("leaf", "class", "image") for var in variables]
        monomial_mask = [reduce(or_, (variable_mask[i] for i in monomial), 0) for monomial in monomials]
        monomial_leaf = [any(variable_leaf[i] for i in monomial) for monomial in monomials]
        mode_space = self.space
        angular_instance, instance_block, block_leg, block_value = [-1] * len(monomials), [0], [0], []
        sparse_start, sparse_count, binding_index = [-1] * len(monomials), [0] * len(monomials), []
        leg_space, leg_variance, leg_dim, values = [], [], [], []
        nvalues = 0
        used = np.unique(np.concatenate([terms[:, 4], action[:, 2]])).tolist()
        wanted = {(var[1], 0) if var[0] == "class" else (var[1], var[2])
                  for m in used for i in monomials[m]
                  for var in [variables[i]] if var[0] in ("class", "image")}
        source = family.source_classes() if self.sources else set()
        perms = set(terms[:, 6].tolist()) | set(entries[:, 4].tolist())
        kernels = {**family.kernels(self.program, kernel.depth, ({s for _, s in wanted | source} | perms) - {0}), 0: kernel}
        maps = self.classes.evaluate(kernels, sorted(wanted | source), ctx.threads) if wanted | source else None
        if family._completion is not None:
            family.delta_pieces = family._completion.top_delta_pieces()
        family._completion = None
        family._records.pop("stage", None)
        family.maps = (Maps({c: maps.values[c] for c in source}, {c: maps.names[c] for c in source},
                            maps.free, maps.domains) if source else None)
        for m in used:
            if not monomial_leaf[m]:
                continue
            single = None
            if len(monomials[m]) == 1:
                var = variables[monomials[m][0]]
                if var[0] in ("class", "image"):
                    single = (var[1], 0) if var[0] == "class" else (var[1], var[2])
            angular_instance[m] = len(instance_block) - 1
            if single is not None:
                inst = maps.values[single]
                sparse_start[m] = len(binding_index)
                for index, spaces, start, stop in inst.live_items():
                    if stop == start:
                        continue
                    legs, dims, order = maps.ordered_layout(spaces)
                    binding_index.append(index)
                    block_value.append(nvalues)
                    for leg, dim in zip(legs, (dims[o] for o in order)):
                        leg_space.append(space_id(leg.space))
                        leg_variance.append(0 if leg.variance == "in" else 1)
                        leg_dim.append(dim)
                    block_leg.append(len(leg_space))
                    view = inst.balls.view(start, dims, order)
                    values.append(view)
                    nvalues += stop - start
                    instance_block.append(len(block_leg) - 1)
                sparse_count[m] = len(binding_index) - sparse_start[m]
                continue
            bits = mask_slots(monomial_mask[m])
            for x in range(prod(len(domains[free[j]]) for j in bits)):
                ells, index = dict(family.base), x
                for j in bits:
                    size = len(domains[free[j]])
                    ells[free[j]] = domains[free[j]][index % size]
                    index //= size
                for legs, components in self._angular(m, ells, maps).blocks.items():
                    if not components:
                        continue
                    block_value.append(nvalues)
                    for leg in legs:
                        leg_space.append(space_id(leg.space))
                        leg_variance.append(0 if leg.variance == "in" else 1)
                        leg_dim.append(len(leg.space.component_ids()))
                    block_leg.append(len(leg_space))
                    for alphas in product(*[leg.space.component_ids() for leg in legs]):
                        values.append(encode_acb(components.get(alphas, 0)))
                        nvalues += 1
                instance_block.append(len(block_leg) - 1)
        tables = {
            "field_free": int64_flat(field_free), "field_start": int64_flat(field_start),
            "ncomp": int64_flat(ncomp), "space": int64_flat(space),
            "state_fields": int64_flat(state_fields), "state_start": int64_flat(state_start),
            "block_start": int64_flat(block_start),
            "block_mask": np.asarray(mask_words((mask(names) for names in self.parameters), len(free)), dtype=np.uint64),
            "rule_kind": int64_flat(rules[:, 0]), "rule_block": int64_flat(rules[:, 1]),
            "rule_pole": int64_flat(rules[:, 2]),
            "rule_inverse": int64_flat(rules[:, 4]), "rule_power": int64_flat(rules[:, 3]),
            "r0_rule": int64_flat(self.r0rule),
            "term_start": int64_flat(np.searchsorted(terms[:, 0], np.arange(len(rules) + 1))),
            "term_target": int64_flat(terms[:, 1]), "term_row": int64_flat(terms[:, 2]),
            "term_column": int64_flat(terms[:, 3]), "term_monomial": int64_flat(terms[:, 4]),
            "term_root": int64_flat(terms[:, 5]), "term_perm": int64_flat(terms[:, 6]),
            "entry_start": int64_flat(np.searchsorted(entries[:, 0], np.arange(int(rules[:, 4].max()) + 2))),
            "entry_row": int64_flat(entries[:, 1]), "entry_column": int64_flat(entries[:, 2]),
            "entry_root": int64_flat(entries[:, 3]), "entry_perm": int64_flat(entries[:, 4]),
            "action_rule": int64_flat(action[:, 0]), "action_local": int64_flat(action[:, 1]),
            "action_monomial": int64_flat(action[:, 2]), "action_root": int64_flat(action[:, 3]),
            "smaster_block": int64_flat(smasters[:, 0]), "smaster_pole": int64_flat(smasters[:, 1]),
            "smaster_local": int64_flat(smasters[:, 2]),
            "monomial_mask": np.asarray(mask_words(monomial_mask, len(free)), dtype=np.uint64),
            "monomial_leaf": int64_flat(monomial_leaf),
            "angular_instance": int64_flat(angular_instance), "sparse_start": int64_flat(sparse_start),
            "sparse_count": int64_flat(sparse_count), "binding_index": int64_flat(binding_index),
            "instance_block": int64_flat(instance_block), "block_leg": int64_flat(block_leg),
            "block_value": int64_flat(block_value), "leg_space": int64_flat(leg_space),
            "leg_variance": int64_flat(leg_variance), "leg_dim": int64_flat(leg_dim),
        }
        masters = [(component.index, component.combo,
                    *[kernel.ordinal[name][component.names[name]] if name in component.names else -1 for name in free], row)
                   for component, row in zip(self.instances, self.rows)]
        master_shifts = [encode_acb((1 - self.pole_position(m)).to_acb()) for m in self.masters]
        return tables, values, masters, master_shifts, len(mode_space.component_ids()), space_id(mode_space), kernels

    def _angular(self, m, ells, maps):
        if self.classes:
            return self.classes.angular(self.record, m, ells, maps)
        return self.family.angular(self.record, m, ells).map(SurdSum.to_acb)
