from itertools import accumulate, product
from math import prod

import numpy as np
from flint import acb, ctx

from numeric._completion import run as _run
from numeric.angular import AngularValue, Leg, parity_of
from numeric.bank import partition_masks, slots as bits
from numeric.evaluate import Kernel, decode_acb, encode_acb

SQ, SP, SOBJ, SINT = range(4)
KPOLY, KR, KS = range(3)
OBJECT_KIND = {"S": 0, "D": 1}
STEP_WIDTH = 6


class Stage:
    def __init__(self, family, threads=None):
        self.family = family
        self.threads = ctx.threads if threads is None else threads
        self.record, self.tables, self.program = family.record("stage")
        self.result = None
        self._set_start = {}
        self._piece_geometry = {}
        self._piece_values = {}


    def _fields(self):
        family, record = self.family, self.record
        self.keys = list(record["fields"])
        self.info = [record["fields"][k] for k in self.keys]
        self.index = {k: i for i, k in enumerate(self.keys)}
        order = sorted(range(len(self.keys)), key=lambda i: (bits(self.info[i]["mask"]), self.info[i]["parity"],
                                                             str(self.info[i]["multipole"])))
        self.rank = [0] * len(self.keys)
        for r, i in enumerate(order):
            self.rank[i] = r
        self.n = family.order
        self.full = (1 << self.n) - 1
        self.top_field = next(i for i, f in enumerate(self.info)
                              if f["mask"] == self.full and f["parity"] == family.parity)
        self.top_pinf = record["loops"][self.keys[self.top_field]]
        self.kernels = {}
        free = [name for name, _ in self.kernel(0).free]
        others = sorted({f["multipole"] for f in self.info if isinstance(f["multipole"], str)
                         and f["multipole"] not in family.base and f["multipole"] not in free})
        self.names = free + others
        self.name_ordinal = {name: j for j, name in enumerate(self.names)}
        self.domain = {name: list(family.domain(name)) for name in self.names}
        self.allowed = []
        for f in self.info:
            local = bits(f["mask"])
            multipole = f["multipole"]
            if f["order"] == 1:
                choices = [family.base[multipole]]
            elif f["mask"] == self.full:
                choices = [family.ell] if f["parity"] == family.parity else []
            elif isinstance(multipole, str):
                choices = self.domain[multipole]
            else:
                choices = [multipole]
            allowed = []
            for J in choices:
                space = self.space(f["mask"], J)
                if space.component_ids() and parity_of([family.parents[i] for i in local], J) == f["parity"]:
                    allowed.append((J, len(space.component_ids())))
            self.allowed.append(allowed)
        self.nu = [family.subset_frequency(f["mask"]) for f in self.info]
        self.allowed_ordinal = [{ell: j for j, (ell, _) in enumerate(values)} for values in self.allowed]
        self.dimension_prefix = [tuple(accumulate((dim for _, dim in values), initial=0))
                                 for values in self.allowed]
        self.monomials_by_mask = {}
        self.members, self.radiative = {}, {}
        for i in order:
            field = self.info[i]
            self.members.setdefault(field["mask"], []).append(i)
            if isinstance(field["multipole"], str) and field["mask"] != self.full:
                self.radiative.setdefault(field["mask"], []).append(i)

    def space(self, mask, J):
        return self.family.coupling_space(mask, J)

    def kernel(self, s):
        if s not in self.kernels:
            sigma = tuple(self.record["group"][s])
            self.kernels[s] = Kernel(self.program, self.family, 0, None if s == 0 else sigma)
        return self.kernels[s]

    def mon(self, mask):
        if mask not in self.monomials_by_mask:
            sets = {tuple(sorted(choice, key=self.rank.__getitem__))
                    for blocks in partition_masks(mask)
                    for choice in product(*(self.radiative.get(b, ()) for b in blocks))}
            self.monomials_by_mask[mask] = sorted(sets, key=lambda s: (len(s), [self.rank[i] for i in s]))
        return self.monomials_by_mask[mask]

    def layout(self, out, sets):
        key = (out, tuple(sets))
        if key not in self.layout_of:
            self.layout_of[key] = len(self.layouts)
            self.layouts.append(key)
        return self.layout_of[key]

    def _binding_geometry(self, layout, set_index, multipoles):
        key = layout, set_index, multipoles
        if key in self._piece_geometry:
            return self._piece_geometry[key]
        out, sets = self.layouts[layout]
        fields = sets[set_index] + (out,)
        if layout not in self._set_start:
            sizes = ((1 << len(group)) * prod(self.dimension_prefix[f][-1] for f in group + (out,))
                     for group in sets)
            self._set_start[layout] = tuple(accumulate(sizes, initial=0))
        before, width = 0, 1
        for field, ell in zip(fields, multipoles):
            digit = self.allowed_ordinal[field].get(ell)
            if digit is None:
                self._piece_geometry[key] = None
                return None
            prefix = self.dimension_prefix[field]
            before = before * prefix[-1] + width * prefix[digit]
            width *= prefix[digit + 1] - prefix[digit]
        offset = self._set_start[layout][set_index] + (1 << len(sets[set_index])) * before
        spaces = [self.space(self.info[f]["mask"], ell) for f, ell in zip(fields, multipoles)]
        legs = [Leg(sp, "in") for sp in spaces[:-1]] + [Leg(spaces[-1], "out")]
        axes = tuple(sp.component_ids() for sp in [spaces[-1], *spaces[:-1]])
        geometry = self._piece_geometry[key] = (offset, width, legs, axes)
        return geometry


    def _records(self):
        record, tables = self.record, self.tables
        variables, monomials, poles = record["variables"], record["monomials"], record["poles"]
        self.layouts, self.layout_of = [], {}
        self.field_layout = {}
        for i, f in enumerate(self.info):
            if f["order"] >= 2:
                self.field_layout[i] = self.layout(i, self.mon(f["mask"]))
        self.pieces, self.piece_names = [], {}
        set_number = {}
        for (variable,) in tables["pieces"].tolist():
            _, key, power, mu = variables[variable]
            x = self.index[key]
            ordered = sorted(((self.index[y], kind) for y, kind in mu), key=lambda v: self.rank[v[0]])
            fields = tuple(f for f, _ in ordered)
            state = sum(1 << j for j, (_, kind) in enumerate(ordered) if kind == "p")
            layout = self.field_layout[x]
            if layout not in set_number:
                set_number[layout] = {group: j for j, group in enumerate(self.layouts[layout][1])}
            s = set_number[layout][fields]
            if (layout, s) not in self.piece_names:
                self.piece_names[layout, s] = tuple(self.info[f]["multipole"] for f in fields + (x,))
            self.pieces.append((x, power, layout, s, state, tuple(tuple(m) for m in mu)))
        self.piece_index = {(p[0], p[1], tuple(sorted(p[5]))): i for i, p in enumerate(self.pieces)}

        names = [tuple(r) for r in record["records"]]
        rows = {}
        for rec, monomial, pole, power, sigma, root in tables["terms"].tolist():
            rows.setdefault(rec, {}).setdefault(monomial, []).append((pole, power, sigma, root))
        kinds = [KR if p == "0" else KS for p in poles]
        self.records, self.record_of, self.roots = [], {}, {}
        for rec, (key, name) in enumerate(names):
            x = self.index[key]
            rests = []
            for monomial, terms in rows.get(rec, {}).items():
                encoded = [(KPOLY if pole < 0 else kinds[pole], power, self.root(sigma, root))
                           for pole, power, sigma, root in terms]
                rests.append(self.rest(monomials[monomial], encoded, x))
            self.record_of[key, name] = len(self.records)
            self.records.append((x, rests))

    def root(self, sigma, root):
        key = (sigma, root)
        if key not in self.roots:
            self.roots[key] = len(self.roots)
        return self.roots[key]

    def rest(self, monomial, terms, out):
        variables, leaves_data = self.record["variables"], self.record["leaves"]
        leaves, vars_ = [], []
        for v in monomial:
            var = variables[v]
            tag = var[0]
            if tag == "leaf":
                leaf_idx = var[1]
                leaves.append((tuple(map(tuple, leaves_data[leaf_idx][0])), tuple(leaves_data[leaf_idx][1])))
            elif tag in ("q", "p"):
                vars_.append((self.index[var[1]], SP if tag == "p" else SQ, None, 0))
            elif tag == "obj":
                _, key, obj_name, j = var
                vars_.append((self.index[key], SOBJ, (self.index[key], obj_name), j))
            else:
                raise ValueError(f"unexpected variable {var} in stage record")
        internal = []
        if leaves:
            targets = {(t[0], t[1]) for _, t in leaves}
            factors = {(m, l) for fs, _ in leaves for m, l, _ in fs}
            open_masks = {m for m, l in factors - targets}
            internal = sorted({l for m, l in targets & factors if isinstance(l, str)})
            legs = sorted((v for v in vars_ if self.info[v[0]]["mask"] in open_masks),
                          key=lambda v: self.rank[v[0]])
        else:
            legs = vars_
        slots = [(f, k, o, j, -1) for f, k, o, j in legs]
        slots += [(-1, SINT, None, 0, self.name_ordinal[l]) for l in internal]
        return {"slots": slots, "leaves": tuple(sorted(leaves)), "terms": terms, "out": out}

    def _objects(self):
        record, tables = self.record, self.tables
        names = record["objects"]
        ranges = {(field, names[obj]): (low, high) for field, obj, low, high in tables["ranges"].tolist()}
        derivatives = {}
        for field, obj, derivative, low, high in record["derivative_ranges"]:
            derivatives.setdefault((field, names[obj]), []).append((derivative, low, high))
        ends = {self.record_of[self.keys[i], "R"] for i in range(len(self.keys))
                if (self.keys[i], "R") in self.record_of and self.keys[i] in record["loops"]}
        ends |= {self.record_of[self.keys[y], name] for y, name in set(ranges) | set(derivatives)
                 if OBJECT_KIND.get(name, 2) == 2}
        jmax = {}
        for rec in ends:
            for rest in self.records[rec][1]:
                for _, kind, o, j, _ in rest["slots"]:
                    if kind == SOBJ:
                        jmax[o] = max(jmax.get(o, 0), j)
        for obj, entries in derivatives.items():
            jmax[obj] = max(jmax.get(obj, 0), max(row[0] for row in entries))
        self.objects, self.object_rows = {}, []
        for y, name in sorted(set(ranges) | set(jmax) | set(derivatives)):
            kind = OBJECT_KIND.get(name, 2)
            used = (y, name) in ranges or (y, name) in derivatives
            rec = self.record_of[self.keys[y], name] if kind == 2 and used else -1
            lo, hi = ranges.get((y, name), (1, 0))
            self.objects[y, name] = len(self.object_rows)
            self.object_rows.append((y, kind, self.field_layout[y], rec, jmax.get((y, name), 0), (lo, hi), int(used)))
        self.derivative_ranges = [value for obj, entries in derivatives.items()
                                  for row in entries for value in (self.objects[obj], *row)]


    def leaf_offset(self, leaves, legs, out, ells, cache, leaf_values):
        names = sorted({l for leaf in leaves for l in [t[1] for t in leaf[0]] + [leaf[1][1]] if isinstance(l, str)})
        bound = ("bound", leaves, tuple((l, ells[l]) for l in names))
        key = ("offset", bound, tuple(self.info[f]["mask"] for f in legs), out)
        if key in cache:
            return cache[key]
        if bound not in cache:
            cache[bound] = self.family.bound_leaves([[list(map(list, fs)), list(t)] for fs, t in leaves], ells)
        value = cache[bound]
        if not value:
            cache[key] = -1
            return -1
        (signature, block), = value.blocks.items()
        outs = [i for i, leg in enumerate(signature) if leg.variance == "out"]
        inputs = {leg.space.slots: i for i, leg in enumerate(signature) if leg.variance == "in"}
        order = [inputs[tuple(sorted(self.family.slots[i] for i in bits(self.info[f]["mask"])))] for f in legs]
        positions = [outs[0]] + order
        places = {i: {alpha: n for n, alpha in enumerate(signature[i].space.component_ids())} for i in positions}
        tensor = [acb(0)] * prod(len(places[i]) for i in positions)
        for alphas, number in block.items():
            at = 0
            for i in positions:
                at = at * len(places[i]) + places[i][alphas[i]]
            tensor[at] = number.to_acb()
        offset = len(leaf_values)
        leaf_values.extend(encode_acb(x) for x in tensor)
        cache[key] = offset
        return offset

    def _identical_fields(self, masks):
        groups = {}
        for mask in masks:
            if mask == self.full:
                continue
            slots = tuple(sorted(bits(mask), key=self.family.slots.__getitem__))
            data = tuple(self.family.parent_identity[j] for j in slots)
            groups.setdefault(data, []).append((mask, slots))
        fields = [-1] * len(self.keys)
        objects = [-1] * len(self.object_rows)
        rungs = {}
        rows = iter(self.derivative_ranges)
        for o, j, lo, hi in zip(rows, rows, rows, rows):
            rungs.setdefault(o, []).append((j, lo, hi))
        by_field = {}
        for (y, name), o in self.objects.items():
            by_field.setdefault(y, []).append((name, o))

        def representative(seen, key, i):
            previous = seen.setdefault(key, i)
            return previous if previous != i else -1

        for equivalent in groups.values():
            if len(equivalent) < 2:
                continue
            field_seen, object_seen = {}, {}
            for mask, slots in equivalent:
                local = {slot: j for j, slot in enumerate(slots)}
                frequencies = tuple(self.family.subset_frequency(sum(1 << slots[j] for j in bits(sub)))
                                    for sub in range(1, 1 << len(slots)))
                legs, layouts = {}, {}

                def leg(y):
                    if y not in legs:
                        row = self.info[y]
                        location = tuple(sorted(local[j] for j in bits(row["mask"])))
                        fixed = None if isinstance(row["multipole"], str) else row["multipole"]
                        legs[y] = location, row["parity"], fixed, tuple(self.allowed[y])
                    return legs[y]

                def layout(i):
                    if i not in layouts:
                        out, sets = self.layouts[i]
                        layouts[i] = frequencies, leg(out), tuple(tuple(map(leg, part)) for part in sets)
                    return layouts[i]

                for y in self.members[mask]:
                    windows = {}
                    for name, o in by_field.get(y, ()):
                        _, _, shape, _, jmax, powers, used = self.object_rows[o]
                        span = jmax, powers, used, tuple(sorted(rungs.get(o, ())))
                        windows[name] = span
                        objects[o] = representative(object_seen, (layout(shape), name, span), o)
                    if self.keys[y] in self.record["loops"]:
                        pinf = self.record["loops"][self.keys[y]]
                        shape = layout(self.field_layout[y]), pinf, windows.get("S"), windows.get("D")
                        fields[y] = representative(field_seen, shape, y)
        return {"field_alias": fields, "object_alias": objects}

    def _root_support(self, fname, starts, ordinals):
        domains = [tuple(range(len(self.domain[name]))) for name in self.names]
        geometry = [tuple(ordinals[a:b]) for a, b in zip(starts, starts[1:])]
        supports, layouts = {}, {}

        def support(legs):
            if legs not in layouts:
                bound = {}
                for field in legs:
                    if field < 0:
                        bound.pop(-field - 1, None)
                    elif not geometry[field]:
                        layouts[legs] = None
                        return None
                    elif fname[field] >= 0:
                        name = fname[field]
                        if geometry[field] == domains[name]:
                            bound.pop(name, None)
                        else:
                            bound[name] = geometry[field]
                layouts[legs] = tuple(sorted(bound.items()))
            return layouts[legs]

        def add(root, choice):
            if root < 0 or choice is None:
                return
            if root not in supports:
                supports[root] = choice
            elif choice != supports[root] and supports[root]:
                old = dict(supports[root])
                merged = []
                for name, values in choice:
                    if name in old:
                        both = tuple(sorted(set(old[name]).union(values)))
                        if both != domains[name]:
                            merged.append((name, both))
                supports[root] = tuple(merged)

        for out, rests in self.records:
            for rest in rests:
                legs = tuple(-name - 1 if kind == SINT else f for f, kind, _, _, name in rest["slots"]) + (out,)
                choice = support(legs)
                for _, _, root in rest["terms"]:
                    add(root, choice)

        patterns = dict.fromkeys(supports.values())
        ids = {pattern: i for i, pattern in enumerate(patterns)}
        first, names, starts, digits = [0], [], [0], []
        for pattern in patterns:
            for name, values in pattern:
                names.append(name)
                digits.extend(values)
                starts.append(len(digits))
            first.append(len(names))
        return {"root_support": [ids[supports[r]] if r in supports else -1 for r in range(len(self.roots))],
                "support_first": first, "support_name": names, "support_start": starts, "support_digit": digits}

    def problem(self):
        self._fields()
        self._records()
        self._objects()
        nfields = len(self.keys)
        by_kernel = {}
        for (sigma, root), number in self.roots.items():
            by_kernel.setdefault(sigma, []).append((number, root))
        root_kernels = [(self.kernel(sigma).evaluator, np.array([r for _, r in rows], dtype=np.int64),
                         np.array([number for number, _ in rows], dtype=np.int64))
                        for sigma, rows in by_kernel.items()]
        allowed_start, aJ, adim, adom, fname = [0], [], [], [], []
        domain_ordinals = {name: {ell: j for j, ell in enumerate(domain)} for name, domain in self.domain.items()}
        for i in range(nfields):
            name = self.info[i]["multipole"]
            for J, dim in self.allowed[i]:
                aJ.append(J)
                adim.append(dim)
                adom.append(domain_ordinals[name][J] if name in self.domain else -1)
            allowed_start.append(len(aJ))
            fname.append(self.name_ordinal.get(name, -1))
        domain_start, domain_J = [0], []
        for name in self.names:
            domain_J.extend(self.domain[name])
            domain_start.append(len(domain_J))
        layout_out, layout_set_start, set_k, set_field_start, set_field = [], [0], [], [0], []
        for out, sets in self.layouts:
            layout_out.append(out)
            for fields in sets:
                set_k.append(len(fields))
                set_field.extend(fields)
                set_field_start.append(len(set_field))
            layout_set_start.append(len(set_k))
        record_rest_start = [0]
        rest_identity, slot_start, slot_field, slot_kind, slot_object, slot_derivative, slot_name = \
            [], [0], [], [], [], [], []
        leaf_start, leaf_offset, leaf_values = [0], [], []
        term_start, term_kind, term_m, term_root = [0], [], [], []
        cache = {}
        for out, rests in self.records:
            for rest in rests:
                for field, kind, obj, j, name in rest["slots"]:
                    slot_field.append(field)
                    slot_kind.append(kind)
                    slot_object.append(self.objects.get(obj, -1) if kind == SOBJ else -1)
                    slot_derivative.append(j)
                    slot_name.append(name)
                slot_start.append(len(slot_field))
                identity = not rest["leaves"]
                rest_identity.append(int(identity))
                if not identity:
                    legs = [s[0] for s in rest["slots"] if s[1] != SINT]
                    radix = [range(len(self.domain[self.names[s[4]]])) if s[1] == SINT else range(len(self.allowed[s[0]]))
                             for s in rest["slots"]] + [range(len(self.allowed[out]))]
                    for digits in product(*radix):
                        ells = dict(self.family.base)
                        for s, d in zip(rest["slots"], digits):
                            if s[1] == SINT:
                                ells[self.names[s[4]]] = self.domain[self.names[s[4]]][d]
                            elif isinstance(self.info[s[0]]["multipole"], str):
                                ells[self.info[s[0]]["multipole"]] = self.allowed[s[0]][d][0]
                        if isinstance(self.info[out]["multipole"], str):
                            ells[self.info[out]["multipole"]] = self.allowed[out][digits[-1]][0]
                        leaf_offset.append(self.leaf_offset(rest["leaves"], legs, out, ells, cache, leaf_values))
                leaf_start.append(len(leaf_offset))
                for kind, m, root in rest["terms"]:
                    term_kind.append(kind)
                    term_m.append(m)
                    term_root.append(root)
                term_start.append(len(term_kind))
            record_rest_start.append(len(slot_start) - 1)
        loops = self.record["loops"]
        masks = sorted(self.members, key=lambda m: (m.bit_count(), m))
        groups, group_fields, steps = [], [], []
        for mask in masks:
            members = self.members[mask]
            step_from = len(steps) // STEP_WIDTH
            for i in members:
                key = self.keys[i]
                if key not in loops:
                    continue
                steps += [i, self.field_layout[i], self.record_of[key, "R"], loops[key],
                          self.objects.get((i, "S"), -1), self.objects.get((i, "D"), -1)]
            fields_from = len(group_fields)
            group_fields += members
            groups += [step_from, len(steps) // STEP_WIDTH, fields_from, len(group_fields)]
        rows = self.object_rows
        return {
            "prec": ctx.prec, "threads": self.threads, "fields": nfields,
            "field_rank": self.rank, "field_name": fname,
            "field_source": [self.objects.get((i, "S"), -1) for i in range(nfields)],
            "allowed_start": allowed_start, "allowed_J": aJ, "allowed_dim": adim, "allowed_domain": adom,
            "field_nu": [encode_acb(v.to_acb()) for v in self.nu],
            "domain_start": domain_start, "domain_J": domain_J,
            "layout_out": layout_out, "layout_set_start": layout_set_start, "set_k": set_k,
            "set_field_start": set_field_start, "set_field": set_field,
            "record_rest_start": record_rest_start, "rest_identity": rest_identity,
            "slot_start": slot_start, "slot_field": slot_field, "slot_kind": slot_kind,
            "slot_object": slot_object, "slot_derivative": slot_derivative, "slot_name": slot_name,
            "leaf_start": leaf_start, "leaf_offset": leaf_offset, "leaf_values": leaf_values,
            "term_start": term_start, "term_kind": term_kind, "term_m": term_m, "term_root": term_root,
            "roots": len(self.roots), "root_kernels": root_kernels,
            **self._root_support(fname, allowed_start, adom),
            **self._identical_fields(masks),
            "object_field": [r[0] for r in rows], "object_kind": [r[1] for r in rows], "object_layout": [r[2] for r in rows],
            "object_record": [r[3] for r in rows], "object_jmax": [r[4] for r in rows],
            "object_range": [x for r in rows for x in r[5]], "object_used": [r[6] for r in rows],
            "object_derivative_ranges": self.derivative_ranges,
            "groups": groups, "group_fields": group_fields, "steps": steps,
        }


    def run(self):
        if self.result is None:
            result = _run(self.problem())
            self.values = {(field, power): values for field, power, values in result["pieces"]}
            self.result = True
            self.record = self.tables = self.program = self.kernels = None
            for attr in ("records", "objects", "roots", "derivative_ranges", "monomials_by_mask"):
                if hasattr(self, attr):
                    delattr(self, attr)
        return self.result

    def piece(self, key, power, mu, ells):
        return self.bound_piece(self.piece_number(key, power, mu), ells)

    def piece_number(self, key, power, mu):
        self.run()
        return self.piece_index[self.index[key], power, tuple(sorted(tuple(m) for m in mu))]

    def piece_view(self, number, ells, masks):
        x, power, layout, s, state, _ = self.pieces[number]
        multipoles = tuple(ells[name] if isinstance(name, str) else name for name in self.piece_names[layout, s])
        geometry = self._binding_geometry(layout, s, multipoles)
        if geometry is None:
            return None
        offset, width, _, axes = geometry
        values = self.values[x, power]
        start = offset + state * width
        if values.is_zero_slice(start, width):
            return None
        fields = (x,) + self.layouts[layout][1][s]
        locations = {self.info[f]["mask"]: j for j, f in enumerate(fields)}
        order = tuple(locations[mask] for mask in masks)
        shape = tuple(map(len, axes))
        return values.view(start, shape, order), width

    def bound_piece(self, number, ells):
        x, power, layout, s, state, _ = self.pieces[number]
        multipoles = tuple(ells[name] if isinstance(name, str) else name for name in self.piece_names[layout, s])
        binding = number, multipoles
        if binding in self._piece_values:
            return self._piece_values[binding]
        geometry = self._binding_geometry(layout, s, multipoles)
        if geometry is None:
            return None
        offset, width, legs, axes = geometry
        values = self.values[x, power]
        start = offset + state * width
        components = {indices[1:] + indices[:1]: decode_acb(values[start + i])
                      for i, indices in enumerate(product(*axes))}
        value = self._piece_values[binding] = AngularValue(legs, components)
        return value

    def top_delta_pieces(self):
        from numeric.modes import ModeKey

        self.run()
        if self.top_pinf < 0:
            return {}
        x = self.top_field
        layout = self.field_layout[x]
        _, sets = self.layouts[layout]
        family = self.family
        result = {}
        for p in range(self.top_pinf + 2):
            values = self.values[x, p]
            terms = []
            for set_index, group in enumerate(sets):
                k = len(group)
                in_choices = [[J for J, _ in self.allowed[f]] for f in group]
                for in_ells in product(*in_choices):
                    geom = self._binding_geometry(layout, set_index, in_ells + (family.ell,))
                    if geom is None:
                        continue
                    offset, width, _, axes = geom
                    keys = tuple(
                        ModeKey(tuple(sorted(family.slots[b] for b in bits(self.info[f]["mask"]))),
                                ell, self.info[f]["parity"])
                        for f, ell in zip(group, in_ells)
                    )
                    for state in range(1 << k):
                        start = offset + state * width
                        if values.is_zero_slice(start, width):
                            continue
                        entries = []
                        for i, indices in enumerate(product(*axes)):
                            raw = values[start + i]
                            if raw[0][0] or raw[0][2] or raw[1][0] or raw[1][2]:
                                entries.append((indices[0], indices[1:], raw))
                        if entries:
                            factors = tuple((keys[j], "p" if (state >> j) & 1 else "q") for j in range(k))
                            terms.append((factors, entries))
            if terms:
                result[p] = terms
        return result
