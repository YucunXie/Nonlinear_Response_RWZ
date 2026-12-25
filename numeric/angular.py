from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache, wraps
from itertools import product
from math import factorial, gcd, prod

from flint import acb, acb_series, arb, fmpq


_angular_caches = ContextVar("angular_caches", default=None)


@contextmanager
def angular_scope():
    token = _angular_caches.set({})
    try:
        yield
    finally:
        _angular_caches.reset(token)


def _case_cached(function):
    @wraps(function)
    def evaluate(*args, **kwargs):
        caches = _angular_caches.get()
        if caches is None:
            return function(*args, **kwargs)
        if function not in caches:
            caches[function] = lru_cache(maxsize=None)(function)
        return caches[function](*args, **kwargs)
    return evaluate




def _triangle(a, b, c):
    return abs(a - b) <= c <= a + b


def _delta(a, b, c):
    return fmpq(factorial(a + b - c) * factorial(a - b + c) * factorial(-a + b + c), factorial(a + b + c + 1))


@_case_cached
def three_j(j1, j2, j3, m1, m2, m3):
    if m1 + m2 + m3 or not _triangle(j1, j2, j3) or abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3:
        return fmpq(0), fmpq(0)
    f = factorial
    square = _delta(j1, j2, j3) * f(j1 + m1) * f(j1 - m1) * f(j2 + m2) * f(j2 - m2) * f(j3 + m3) * f(j3 - m3)
    a, b = j3 - j2 + m1, j3 - j1 - m2
    c, d, e = j1 + j2 - j3, j1 - m1, j2 + m2
    low, high = max(0, -a, -b), min(c, d, e)
    term = fmpq((-1) ** low, f(low) * f(low + a) * f(low + b) * f(c - low) * f(d - low) * f(e - low))
    total = term
    for t in range(low, high):
        term *= fmpq(-(c - t) * (d - t) * (e - t), (t + 1) * (a + t + 1) * (b + t + 1))
        total += term
    return (-total if (j1 - j2 - m3) % 2 else total), square


@_case_cached
def six_j(j1, j2, j3, j4, j5, j6):
    triads = ((j1, j2, j3), (j1, j5, j6), (j4, j2, j6), (j4, j5, j3))
    if not all(_triangle(*triad) for triad in triads):
        return fmpq(0), fmpq(0)
    square = prod(_delta(*triad) for triad in triads)
    sums = [sum(triad) for triad in triads]
    bounds = (j1 + j2 + j4 + j5, j2 + j3 + j5 + j6, j3 + j1 + j6 + j4)
    low, high = max(sums), min(bounds)
    term = fmpq((-1) ** low * factorial(low + 1),
                prod(factorial(low - s) for s in sums) * prod(factorial(b - low) for b in bounds))
    total = term
    for t in range(low, high):
        term *= fmpq(-(t + 2) * prod(b - t for b in bounds), prod(t + 1 - s for s in sums))
        total += term
    return total, square


def clebsch_gordan(j1, j2, j, m1, m2, m):
    value, square = three_j(j1, j2, j, m1, m2, -m)
    return (-value if (j1 - j2 + m) % 2 else value), square * (2 * j + 1)


def spin_square(ell, spin):
    return fmpq(factorial(ell + abs(spin)), factorial(ell - abs(spin)) * 2 ** abs(spin))


@_case_cached
def _square_root(square):
    outer, inner = fmpq(1), 1
    for integer, sign in ((square.p, 1), (square.q, -1)):
        for prime, exponent in integer.factor():
            outer *= fmpq(prime) ** ((sign * exponent) // 2)
            if exponent & 1:
                inner *= int(prime)
    return outer, inner


def _accumulate(terms, key, value):
    total = terms.get(key, 0) + value
    if total:
        terms[key] = total
    else:
        del terms[key]


class SurdSum:
    __slots__ = ("terms",)

    def __init__(self, terms):
        self.terms = terms

    @classmethod
    def of(cls, value, square, power=0):
        if not value or not square:
            return cls({})
        outer, inner = _square_root(fmpq(square))
        return cls({(power, inner): fmpq(value) * outer})

    def is_zero(self):
        return not self.terms

    def __eq__(self, other):
        return isinstance(other, SurdSum) and self.terms == other.terms

    def __repr__(self):
        return f"SurdSum({self.terms})"

    def __neg__(self):
        return SurdSum({key: -value for key, value in self.terms.items()})

    def __add__(self, other):
        terms = dict(self.terms)
        for key, value in other.terms.items():
            _accumulate(terms, key, value)
        return SurdSum(terms)

    def __sub__(self, other):
        return self + -other

    def __mul__(self, other):
        terms = {}
        for (p, n), q in self.terms.items():
            for (p_other, n_other), q_other in other.terms.items():
                g = gcd(n, n_other)
                _accumulate(terms, (p + p_other, (n // g) * (n_other // g)), q * q_other * g)
        return SurdSum(terms)

    def to_acb(self):
        scale = (4 * arb.pi()).rsqrt() if any(p for p, _ in self.terms) else None
        return acb(sum((arb(q) * arb(n).sqrt() * (scale**p if p else 1)
                        for (p, n), q in self.terms.items()), arb(0)))


ONE = SurdSum({(0, 1): fmpq(1)})


def least_total(ells):
    return max(0, 2 * max(ells) - sum(ells)) if ells else 0




@dataclass(frozen=True)
class CGSpace:
    slots: tuple
    leaf_ells: tuple
    ell: int
    _component_ids: tuple = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        pairs = sorted(zip(self.slots, self.leaf_ells))
        object.__setattr__(self, "slots", tuple(slot for slot, _ in pairs))
        object.__setattr__(self, "leaf_ells", tuple(value for _, value in pairs))
        object.__setattr__(self, "_component_ids", self._build_component_ids())

    @property
    def tree(self):
        return _left_comb(self.slots)

    def component_ids(self):
        return self._component_ids

    def _build_component_ids(self):
        values = self.leaf_ells
        if len(values) == 1:
            return ((),) if values[0] == self.ell else ()
        if len(values) == 2:
            return ((),) if abs(values[0] - values[1]) <= self.ell <= values[0] + values[1] else ()
        paths = []

        def reachable(current, remaining):
            return max(least_total(remaining), abs(current - self.ell)) <= min(sum(remaining), current + self.ell)

        def extend(prefix, current, following):
            if following == len(values) - 1:
                if abs(current - values[-1]) <= self.ell <= current + values[-1]:
                    paths.append(tuple(prefix))
                return
            leaf_ell = values[following]
            for value in range(abs(current - leaf_ell), current + leaf_ell + 1):
                if reachable(value, values[following + 1:]):
                    extend((*prefix, value), value, following + 1)

        for first in range(abs(values[0] - values[1]), values[0] + values[1] + 1):
            if reachable(first, values[2:]):
                extend((first,), first, 2)
        return tuple(paths)

    def assignment(self, alpha):
        if len(self.slots) == 1:
            return {}
        result = {_left_comb(self.slots[:size]): value for size, value in zip(range(2, len(self.slots)), alpha)}
        result[self.tree] = self.ell
        return result


@dataclass(frozen=True)
class Leg:
    space: CGSpace
    variance: str


@_case_cached
def _space(pairs, ell):
    slots, leaf_ells = zip(*pairs)
    return CGSpace(slots, leaf_ells, ell)


def coupling_space(slots, leaf_ells, ell):
    return _space(tuple(sorted(zip(slots, leaf_ells))), ell)


def relative_domain(selected, complement, target):
    lower = max(2, least_total(selected), target - sum(complement), least_total(complement) - target)
    return range(lower, min(sum(selected), target + sum(complement)) + 1)


def parity_of(parents, ell):
    return "O" if (sum(p["l"] + (p["parity"] == "O") for p in parents) + ell) % 2 else "E"


def merge(blocks, legs, components):
    block = blocks.setdefault(legs, {})
    for key, value in components.items():
        total = _add(block[key], value) if key in block else value
        if _zero(total):
            block.pop(key, None)
        else:
            block[key] = total


def _series(value):
    return isinstance(value, acb_series)


def _add(left, right):
    return right + left if _series(right) else left + right


def _multiply(left, right):
    return right * left if _series(right) else left * right


def _zero(value):
    if isinstance(value, acb_series):
        return value.length() == 0
    if isinstance(value, int):
        return value == 0
    predicate = getattr(value, "is_zero", None)
    if predicate is not None:
        return bool(predicate())
    return False


def _leg_order(leg):
    return (0 if leg.variance == "in" else 1, leg.space.slots, leg.space.leaf_ells, leg.space.ell)


class AngularValue:
    __slots__ = ("blocks",)

    def __init__(self, legs=(), components=None, *, blocks=None):
        source = {tuple(legs): dict(components or {})} if blocks is None else blocks
        self.blocks = {}
        for signature, values in source.items():
            signature = tuple(signature)
            permutation = tuple(sorted(range(len(signature)), key=lambda i: _leg_order(signature[i])))
            ordered = tuple(signature[i] for i in permutation)
            values = {tuple(key[i] for i in permutation): value for key, value in values.items() if not _zero(value)}
            if not values and not ordered:
                continue
            merge(self.blocks, ordered, values)
        if any(self.blocks.values()):
            self.blocks = {legs: block for legs, block in self.blocks.items() if block}

    @classmethod
    def scalar(cls, value):
        return cls((), {(): value})

    @classmethod
    def zero(cls, legs=()):
        return cls(legs, {})

    @property
    def components(self):
        (block,) = self.blocks.values()
        return block

    @classmethod
    def vector(cls, space, components, *, variance="out"):
        return cls((Leg(space, variance),), {(alpha,): value for alpha, value in components.items()})

    def __bool__(self):
        return any(not _zero(value) for block in self.blocks.values() for value in block.values())

    def map(self, function):
        return AngularValue(blocks={legs: {key: function(value) for key, value in block.items()}
                                    for legs, block in self.blocks.items()})

    def __neg__(self):
        return self.map(lambda value: -value)

    def __add__(self, other):
        if not isinstance(other, AngularValue):
            other = AngularValue.scalar(other)
        blocks = {legs: dict(block) for legs, block in self.blocks.items()}
        for legs, block in other.blocks.items():
            merge(blocks, legs, block)
        return AngularValue(blocks=blocks)

    __radd__ = __add__

    def __sub__(self, other):
        return self + -other

    def __mul__(self, other):
        if not isinstance(other, AngularValue):
            return AngularValue(blocks={legs: {key: _multiply(value, other) for key, value in block.items()}
                                        for legs, block in self.blocks.items()})
        blocks = {}
        for left_legs, left_values in self.blocks.items():
            for right_legs, right_values in other.blocks.items():
                merge(blocks, *_contract(left_legs, left_values, right_legs, right_values))
        return AngularValue(blocks=blocks)

    __rmul__ = __mul__


def _contract(left_legs, left_values, right_legs, right_values):
    pairs, used = [], set()
    for i, left in enumerate(left_legs):
        for j, right in enumerate(right_legs):
            if j not in used and left.space == right.space and left.variance != right.variance:
                pairs.append((i, j))
                used.add(j)
                break
    matched = {i for i, _ in pairs}
    kept_left = [i for i in range(len(left_legs)) if i not in matched]
    kept_right = [j for j in range(len(right_legs)) if j not in used]
    legs = tuple(left_legs[i] for i in kept_left) + tuple(right_legs[j] for j in kept_right)
    buckets = {}
    for key, value in right_values.items():
        shared = tuple(key[j] for _, j in pairs)
        buckets.setdefault(shared, []).append((tuple(key[j] for j in kept_right), value))
    output = {}
    for left_key, left_value in left_values.items():
        shared = tuple(left_key[i] for i, _ in pairs)
        kept = tuple(left_key[i] for i in kept_left)
        for right_key, right_value in buckets.get(shared, ()):
            key = kept + right_key
            value = _multiply(left_value, right_value)
            output[key] = _add(output[key], value) if key in output else value
    return legs, output




def _left_comb(leaves):
    result = leaves[0]
    for leaf in leaves[1:]:
        result = (result, leaf)
    return result


def _internal(tree):
    return isinstance(tree, tuple)


def _leaves(tree):
    return _leaves(tree[0]) + _leaves(tree[1]) if _internal(tree) else (tree,)


def _postorder(tree):
    return _postorder(tree[0]) + _postorder(tree[1]) + (tree,) if _internal(tree) else ()


def _internal_paths(tree, path=()):
    if not _internal(tree):
        return ()
    return _internal_paths(tree[0], path + (0,)) + _internal_paths(tree[1], path + (1,)) + ((path, tree),)


def _at(tree, path):
    for child in path:
        tree = tree[child]
    return tree


def _replace(tree, path, value):
    if not path:
        return value
    return (_replace(tree[0], path[1:], value), tree[1]) if path[0] == 0 else (tree[0], _replace(tree[1], path[1:], value))


def _concat_left(left, right, path=()):
    if not _internal(right):
        return (left, right), ()
    combined, moves = _concat_left(left, right[0], path + (0,))
    return (combined, right[1]), (("L", path),) + moves


def _left_combify(tree, path=()):
    if not _internal(tree):
        return tree, ()
    left, left_moves = _left_combify(tree[0], path + (0,))
    right, right_moves = _left_combify(tree[1], path + (1,))
    combined, join_moves = _concat_left(left, right, path)
    return combined, left_moves + right_moves + join_moves


def _rotated(tree, direction, path):
    node = _at(tree, path)
    if direction == "R":
        (a, b), c = node
        return _replace(tree, path, (a, (b, c)))
    a, (b, c) = node
    return _replace(tree, path, ((a, b), c))


def _map_rotation_path(relative, direction):
    if not relative:
        return ()
    if direction == "R":
        if relative == (0,):
            return (1,)
        if relative[:2] == (0, 0):
            return (0,) + relative[2:]
        if relative[:2] == (0, 1):
            return (1, 0) + relative[2:]
        return (1, 1) + relative[1:]
    if relative == (1,):
        return (0,)
    if relative[0] == 0:
        return (0, 0) + relative[1:]
    if relative[:2] == (1, 0):
        return (0, 1) + relative[2:]
    return (1,) + relative[2:]


@_case_cached
def _rational_move(a, b, ab, c, total, bc, direction):
    value, _ = six_j(a, b, ab, c, total, bc)
    if (a + b + c + total) % 2:
        value = -value
    if direction == "R":
        return value * (2 * ab + 1) * _delta(a, b, ab) * _delta(ab, c, total)
    return value * (2 * bc + 1) * _delta(b, c, bc) * _delta(a, bc, total)


def _state(tree, signature):
    return dict(zip(_postorder(tree), signature))


def _signature(tree, state):
    return tuple(state[node] for node in _postorder(tree))


def _ell(tree, leaf_ells, state):
    return state[tree] if _internal(tree) else leaf_ells[tree]


@_case_cached
def _rotation(tree, direction, path):
    node = _at(tree, path)
    if direction == "R":
        (a, b), c = node
        source, target_inner, target_node = path + (0,), path + (1,), (a, (b, c))
    else:
        a, (b, c) = node
        source, target_inner, target_node = path + (1,), path + (0,), ((a, b), c)
    target = _replace(tree, path, target_node)
    carry = []
    for old_path, old_node in _internal_paths(tree):
        if old_path != source:
            mapped = (path + _map_rotation_path(old_path[len(path):], direction)
                      if old_path[:len(path)] == path else old_path)
            carry.append((old_node, _at(target, mapped)))
    return target, a, b, c, node, _at(tree, source), _at(target, target_inner), tuple(carry)


def _rotate(tree, vector, direction, path, leaf_ells):
    target, a, b, c, node, old_inner, new_inner, carry = _rotation(tree, direction, path)
    output = {}
    for signature, coefficient in vector.items():
        state = _state(tree, signature)
        j_a, j_b, j_c, total = _ell(a, leaf_ells, state), _ell(b, leaf_ells, state), _ell(c, leaf_ells, state), state[node]
        inner = state[old_inner]
        new_state = {new: state[old] for old, new in carry}
        if direction == "R":
            low, high = max(abs(j_b - j_c), abs(j_a - total)), min(j_b + j_c, j_a + total)
        else:
            low, high = max(abs(j_a - j_b), abs(j_c - total)), min(j_a + j_b, j_c + total)
        for channel in range(low, high + 1):
            ab, bc = (inner, channel) if direction == "R" else (channel, inner)
            factor = _rational_move(j_a, j_b, ab, j_c, total, bc, direction)
            if not factor:
                continue
            new_state[new_inner] = channel
            key = _signature(target, new_state)
            output[key] = output.get(key, 0) + coefficient * factor
    return target, {key: value for key, value in output.items() if value}


def _swap(tree, vector, path, leaf_ells):
    a, b = _at(tree, path)
    return _replace(tree, path, (b, a)), {
        signature: -coefficient if (leaf_ells[a] + leaf_ells[b] - _state(tree, signature)[(a, b)]) % 2 else coefficient
        for signature, coefficient in vector.items()}


def _canonical_moves(tree):
    tree, normalize = _left_combify(tree)
    sequence = list(_leaves(tree))
    moves = [("F", direction, path) for direction, path in normalize]
    count = len(sequence)
    for start in range(count):
        for index in range(count - 1, start, -1):
            if sequence[index - 1] <= sequence[index]:
                continue
            left_leaf, right_leaf = sequence[index - 1], sequence[index]
            if index - 1 == 0:
                path = (0,) * (count - 2)
                moves.append(("S", path))
                tree = _replace(tree, path, (right_leaf, left_leaf))
            else:
                path = (0,) * (count - index - 1)
                moves.append(("F", "R", path))
                tree = _rotated(tree, "R", path)
                moves.append(("S", path + (1,)))
                tree = _replace(tree, path + (1,), (right_leaf, left_leaf))
                moves.append(("F", "L", path))
                tree = _rotated(tree, "L", path)
            sequence[index - 1], sequence[index] = sequence[index], sequence[index - 1]
    return tuple(moves)


def _apply_moves(tree, vector, moves, leaf_ells):
    for move in moves:
        if move[0] == "F":
            tree, vector = _rotate(tree, vector, move[1], move[2], leaf_ells)
        else:
            tree, vector = _swap(tree, vector, move[1], leaf_ells)
    return tree, vector




def _magnetic_factor(ell, m):
    return factorial(ell + m) * factorial(ell - m)


def _vertex_paths(parents, spins, daughter):
    result = []

    def extend(position, left, beta, coefficient):
        right = (parents[position].ell, spins[position])
        spin = left[1] + right[1]
        final = position == len(parents) - 1
        for channel in ((daughter.ell,) if final else range(max(abs(left[0] - right[0]), abs(spin)), left[0] + right[0] + 1)):
            factor, _ = three_j(channel, left[0], right[0], spin, -left[1], -right[1])
            if not factor:
                continue
            if (left[0] - right[0] + spin) % 2:
                factor = -factor
            if final:
                result.append((beta, coefficient * factor))
            else:
                extend(position + 1, (channel, spin), beta + (channel,), coefficient * factor * _magnetic_factor(channel, spin))

    extend(1, (parents[0].ell, spins[0]), (), fmpq(1))
    return result


def _alpha(space, state):
    if len(space.slots) <= 2:
        return ()
    return tuple(state[_left_comb(space.slots[:size])] for size in range(2, len(space.slots)))


@_case_cached
def _tree_norm(space, alpha):
    left, norm = space.leaf_ells[0], fmpq(1)
    for right, coupled in zip(space.leaf_ells[1:], (*alpha, space.ell)):
        norm *= (2 * coupled + 1) * _delta(left, right, coupled)
        left = coupled
    return norm


@_case_cached
def _reduced_vertex(parents, daughter, spins):
    legs = tuple(Leg(space, "in") for space in parents) + (Leg(daughter, "out"),)
    ell, spin = daughter.ell, sum(spins)
    if (abs(spin) > ell or any(abs(s) > space.ell for space, s in zip(parents, spins))
            or (not any(spins) and (sum(p.ell for p in parents) - ell) % 2)):
        return AngularValue.zero(legs)
    paths = _vertex_paths(parents, spins, daughter)
    if not paths:
        return AngularValue.zero(legs)
    spin_norm = (prod((2 * p.ell + 1) * spin_square(p.ell, s) * _magnetic_factor(p.ell, s)
                      for p, s in zip(parents, spins)) * _magnetic_factor(ell, spin)
                 / ((2 * ell + 1) * spin_square(ell, spin)))
    leaf_ells = {}
    for space in parents:
        leaf_ells.update(zip(space.slots, space.leaf_ells))
    groups = [space.tree for space in parents]
    tree = groups[0]
    for group in groups[1:]:
        tree = (tree, group)
    moves = _canonical_moves(tree)
    zero = fmpq(0)
    output = {}
    for parent_alpha in product(*[space.component_ids() for space in parents]):
        initial = {}
        for space, alpha in zip(parents, parent_alpha):
            initial.update(space.assignment(alpha))
        initial_vec = {}
        for beta, coefficient in paths:
            state = dict(initial)
            outer = groups[0]
            for index, group in enumerate(groups[1:], 1):
                outer = (outer, group)
                state[outer] = daughter.ell if index == len(groups) - 1 else beta[index - 1]
            sig = _signature(tree, state)
            initial_vec[sig] = initial_vec.get(sig, zero) + coefficient
        canonical, recoupled = _apply_moves(tree, {k: v for k, v in initial_vec.items() if v}, moves, leaf_ells)
        coefficients = {}
        for signature, factor in recoupled.items():
            alpha = _alpha(daughter, _state(canonical, signature))
            coefficients[alpha] = coefficients.get(alpha, zero) + factor
        norm = spin_norm / prod(_tree_norm(p, a) for p, a in zip(parents, parent_alpha))
        for alpha, coefficient in coefficients.items():
            if coefficient:
                output[(*parent_alpha, alpha)] = SurdSum.of(coefficient, norm * _tree_norm(daughter, alpha), len(parents) - 1)
    return AngularValue(legs, output)


def reduced_vertex(parent_spaces, daughter_space, spins):
    parents, spins = tuple(parent_spaces), tuple(spins)
    opposite = tuple(-s for s in spins)
    value = _reduced_vertex(parents, daughter_space, min(spins, opposite))
    if opposite < spins and (sum(space.ell for space in parents) - daughter_space.ell) % 2:
        return -value
    return value


def bind_leaf(leaf, ell, slots, slot_ells):
    factors, (mask, multipole, _) = leaf
    def space(m, l):
        indices = [i for i in range(m.bit_length()) if m >> i & 1]
        return coupling_space((slots[i] for i in indices), (slot_ells[i] for i in indices), ell(l))
    return reduced_vertex([space(m, l) for m, l, _ in factors], space(mask, multipole), [s for _, _, s in factors])


def cg_component(space, alpha, magnetic):
    return _magnetic_component(space, tuple(alpha), tuple(magnetic[slot] for slot in space.slots))


@_case_cached
def _magnetic_component(space, alpha, magnetic):
    ell, m = space.leaf_ells[0], magnetic[0]
    coefficient = square = fmpq(1)
    for leaf, m_leaf, coupled in zip(space.leaf_ells[1:], magnetic[1:], (*alpha, space.ell)):
        value, norm = clebsch_gordan(ell, leaf, coupled, m, m_leaf, m + m_leaf)
        if not value:
            return SurdSum.of(0, 1)
        coefficient *= value
        square *= norm
        ell, m = coupled, m + m_leaf
    return SurdSum.of(coefficient, square)
