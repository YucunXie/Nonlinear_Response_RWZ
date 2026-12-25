# distutils: language = c++
# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, auto_pickle=False
from cpython.buffer cimport PyBUF_C_CONTIGUOUS, PyBuffer_Release, PyObject_GetBuffer, Py_buffer
from cython.parallel cimport parallel, prange, threadid
from libc.stddef cimport size_t
from libc.stdint cimport int64_t, uint8_t, uint32_t, uint64_t, uintptr_t
from libc.stdlib cimport free, qsort
from libc.string cimport memcpy, memset
from libcpp.vector cimport vector
from openmp cimport omp_destroy_lock, omp_init_lock, omp_set_lock, omp_unset_lock

from numeric.flint_api cimport *
from numeric._common cimport *
from numeric._evaluator cimport *

cdef extern from "sys/mman.h" nogil:
    int MADV_WILLNEED
    int madvise(void *, size_t, int)

cdef extern from "unistd.h" nogil:
    int _SC_PAGESIZE
    long sysconf(int)

cdef enum:
    _KCONST = 0
    _KVAR = 1
    _KNEG = 2
    _KADD = 3
    _KSUB = 4
    _KMUL = 5
    _KDIV = 6

cdef enum:
    _KFIXED = 0
    _KFREE = 1
    _KEPS = 2
    _KPOINT = 3

cdef enum:
    _KNEEDED = 1
    _KHAS_K = 2
    _KHAS_EPS = 4
    _KKEEP = 8
    _KEPSDEP = 16
    _KBLOCK = 1048576

cdef uint64_t _knone = <uint64_t>-1


cdef struct _SlotBuf:
    int64_t length
    acb_ptr ptr


cdef inline acb_ptr _pool_acquire(vector[_SlotBuf] *pool, int64_t length) noexcept nogil:
    cdef size_t i, n = pool.size()
    cdef acb_ptr out
    for i in range(n, 0, -1):
        if pool[0][i - 1].length == length:
            out = pool[0][i - 1].ptr
            pool[0][i - 1] = pool[0][n - 1]
            pool.pop_back()
            return out
    return acb_vec_alloc(length)


cdef inline void _pool_release(vector[_SlotBuf] *pool, acb_ptr ptr, int64_t length) noexcept nogil:
    cdef _SlotBuf entry
    entry.length = length
    entry.ptr = ptr
    pool.push_back(entry)


cdef inline void _pool_destroy(vector[_SlotBuf] *pool) noexcept nogil:
    cdef size_t i
    for i in range(pool.size()):
        _acb_vec_clear(pool[0][i].ptr, pool[0][i].length)
    pool.clear()


cdef inline int64_t _padded_stride(int64_t nfree) noexcept nogil:
    return round_up_64(nfree + 1, sizeof(int64_t))


cdef bint _kernel_fraction(arb_t x, bytes numerator, bytes denominator, slong prec):
    cdef fmpz_t a, b
    cdef bint ok
    fmpz_init(a)
    fmpz_init(b)
    ok = fmpz_set_str(a, numerator, 10) == 0 and fmpz_set_str(b, denominator, 10) == 0
    if ok:
        arb_fmpz_div_fmpz(x, a, b, prec)
    fmpz_clear(a)
    fmpz_clear(b)
    return ok


cdef void _read_columns(EvaluatorData *ev) noexcept nogil:
    cdef long page = sysconf(_SC_PAGESIZE)
    cdef const uint8_t *columns[3]
    cdef size_t sizes[3]
    cdef uintptr_t aligned
    cdef size_t i
    cdef int c
    cdef volatile uint8_t sink = 0
    columns[0] = ev.op
    columns[1] = <const uint8_t *>ev.a
    columns[2] = <const uint8_t *>ev.b
    sizes[0] = ev.n
    sizes[1] = array_bytes(ev.n, sizeof(uint64_t))
    sizes[2] = sizes[1]
    for c in range(3):
        if sizes[c] == 0:
            continue
        aligned = <uintptr_t>columns[c] & ~<uintptr_t>(page - 1)
        madvise(<void *>aligned, <uintptr_t>columns[c] + sizes[c] - aligned, MADV_WILLNEED)
        i = 0
        while i < sizes[c]:
            sink ^= columns[c][i]
            i += page


cdef class Evaluator:
    def __init__(self, op, a, b, list constants, list variables, list free,
                 dict fixed, dict nus, slong depth, slong prec, bint prefetch=False):
        cdef EvaluatorData *ev = &self.data
        cdef int i
        cdef int64_t j, total = 0, f, ell
        cdef fmpz_t angular
        if self.nviews:
            raise ValueError("an Evaluator is initialized once")
        if depth < 0:
            raise ValueError("depth must be nonnegative")
        names_init(&ev.names)
        for column in (op, a, b):
            PyObject_GetBuffer(column, &self.views[self.nviews], PyBUF_C_CONTIGUOUS)
            self.nviews += 1
        ev.n = self.views[0].len
        for i in range(1, 3):
            if self.views[i].len // 8 != ev.n:
                raise ValueError("the program's columns op, a, b differ in length")
        ev.op = <const uint8_t *>self.views[0].buf
        ev.a = <const uint64_t *>self.views[1].buf
        ev.b = <const uint64_t *>self.views[2].buf
        if prefetch:
            _read_columns(ev)
        ev.prec = prec
        ev.len = count_sum(depth, 1)
        ev.nconst = len(constants)
        array_bytes(ev.nconst, sizeof(arb_struct))
        ev.constant = _arb_vec_init(ev.nconst)
        for j in range(ev.nconst):
            numerator, sep, denominator = constants[j].partition("/")
            if not _kernel_fraction(ev.constant + j, numerator.encode(), (denominator if sep else "1").encode(), prec):
                raise ValueError(f"constant {j} is not a rational")
        indices = {}
        ev.nfree = len(free)
        ev.domsize = <int64_t *>xcalloc(ev.nfree + 1, sizeof(int64_t))
        ev.domstart = <int64_t *>xcalloc(ev.nfree + 1, sizeof(int64_t))
        for j in range(ev.nfree):
            name, domain = free[j]
            indices.setdefault(name, j)
            ev.domstart[j] = total
            ev.domsize[j] = len(domain)
            total = count_sum(total, ev.domsize[j])
        ev.domell = <int64_t *>xcalloc(total + 1, sizeof(int64_t))
        for j in range(ev.nfree):
            domain = free[j][1]
            for f in range(ev.domsize[j]):
                ev.domell[ev.domstart[j] + f] = domain[f]
        ev.nvar = len(variables)
        ev.varkind = <int *>xcalloc(ev.nvar + 1, sizeof(int))
        ev.varfree = <int64_t *>xcalloc(ev.nvar + 1, sizeof(int64_t))
        ev.varvalue = acb_vec_alloc(ev.nvar)
        for j in range(ev.nvar):
            name = variables[j]
            if name == "eps":
                ev.varkind[j] = _KEPS
            elif name == "k":
                ev.varkind[j] = _KPOINT
            elif name.startswith("lam_"):
                if name in indices:
                    ev.varkind[j] = _KFREE
                    ev.varfree[j] = indices[name]
                else:
                    if name not in fixed:
                        raise KeyError(f"multipole {name} is neither free nor fixed")
                    ell = fixed[name]
                    fmpz_init(angular)
                    angular_integer(angular, ell)
                    arb_set_fmpz(acb_realref(ev.varvalue + j), angular)
                    fmpz_clear(angular)
                    arb_mul_2exp_si(acb_realref(ev.varvalue + j), acb_realref(ev.varvalue + j), -1)
                    ev.varkind[j] = _KFIXED
            else:
                if name not in nus:
                    raise KeyError(f"no value for variable {name}")
                p, q, u, v = nus[name]
                if not (_kernel_fraction(acb_realref(ev.varvalue + j), p.encode(), q.encode(), prec) and
                        _kernel_fraction(acb_imagref(ev.varvalue + j), u.encode(), v.encode(), prec)):
                    raise ValueError(f"variable {name} is not a Gaussian rational")
                ev.varkind[j] = _KFIXED

    def __dealloc__(self):
        cdef EvaluatorData *ev = &self.data
        cdef int i
        for i in range(self.nviews):
            PyBuffer_Release(&self.views[i])
        if ev.constant != NULL:
            _arb_vec_clear(ev.constant, ev.nconst)
        if ev.varvalue != NULL:
            _acb_vec_clear(ev.varvalue, ev.nvar)
        free(ev.varkind)
        free(ev.varfree)
        free(ev.domsize)
        free(ev.domstart)
        free(ev.domell)
        names_clear(&ev.names)


cdef void jet_mul(acb_ptr out, acb_srcptr x, slong lx, acb_srcptr y, slong ly, slong length, slong prec) noexcept nogil:
    cdef slong n, lo, hi
    for n in range(length):
        lo = max(0, n - ly + 1)
        hi = min(n, lx - 1)
        if lo > hi:
            acb_zero(out + n)
        elif lo == hi:
            acb_mul(out + n, x + lo, y + n - lo, prec)
        else:
            acb_dot(out + n, NULL, 0, x + lo, 1, y + n - lo, -1, hi - lo + 1, prec)


cdef void jet_addmul(acb_ptr out, acb_srcptr x, acb_srcptr y, slong length, slong prec) noexcept nogil:
    cdef slong n
    for n in range(length):
        acb_dot(out + n, out + n, 0, x, 1, y + n, -1, n + 1, prec)


cdef void _kernel_div(acb_ptr out, acb_srcptr x, slong lx, acb_srcptr y, slong ly, slong length, slong prec) noexcept nogil:
    cdef slong n, terms
    if ly == 1:
        for n in range(min(lx, length)):
            acb_div(out + n, x + n, y, prec)
        for n in range(lx, length):
            acb_zero(out + n)
        return
    acb_div(out, x, y, prec)
    for n in range(1, length):
        terms = min(n, ly - 1)
        acb_dot(out + n, x + n if n < lx else NULL, 1, y + 1, 1, out + n - 1, -1, terms, prec)
        acb_div(out + n, out + n, y, prec)


cdef void _kernel_addsub(acb_ptr out, acb_srcptr x, slong lx, acb_srcptr y, slong ly, bint subtract, slong prec) noexcept nogil:
    cdef slong j
    for j in range(max(lx, ly)):
        if j < lx and j < ly:
            if subtract:
                acb_sub(out + j, x + j, y + j, prec)
            else:
                acb_add(out + j, x + j, y + j, prec)
        elif j < lx:
            acb_set(out + j, x + j)
        elif subtract:
            acb_neg(out + j, y + j)
        else:
            acb_set(out + j, y + j)


cdef inline int _kernel_arity(uint8_t op) noexcept nogil:
    return 0 if op == _KCONST or op == _KVAR else (1 if op == _KNEG else 2)


ctypedef struct _BindingBuilder:
    BindingRows *rows
    int64_t extent
    int64_t *capacity


cdef inline int64_t _binding_slot(const int64_t *table, int64_t cap, int64_t index) noexcept nogil:
    cdef uint64_t key = <uint64_t>index * <uint64_t>0x9e3779b97f4a7c15
    cdef int64_t at = <int64_t>((key ^ (key >> 32)) & <uint64_t>(cap - 1))
    while table[at] and table[at] - 1 != index:
        at = (at + 1) & (cap - 1)
    return at


cdef void _accept_binding(void *context, int64_t index) noexcept nogil:
    cdef _BindingBuilder *build = <_BindingBuilder *>context
    cdef BindingRows *rows = build.rows
    cdef int64_t cap = build.capacity[0], nxt, words, i, j, at
    cdef bint bitmap
    cdef int64_t *table
    cdef uint64_t bit
    cdef uint64_t *word
    if rows.count == build.extent:
        return
    if index < 0 or build.extent == 1:
        free(rows.index)
        rows.index = NULL
        rows.count = build.extent
        build.capacity[0] = 0
        return
    if cap >= 0 and (not cap or rows.count >= cap // 2):
        nxt = count_product(cap, 2) if cap else 4
        words = word_count(build.extent)
        bitmap = words <= nxt
        table = <int64_t *>xcalloc(words if bitmap else nxt, sizeof(int64_t))
        for i in range(cap):
            if rows.index[i]:
                j = rows.index[i] - 1
                if bitmap:
                    (<uint64_t *>table)[j // 64] |= <uint64_t>1 << (j % 64)
                else:
                    table[_binding_slot(table, nxt, j)] = j + 1
        free(rows.index)
        rows.index = table
        cap = -words if bitmap else nxt
        build.capacity[0] = cap
    if cap < 0:
        bit = <uint64_t>1 << (index % 64)
        word = <uint64_t *>rows.index + index // 64
        if word[0] & bit:
            return
        word[0] |= bit
    else:
        at = _binding_slot(rows.index, cap, index)
        if rows.index[at]:
            return
        rows.index[at] = index + 1
    rows.count += 1
    if rows.count == build.extent:
        free(rows.index)
        rows.index = NULL
        build.capacity[0] = 0


cdef void _finish_bindings(BindingRows *rows, int64_t cap) noexcept nogil:
    cdef int64_t *ordered
    cdef int64_t i, n = 0
    cdef uint64_t bits
    if not cap:
        return
    ordered = <int64_t *>xmalloc_array(rows.count, sizeof(int64_t))
    if cap < 0:
        for i in range(-cap):
            bits = (<uint64_t *>rows.index)[i]
            while bits:
                ordered[n] = 64 * i + rwz_ctz(bits)
                n += 1
                bits &= bits - 1
    else:
        for i in range(cap):
            if rows.index[i]:
                ordered[n] = rows.index[i] - 1
                n += 1
        qsort(ordered, n, sizeof(int64_t), int64_row_order)
    free(rows.index)
    rows.index = ordered


ctypedef struct _Operand:
    Names mask
    const BindingRows *rows
    slong length
    acb_srcptr values


cdef inline acb_srcptr _operand_value(const EvaluatorData *ev, const _Operand *operand, const int64_t *digits) noexcept nogil:
    cdef int64_t index = mask_offset(ev.domsize, operand.mask, digits)
    return operand.values + binding_rank(operand.rows, index) * operand.length


cdef void _compute_rows(const EvaluatorData *ev, uint8_t op, uint64_t a, Names mask,
                        const BindingRows *rows, slong length, const _Operand *operands, acb_srcptr k,
                        int64_t *digits, acb_ptr out) noexcept nogil:
    cdef slong lx, ly, t
    cdef int64_t rank, f
    cdef acb_ptr result
    cdef acb_srcptr x, y
    cdef fmpz_t angular
    for rank in range(rows.count):
        mask_digits(ev.domsize, mask, binding_index(rows, rank), digits)
        result = out + rank * length
        if op == _KCONST:
            arb_set(acb_realref(result), ev.constant + a)
            arb_zero(acb_imagref(result))
        elif op == _KVAR:
            if ev.varkind[a] == _KFIXED:
                acb_set(result, ev.varvalue + a)
            elif ev.varkind[a] == _KFREE:
                f = ev.varfree[a]
                fmpz_init(angular)
                angular_integer(angular, ev.domell[ev.domstart[f] + digits[f]])
                arb_set_fmpz(acb_realref(result), angular)
                fmpz_clear(angular)
                arb_mul_2exp_si(acb_realref(result), acb_realref(result), -1)
                arb_zero(acb_imagref(result))
            elif ev.varkind[a] == _KEPS:
                _acb_vec_zero(result, length)
                if length > 1:
                    acb_one(result + 1)
            else:
                acb_set(result, k)
        else:
            x = _operand_value(ev, operands, digits)
            lx = operands[0].length
            if op == _KNEG:
                for t in range(lx):
                    acb_neg(result + t, x + t)
                continue
            y = _operand_value(ev, operands + 1, digits)
            ly = operands[1].length
            if op == _KADD or op == _KSUB:
                _kernel_addsub(result, x, lx, y, ly, op == _KSUB, ev.prec)
            elif op == _KMUL:
                jet_mul(result, x, lx, y, ly, length, ev.prec)
            else:
                _kernel_div(result, x, lx, y, ly, length, ev.prec)


cdef acb_ptr _compute_node(const EvaluatorData *ev, const KernelState *state, acb_ptr *table,
                           const uint64_t *slot, int64_t j, acb_srcptr k, int64_t *digits,
                           vector[_SlotBuf] *pool) noexcept nogil:
    cdef _Operand operands[2]
    cdef uint64_t child, instruction = state.index[j]
    cdef int q
    cdef int64_t n = count_product(state.rows[j].count, state.length[j])
    cdef acb_ptr out = _pool_acquire(pool, n) if pool != NULL else acb_vec_alloc(n)
    for q in range(2):
        child = state.operand[2 * j + q]
        if child != _knone:
            operands[q].mask = state.dep[child]
            operands[q].rows = state.rows + child
            operands[q].length = state.length[child]
            operands[q].values = table[slot[child]] if table != NULL and state.flag[child] & _KHAS_K else state.value[child]
    _compute_rows(ev, ev.op[instruction], ev.a[instruction], state.dep[j], state.rows + j,
                  state.length[j], operands, k, digits, out)
    return out


cdef inline void _release_value(KernelState *s, uint64_t j) noexcept nogil:
    if s.value[j] != NULL:
        _acb_vec_clear(s.value[j], count_product(s.rows[j].count, s.length[j]))
        s.value[j] = NULL


cdef void _state_free(KernelState *s) noexcept nogil:
    cdef int64_t j
    if s.value != NULL:
        for j in range(s.count):
            _release_value(s, j)
    if s.topology == NULL:
        free(s.index)
        free(s.operand)
    evaluator_topology_free(s.owned_topology)
    if s.rows != NULL:
        for j in range(s.count):
            free(s.rows[j].index)
    free(s.dep)
    free(s.flag)
    free(s.length)
    free(s.rows)
    free(s.value)
    free(s.last_static)
    free(s.last_dynamic)
    memset(s, 0, sizeof(KernelState))


cdef void _state_alloc(KernelState *s, int64_t count, bint statics, const Topology *topology) noexcept nogil:
    s.count = count
    s.topology = topology
    if topology == NULL:
        s.index = <uint64_t *>xcalloc(count + 1, sizeof(uint64_t))
        s.operand = <uint64_t *>xcalloc(count + 1, 2 * sizeof(uint64_t))
    else:
        s.index = topology.index
        s.operand = topology.operand
    s.dep = <Names *>xcalloc(count + 1, sizeof(Names))
    s.flag = <uint8_t *>xcalloc(count + 1, 1)
    s.length = <slong *>xcalloc(count + 1, sizeof(slong))
    s.rows = <BindingRows *>xcalloc(count + 1, sizeof(BindingRows))
    s.value = <acb_ptr *>xcalloc(count + 1, sizeof(acb_ptr))
    s.last_static = <uint64_t *>xcalloc(count + 1, sizeof(uint64_t)) if statics else NULL
    s.last_dynamic = <uint64_t *>xcalloc(count + 1, sizeof(uint64_t))


cdef void evaluator_topology_free(Topology *t) noexcept nogil:
    cdef int64_t b
    if t == NULL:
        return
    for b in range(t.nblock):
        free(t.levels[b].start)
    free(t.levels)
    free(t.order)
    free(t.index)
    free(t.operand)
    free(t.rank)
    free(t.bits)
    free(t)


cdef inline bint _mark_bit(uint64_t *bits, uint64_t i) noexcept nogil:
    cdef uint64_t bit = <uint64_t>1 << (i & 63)
    if bits[i >> 6] & bit:
        return False
    bits[i >> 6] |= bit
    return True


cdef inline uint64_t _topo_number(const Topology *t, uint64_t i) noexcept nogil:
    cdef uint64_t low = (<uint64_t>1 << (i & 63)) - 1
    return t.rank[i >> 6] + rwz_popcount(t.bits[i >> 6] & low)


cdef Topology *evaluator_topology(EvaluatorData *ev, int64_t nroot, const int64_t *roots) except NULL:
    cdef int64_t n = ev.n, words = n // 64 + (n % 64 != 0)
    cdef int64_t r, count = 0, w, j, b, first, end
    cdef uint64_t i, child, bits
    cdef int q, arity
    cdef uint32_t depth, l
    cdef KernelLevels *levels
    cdef uint32_t *level
    cdef int64_t *start
    cdef vector[uint64_t] stack
    cdef Topology *t
    for r in range(nroot):
        if roots[r] < 0 or roots[r] >= n:
            raise IndexError("root out of range")
    t = <Topology *>xcalloc(1, sizeof(Topology))
    t.bits = <uint64_t *>xcalloc(words + 1, sizeof(uint64_t))
    stack.reserve(1024)
    for r in range(nroot):
        if not _mark_bit(t.bits, roots[r]):
            continue
        stack.push_back(roots[r])
        while not stack.empty():
            i = stack.back()
            stack.pop_back()
            for q in range(_kernel_arity(ev.op[i])):
                child = ev.a[i] if q == 0 else ev.b[i]
                if _mark_bit(t.bits, child):
                    stack.push_back(child)
    t.rank = <uint64_t *>xmalloc_array(words + 1, sizeof(uint64_t))
    for w in range(words):
        t.rank[w] = count
        count += rwz_popcount(t.bits[w])
    t.count = count
    t.index = <uint64_t *>xcalloc(count + 1, sizeof(uint64_t))
    t.operand = <uint64_t *>xcalloc(count + 1, 2 * sizeof(uint64_t))
    j = 0
    for w in range(words):
        bits = t.bits[w]
        while bits:
            t.index[j] = w * 64 + rwz_ctz(bits)
            j += 1
            bits &= bits - 1
    for j in range(count):
        i = t.index[j]
        arity = _kernel_arity(ev.op[i])
        t.operand[2 * j] = _topo_number(t, ev.a[i]) if arity else _knone
        t.operand[2 * j + 1] = _topo_number(t, ev.b[i]) if arity > 1 else _knone
    t.nblock = count // _KBLOCK + (count % _KBLOCK != 0)
    t.levels = <KernelLevels *>xcalloc(t.nblock + 1, sizeof(KernelLevels))
    t.order = <int64_t *>xcalloc(count + 1, sizeof(int64_t))
    level = <uint32_t *>xcalloc(min(count, <int64_t>_KBLOCK) + 1, sizeof(uint32_t))
    for b in range(t.nblock):
        first = b * _KBLOCK
        end = count if count - first < _KBLOCK else first + _KBLOCK
        levels = t.levels + b
        for j in range(first, end):
            depth = 1
            for q in range(2):
                child = t.operand[2 * j + q]
                if child != _knone and child >= <uint64_t>first and depth <= level[child - first]:
                    depth = level[child - first] + 1
            level[j - first] = depth
            if depth > levels.n:
                levels.n = depth
        start = <int64_t *>xcalloc(levels.n + 2, sizeof(int64_t))
        levels.start = start
        for j in range(first, end):
            start[level[j - first] + 1] += 1
        start[1] = first
        for l in range(1, levels.n + 1):
            start[l + 1] += start[l]
        for j in range(first, end):
            l = level[j - first]
            t.order[start[l]] = j
            start[l] += 1
        l = levels.n
        while l > 1:
            start[l] = start[l - 1]
            l -= 1
        start[1] = first
    free(level)
    return t


cdef inline void _metadata(EvaluatorData *ev, KernelState *s, int64_t j) noexcept nogil:
    cdef uint64_t i = s.index[j], child, a = ev.a[i]
    cdef uint8_t op = ev.op[i]
    cdef int q
    s.flag[j] = _KNEEDED
    if op == _KVAR:
        if ev.varkind[a] == _KFREE:
            s.dep[j] = name_bit(&ev.names, ev.varfree[a])
        elif ev.varkind[a] == _KPOINT:
            s.flag[j] |= _KHAS_K
        elif ev.varkind[a] == _KEPS:
            s.flag[j] |= (_KEPSDEP | _KHAS_EPS) if ev.len > 1 else _KEPSDEP
    else:
        for q in range(2):
            child = s.operand[2 * j + q]
            if child != _knone:
                s.dep[j] = names_union(&ev.names, s.dep[j], s.dep[child])
                s.flag[j] |= s.flag[child] & (_KHAS_K | _KHAS_EPS | _KEPSDEP)
    s.length[j] = ev.len if s.flag[j] & _KHAS_EPS else 1


cdef void _metadata_levels(EvaluatorData *ev, KernelState *s, const Topology *t, int64_t threads) noexcept nogil:
    cdef int64_t block, i
    cdef uint32_t l
    cdef const KernelLevels *levels
    if threads == 1:
        for i in range(t.count):
            _metadata(ev, s, i)
        return
    with parallel(num_threads=<int>threads):
        for block in range(t.nblock):
            levels = t.levels + block
            for l in range(1, levels.n + 1):
                for i in prange(levels.start[l], levels.start[l + 1], schedule='static'):
                    _metadata(ev, s, t.order[i])


cdef inline _BindingBuilder _make_builder(KernelState *s, int64_t *extent, int64_t *capacity, uint64_t j) noexcept nogil:
    cdef _BindingBuilder result
    result.rows = s.rows + j
    result.extent = extent[j]
    result.capacity = capacity + j
    return result


cdef void _prepare(EvaluatorData *ev, KernelState *s, int64_t nroot, const int64_t *roots, const int64_t *bindings,
                   int64_t *instance, uint64_t *number, int64_t threads, const Topology *shared,
                   SelectBindings select, void *angular) except *:
    cdef const Topology *t = shared
    cdef int64_t count, nfree = ev.nfree, r, f, i, j, member
    cdef uint64_t target, child
    cdef int64_t *extent
    cdef int64_t *capacity
    cdef int64_t *digits
    cdef const uint64_t *operands
    cdef BindingRows *rows
    cdef _BindingBuilder builder
    cdef int q
    if t == NULL:
        s.owned_topology = evaluator_topology(ev, nroot, roots)
        t = s.owned_topology
    count = t.count
    _state_alloc(s, count, True, t)
    for r in range(nroot):
        number[r] = _topo_number(t, roots[r])
    _metadata_levels(ev, s, t, threads)
    extent = <int64_t *>xmalloc_array(count + 1, sizeof(int64_t))
    capacity = <int64_t *>xcalloc(count + 1, sizeof(int64_t))
    digits = <int64_t *>xcalloc(nfree + 1, sizeof(int64_t))
    try:
        for j in range(count):
            extent[j] = mask_size(ev.domsize, s.dep[j])
        for r in range(nroot):
            target = number[r]
            s.flag[target] |= _KKEEP
            builder = _make_builder(s, extent, capacity, target)
            if bindings == NULL:
                if select != NULL:
                    select(angular, r, s.dep[target], _accept_binding, &builder)
                else:
                    _accept_binding(&builder, -1)
                if instance != NULL:
                    instance[r] = 0
            else:
                for f in range(nfree):
                    digits[f] = bindings[r * nfree + f]
                    if has_name(s.dep[target], f) and digits[f] < 0:
                        raise ValueError(f"request {r} leaves a multipole its root depends on unbound")
                instance[r] = mask_offset(ev.domsize, s.dep[target], digits)
                _accept_binding(&builder, instance[r])
        for j in range(count - 1, -1, -1):
            rows = s.rows + j
            _finish_bindings(rows, capacity[j])
            if not rows.count:
                s.flag[j] &= <uint8_t>~_KNEEDED
                continue
            operands = s.operand + 2 * j
            if operands[0] == _knone:
                continue
            for q in range(2):
                child = operands[q]
                if child == _knone:
                    continue
                builder = _make_builder(s, extent, capacity, child)
                if rows.index == NULL or not s.dep[child]:
                    _accept_binding(&builder, -1)
                    continue
                if builder.rows.count == builder.extent:
                    continue
                for r in range(rows.count):
                    member = rows.index[r]
                    if s.dep[j] != s.dep[child]:
                        mask_digits(ev.domsize, s.dep[j], member, digits)
                        member = mask_offset(ev.domsize, s.dep[child], digits)
                    _accept_binding(&builder, member)
        if bindings != NULL:
            for r in range(nroot):
                instance[r] = binding_rank(s.rows + number[r], instance[r])
    finally:
        free(extent)
        free(capacity)
        free(digits)
    for j in range(count):
        s.last_static[j] = _knone
        s.last_dynamic[j] = _knone
    for i in range(count):
        j = t.order[i] if threads > 1 else i
        if not (s.flag[j] & _KNEEDED):
            continue
        for q in range(2):
            child = s.operand[2 * j + q]
            if child != _knone and (s.flag[child] & _KNEEDED):
                if s.flag[j] & _KHAS_K:
                    if s.last_dynamic[child] == _knone or j > <int64_t>s.last_dynamic[child]:
                        s.last_dynamic[child] = j
                else:
                    s.last_static[child] = j
    for j in range(count):
        if (s.flag[j] & (_KNEEDED | _KHAS_K)) == _KNEEDED and s.last_dynamic[j] != _knone:
            s.flag[j] |= _KKEEP


cdef inline void _release_operands(KernelState *s, int64_t j) noexcept nogil:
    cdef int q
    cdef uint64_t child
    if (s.flag[j] & (_KNEEDED | _KHAS_K)) == _KNEEDED:
        for q in range(2):
            child = s.operand[2 * j + q]
            if child != _knone and s.last_static[child] == <uint64_t>j and not (s.flag[child] & _KKEEP):
                _release_value(s, child)


cdef void _static_pass(EvaluatorData *ev, KernelState *s, int64_t threads) noexcept nogil:
    cdef const Topology *t = s.topology
    cdef const KernelLevels *levels
    cdef int64_t block, i, j, l
    cdef int64_t stride = _padded_stride(ev.nfree)
    cdef int64_t *scratch = <int64_t *>xcalloc(count_product(threads, stride), sizeof(int64_t))
    cdef int64_t *digits
    if threads == 1:
        for j in range(s.count):
            if (s.flag[j] & (_KNEEDED | _KHAS_K)) == _KNEEDED:
                s.value[j] = _compute_node(ev, s, NULL, NULL, j, NULL, scratch, NULL)
                _release_operands(s, j)
    else:
        with parallel(num_threads=<int>threads):
            digits = scratch + threadid() * stride
            for block in range(t.nblock):
                levels = t.levels + block
                for l in range(1, levels.n + 1):
                    for i in prange(levels.start[l], levels.start[l + 1], schedule='dynamic', chunksize=64):
                        j = t.order[i]
                        if (s.flag[j] & (_KNEEDED | _KHAS_K)) == _KNEEDED:
                            s.value[j] = _compute_node(ev, s, NULL, NULL, j, NULL, digits, NULL)
                    for i in prange(levels.start[l], levels.start[l + 1], schedule='static'):
                        _release_operands(s, t.order[i])
    free(scratch)


cdef void _narrow(KernelState *s, int64_t nreq, uint64_t *number, const int64_t *position) noexcept nogil:
    cdef uint64_t *renumber = <uint64_t *>xmalloc_array(s.count + 1, sizeof(uint64_t))
    cdef int64_t count = 0, j, r
    cdef uint64_t u, child
    cdef int q
    cdef KernelState narrowed
    memset(&narrowed, 0, sizeof(KernelState))
    for j in range(s.count):
        if (s.flag[j] & _KNEEDED) and ((s.flag[j] & _KHAS_K) or s.last_dynamic[j] != _knone):
            renumber[j] = count
            count += 1
        else:
            renumber[j] = _knone
            _release_value(s, j)
    _state_alloc(&narrowed, count, False, NULL)
    for j in range(s.count):
        u = renumber[j]
        if u == _knone:
            continue
        narrowed.index[u] = s.index[j]
        for q in range(2):
            child = s.operand[2 * j + q]
            narrowed.operand[2 * u + q] = renumber[child] if (s.flag[j] & _KHAS_K) and child != _knone else _knone
        narrowed.dep[u] = s.dep[j]
        narrowed.flag[u] = s.flag[j]
        narrowed.length[u] = s.length[j]
        narrowed.rows[u] = s.rows[j]
        s.rows[j].index = NULL
        narrowed.value[u] = s.value[j]
        s.value[j] = NULL
        narrowed.last_dynamic[u] = renumber[s.last_dynamic[j]] if s.last_dynamic[j] != _knone else _knone
    for r in range(nreq):
        if position[r] >= 0:
            number[r] = renumber[number[r]]
    free(renumber)
    _state_free(s)
    s[0] = narrowed


cdef Plan *evaluator_plan(EvaluatorData *ev, int64_t nreq, const int64_t *roots, const int64_t *bindings,
                          acb_ptr stat, int64_t threads, const Topology *topology) except NULL:
    cdef Plan *plan = <Plan *>xcalloc(1, sizeof(Plan))
    cdef KernelState *s = &plan.s
    cdef int64_t r, i
    cdef uint64_t j
    plan.nreq = nreq
    omp_init_lock(&plan.levels_lock)
    plan.lock_init = True
    plan.levels = <KernelDynamicLevels *>xcalloc(1, sizeof(KernelDynamicLevels))
    plan.number = <uint64_t *>xmalloc_array(nreq + 1, sizeof(uint64_t))
    plan.instance = <int64_t *>xmalloc_array(nreq + 1, sizeof(int64_t))
    plan.position = <int64_t *>xmalloc_array(nreq + 1, sizeof(int64_t))
    try:
        _prepare(ev, s, nreq, roots, bindings, plan.instance, plan.number, threads, topology, NULL, NULL)
        _static_pass(ev, s, threads)
        for r in range(nreq):
            j = plan.number[r]
            if s.flag[j] & _KHAS_K:
                plan.position[r] = plan.ndyn
                plan.ndyn += 1
            else:
                plan.position[r] = -1
                _acb_vec_set(stat + r * ev.len, s.value[j] + plan.instance[r] * s.length[j], s.length[j])
        _narrow(s, nreq, plan.number, plan.position)
        plan.slot = <uint64_t *>xmalloc_array(s.count + 1, sizeof(uint64_t))
        plan.dynamic = <int64_t *>xmalloc_array(s.count + 1, sizeof(int64_t))
        for i in range(s.count):
            if (s.flag[i] & (_KNEEDED | _KHAS_K)) == (_KNEEDED | _KHAS_K):
                plan.slot[i] = plan.nslot
                plan.dynamic[plan.nslot] = i
                plan.nslot += 1
            else:
                plan.slot[i] = _knone
        return plan
    except:
        evaluator_release(plan)
        raise


cdef void _dynamic_levels(const Plan *plan) noexcept nogil:
    cdef KernelDynamicLevels *work = plan.levels
    cdef const KernelState *s = &plan.s
    cdef int64_t *level = <int64_t *>xcalloc(plan.nslot + 1, sizeof(int64_t))
    cdef int64_t *last = <int64_t *>xcalloc(plan.nslot + 1, sizeof(int64_t))
    cdef int64_t *current
    cdef int64_t *release
    cdef int64_t i, j, depth, l
    cdef uint64_t child, slot
    cdef int q
    for i in range(plan.nslot):
        j = plan.dynamic[i]
        depth = 0
        for q in range(2):
            child = s.operand[2 * j + q]
            if child != _knone and plan.slot[child] != _knone and depth <= level[plan.slot[child]]:
                depth = level[plan.slot[child]] + 1
        level[i] = depth
        last[i] = depth
        if work.n <= depth:
            work.n = depth + 1
        for q in range(2):
            child = s.operand[2 * j + q]
            if child != _knone:
                slot = plan.slot[child]
                if slot != _knone and last[slot] < depth:
                    last[slot] = depth
    work.start = <int64_t *>xcalloc(work.n + 1, sizeof(int64_t))
    work.release_start = <int64_t *>xcalloc(work.n + 1, sizeof(int64_t))
    work.order = <int64_t *>xmalloc_array(plan.nslot + 1, sizeof(int64_t))
    for i in range(plan.nslot):
        work.start[level[i] + 1] += 1
        if not (s.flag[plan.dynamic[i]] & _KKEEP):
            work.release_start[last[i] + 1] += 1
    for l in range(work.n):
        if work.width < work.start[l + 1]:
            work.width = work.start[l + 1]
        work.start[l + 1] += work.start[l]
        work.release_start[l + 1] += work.release_start[l]
    work.release = <int64_t *>xmalloc_array(work.release_start[work.n] + 1, sizeof(int64_t))
    current = <int64_t *>xmalloc_array(work.n + 1, sizeof(int64_t))
    release = <int64_t *>xmalloc_array(work.n + 1, sizeof(int64_t))
    memcpy(current, work.start, array_bytes(work.n, sizeof(int64_t)))
    memcpy(release, work.release_start, array_bytes(work.n, sizeof(int64_t)))
    for i in range(plan.nslot):
        l = level[i]
        work.order[current[l]] = i
        current[l] += 1
        if not (s.flag[plan.dynamic[i]] & _KKEEP):
            l = last[i]
            work.release[release[l]] = i
            release[l] += 1
    free(current)
    free(release)
    free(level)
    free(last)


cdef inline void _save_point(const EvaluatorData *ev, const Plan *plan, acb_ptr out, acb_ptr *table) noexcept nogil:
    cdef const KernelState *s = &plan.s
    cdef int64_t r
    cdef uint64_t j
    for r in range(plan.nreq):
        if plan.position[r] >= 0:
            j = plan.number[r]
            _acb_vec_set(out + plan.position[r] * ev.len, table[plan.slot[j]] + plan.instance[r] * s.length[j], s.length[j])


cdef inline void _clear_slot(const Plan *plan, acb_ptr *table, int64_t slot, vector[_SlotBuf] *pool) noexcept nogil:
    cdef int64_t j, n
    if table[slot] != NULL:
        j = plan.dynamic[slot]
        n = count_product(plan.s.rows[j].count, plan.s.length[j])
        if pool != NULL:
            _pool_release(pool, table[slot], n)
        else:
            _acb_vec_clear(table[slot], n)
        table[slot] = NULL


cdef void _layered_points(EvaluatorData *ev, const Plan *plan, int64_t npoints, acb_srcptr points,
                          int64_t threads, acb_ptr values) noexcept nogil:
    cdef const KernelDynamicLevels *work = plan.levels
    cdef int64_t width = count_product(plan.ndyn, ev.len)
    cdef int64_t stride = _padded_stride(ev.nfree)
    cdef int64_t *scratch = <int64_t *>xcalloc(count_product(threads, stride), sizeof(int64_t))
    cdef acb_ptr *tables = <acb_ptr *>xcalloc(count_product(npoints, plan.nslot) + 1, sizeof(acb_ptr))
    cdef int64_t *digits
    cdef acb_ptr *table
    cdef int64_t l, n, i, p, slot
    with parallel(num_threads=<int>threads):
        digits = scratch + threadid() * stride
        for l in range(work.n):
            n = work.start[l + 1] - work.start[l]
            for i in prange(count_product(npoints, n), schedule='dynamic', chunksize=8):
                p = i // n
                slot = work.order[work.start[l] + i % n]
                table = tables + p * plan.nslot
                table[slot] = _compute_node(ev, &plan.s, table, plan.slot, plan.dynamic[slot], points + p, digits, NULL)
            n = work.release_start[l + 1] - work.release_start[l]
            for i in prange(count_product(npoints, n), schedule='static'):
                _clear_slot(plan, tables + (i // n) * plan.nslot, work.release[work.release_start[l] + i % n], NULL)
        for p in prange(npoints, schedule='static'):
            _save_point(ev, plan, values + p * width, tables + p * plan.nslot)
        for i in prange(count_product(npoints, plan.nslot), schedule='static'):
            _clear_slot(plan, tables + (i // plan.nslot) * plan.nslot, i % plan.nslot, NULL)
    free(scratch)
    free(tables)


cdef void _one_point(EvaluatorData *ev, const Plan *plan, acb_srcptr point, acb_ptr out, acb_ptr *table,
                     int64_t *digits, vector[_SlotBuf] *pool) noexcept nogil:
    cdef const KernelState *s = &plan.s
    cdef int64_t slot, j
    cdef uint64_t child
    cdef int q
    for slot in range(plan.nslot):
        j = plan.dynamic[slot]
        table[slot] = _compute_node(ev, s, table, plan.slot, j, point, digits, pool)
        for q in range(2):
            child = s.operand[2 * j + q]
            if (child != _knone and plan.slot[child] != _knone and s.last_dynamic[child] == <uint64_t>j
                    and not (s.flag[child] & _KKEEP)):
                _clear_slot(plan, table, plan.slot[child], pool)
    _save_point(ev, plan, out, table)
    for slot in range(plan.nslot):
        _clear_slot(plan, table, slot, pool)


cdef void evaluator_points(EvaluatorData *ev, Plan *plan, int64_t npoints, acb_srcptr points,
                           int64_t threads, acb_ptr *dyn) noexcept nogil:
    cdef int64_t width = count_product(plan.ndyn, ev.len)
    cdef int64_t stride = _padded_stride(ev.nfree)
    cdef int64_t p, tid
    cdef int64_t *scratch
    cdef acb_ptr *tables
    cdef vector[vector[_SlotBuf]] pools
    dyn[0] = acb_vec_alloc(count_sum(count_product(npoints, width), 1))
    if npoints <= 0 or plan.nslot == 0:
        return
    if 0 < npoints < threads and plan.nslot > 1:
        omp_set_lock(&plan.levels_lock)
        if plan.levels.start == NULL:
            _dynamic_levels(plan)
        omp_unset_lock(&plan.levels_lock)
        if plan.levels.width > 1:
            _layered_points(ev, plan, npoints, points, threads, dyn[0])
            return
    pools.resize(<size_t>threads)
    scratch = <int64_t *>xcalloc(count_product(threads, stride), sizeof(int64_t))
    tables = <acb_ptr *>xcalloc(count_product(threads, plan.nslot + 1), sizeof(acb_ptr))
    with parallel(num_threads=<int>threads):
        tid = threadid()
        for p in prange(npoints, schedule='dynamic', chunksize=1):
            _one_point(ev, plan, points + p, dyn[0] + p * width,
                       tables + tid * (plan.nslot + 1), scratch + tid * stride, &pools[<size_t>tid])
    for tid in range(threads):
        _pool_destroy(&pools[<size_t>tid])
    free(tables)
    free(scratch)


cdef int64_t evaluator_plan_dynamic(const Plan *plan, int64_t *position) noexcept nogil:
    memcpy(position, plan.position, array_bytes(plan.nreq, sizeof(int64_t)))
    return plan.ndyn


cdef void evaluator_release(Plan *plan) noexcept nogil:
    if plan == NULL:
        return
    _state_free(&plan.s)
    if plan.lock_init:
        omp_destroy_lock(&plan.levels_lock)
    if plan.levels != NULL:
        free(plan.levels.start)
        free(plan.levels.order)
        free(plan.levels.release_start)
        free(plan.levels.release)
        free(plan.levels)
    free(plan.number)
    free(plan.slot)
    free(plan.instance)
    free(plan.position)
    free(plan.dynamic)
    free(plan)


cdef int evaluator_static_selected(EvaluatorData *ev, int64_t nroot, const int64_t *roots, Names *dep,
                                   BindingRows *kept, acb_ptr *values, int64_t threads,
                                   const Topology *topology, SelectBindings select, void *angular) except 0:
    cdef KernelState state
    cdef BindingRows direct
    cdef _BindingBuilder builder
    cdef int64_t r, i, source, cap, transferred = 0
    cdef uint64_t j
    cdef uint64_t *number
    if nroot <= 0:
        return 1
    number = <uint64_t *>xmalloc_array(nroot + 1, sizeof(uint64_t))
    memset(&state, 0, sizeof(KernelState))
    try:
        _prepare(ev, &state, nroot, roots, NULL, NULL, number, threads, topology, select, angular)
        for r in range(nroot):
            if state.flag[number[r]] & (_KHAS_K | _KEPSDEP):
                raise ValueError(f"root {roots[r]} depends on k or eps")
        _static_pass(ev, &state, threads)
        for r in range(nroot):
            j = number[r]
            if not (state.flag[j] & _KKEEP):
                raise ValueError(f"root {roots[r]} is given twice")
            state.flag[j] &= <uint8_t>~_KKEEP
            dep[r] = state.dep[j]
            if state.last_static[j] != _knone:
                memset(&direct, 0, sizeof(BindingRows))
                cap = 0
                builder.rows = &direct
                builder.extent = mask_size(ev.domsize, dep[r])
                builder.capacity = &cap
                select(angular, r, dep[r], _accept_binding, &builder)
                if direct.count < state.rows[j].count:
                    _finish_bindings(&direct, cap)
                    kept[r] = direct
                    values[r] = acb_vec_alloc(direct.count) if direct.count else NULL
                    for i in range(direct.count):
                        source = binding_rank(state.rows + j, binding_index(&direct, i))
                        acb_swap(values[r] + i, state.value[j] + source)
                    _release_value(&state, j)
                    transferred += 1
                    continue
                free(direct.index)
            kept[r] = state.rows[j]
            state.rows[j].index = NULL
            values[r] = state.value[j]
            state.value[j] = NULL
            transferred += 1
    except:
        for r in range(transferred):
            if values[r] != NULL:
                _acb_vec_clear(values[r], kept[r].count)
                values[r] = NULL
            free(kept[r].index)
            memset(kept + r, 0, sizeof(BindingRows))
        raise
    finally:
        _state_free(&state)
        free(number)
    return 1
