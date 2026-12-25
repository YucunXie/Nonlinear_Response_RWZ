# distutils: language = c++
# cython: language_level=3, boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True, auto_pickle=False
from cpython.buffer cimport PyBUF_C_CONTIGUOUS, PyBuffer_Release, PyObject_GetBuffer, Py_buffer
from cpython.long cimport PyLong_AsLongLong
from cython.parallel cimport prange
from libc.stddef cimport size_t
from libc.stdint cimport INT64_MAX, INT64_MIN, int64_t, uint64_t
from libc.stdlib cimport free, qsort
from libc.string cimport memcmp, memcpy, memset
from libcpp.vector cimport vector

from numeric.flint_api cimport *
from numeric._common cimport *
from numeric._evaluator cimport (
    AcceptBinding, Evaluator, EvaluatorData, Topology,
    evaluator_static_selected, evaluator_topology, evaluator_topology_free,
)

cdef enum:
    SQ = 0
    SP = 1
    SOBJ = 2
    SINT = 3
    KPOLY = 0
    KR = 1
    KS = 2
    CHUNK = 8

cdef enum:
    STEP_FIELD = 0
    STEP_LAYOUT = 1
    STEP_RECORD = 2
    STEP_PINF = 3
    STEP_S = 4
    STEP_D = 5
    STEP_WIDTH = 6

cdef enum:
    GROUP_STEPS_FIRST = 0
    GROUP_STEPS_END = 1
    GROUP_FIELDS_FIRST = 2
    GROUP_FIELDS_END = 3
    GROUP_WIDTH = 4


cdef struct Set:
    int64_t k
    const int64_t *fld
    int64_t *radix
    int64_t first
    int64_t nblock
    int64_t states

cdef struct Block:
    int64_t set
    int64_t *dig
    int64_t *din
    int64_t dout
    int64_t tsize
    int64_t offset

cdef struct BoundDigit:
    int64_t J
    int64_t digit

cdef struct BindingRange:
    int64_t first
    int64_t end

cdef struct Layout:
    int64_t out
    int64_t nset
    int64_t maxrank
    int64_t nblock
    int64_t size
    Set *sets
    Block *blocks
    int64_t nJ
    int64_t *multipole
    int64_t *group_of_digit
    int64_t *group_start
    int64_t *block_order
    int64_t *set_index
    int64_t index_capacity

cdef struct Ser:
    bint borrowed
    Layout *L
    int exact
    int64_t lo
    int64_t hi
    int64_t size
    acb_ptr v

cdef struct PowerRange:
    int64_t lo
    int64_t hi

cdef struct FieldRes:
    int done
    int64_t pinf
    int64_t size
    acb_ptr *rp
    Ser *R

cdef struct Piece:
    int64_t power
    acb_ptr X
    Ser *Lser

cdef struct LevelBuf:
    int64_t int_cap
    int64_t *ints
    int64_t acb_cap
    acb_ptr vec

cdef struct DescendPool:
    int64_t depth
    LevelBuf *levels

cdef inline void _pool_ensure_level(DescendPool *pool, int64_t r, int64_t nints, int64_t nacb, acb_ptr *out_vec, int64_t **out_ints) noexcept nogil:
    cdef int64_t new_depth
    cdef LevelBuf *lv
    if r >= pool.depth:
        new_depth = max(r + 1, count_product(pool.depth, 2) if pool.depth else 8)
        pool.levels = <LevelBuf *>xrealloc_array(pool.levels, new_depth, sizeof(LevelBuf))
        memset(pool.levels + pool.depth, 0, <size_t>(new_depth - pool.depth) * sizeof(LevelBuf))
        pool.depth = new_depth
    lv = pool.levels + r
    if nints > lv.int_cap:
        lv.int_cap = max(nints, count_product(lv.int_cap, 2) if lv.int_cap else 64)
        lv.ints = <int64_t *>xrealloc_array(lv.ints, lv.int_cap, sizeof(int64_t))
    memset(lv.ints, 0, <size_t>nints * sizeof(int64_t))
    if nacb > lv.acb_cap:
        if lv.vec != NULL:
            _acb_vec_clear(lv.vec, lv.acb_cap)
        lv.acb_cap = max(nacb, count_product(lv.acb_cap, 2) if lv.acb_cap else 64)
        lv.vec = acb_vec_alloc(lv.acb_cap)
    out_ints[0] = lv.ints
    out_vec[0] = lv.vec

cdef inline void _pool_free(DescendPool *pool) noexcept nogil:
    cdef int64_t i
    for i in range(pool.depth):
        free(pool.levels[i].ints)
        if pool.levels[i].vec != NULL:
            _acb_vec_clear(pool.levels[i].vec, pool.levels[i].acb_cap)
    free(pool.levels)
    memset(pool, 0, sizeof(DescendPool))


cdef struct Prob:
    slong prec
    int threads
    ThreadError *err
    vector[void *] *allocs

    int64_t nf, na, nnu, nn
    const int64_t *rank
    const int64_t *fname
    const int64_t *field_alias
    const int64_t *object_alias
    const int64_t *sobj
    const int64_t *astart
    const int64_t *aJ
    const int64_t *adim
    const int64_t *adom
    const int64_t *dstart
    acb_ptr nu

    int64_t nl
    Layout *lay
    const int64_t *rec_rest
    const int64_t *rest_identity
    const int64_t *slot_start
    const int64_t *slot_field
    const int64_t *slot_kind
    const int64_t *slot_obj
    const int64_t *slot_j
    const int64_t *slot_name
    const int64_t *leaf_start
    const int64_t *leaf_off
    const int64_t *term_start
    const int64_t *term_kind
    const int64_t *term_m
    const int64_t *term_root

    int64_t nroot, nleaf
    BindingRows *root_rows
    const int64_t *root_support
    const int64_t *support_first
    const int64_t *support_name
    const int64_t *support_start
    const int64_t *support_digit
    Names *rdep
    acb_ptr *rval
    acb_ptr leaf

    int64_t no
    const int64_t *obj_field
    const int64_t *obj_kind
    const int64_t *obj_layout
    const int64_t *obj_record
    const int64_t *obj_jmax
    const int64_t *obj_range
    const int64_t *obj_used
    int64_t *derivative_start
    PowerRange *derivative_range
    Ser ***E
    Ser **Sf
    Ser *scal
    Ser **W
    Ser **Wf
    FieldRes *res


cdef inline bint failed(const Prob *P) noexcept nogil:
    return P.err.failed()

cdef inline void fail(Prob *P, const char *fmt, long a=0, long b=0, long c=0, long d=0) noexcept nogil:
    P.err.set(fmt, a, b, c, d)

cdef inline void *keep(Prob *P, void *pointer) noexcept nogil:
    P.allocs.push_back(pointer)
    return pointer

cdef inline int64_t *scratch(int64_t n) noexcept nogil:
    return <int64_t *>xcalloc(n if n > 0 else 1, sizeof(int64_t))


cdef acb_ptr _decode_balls(dict problem, str name, int64_t *count) except NULL:
    cdef object seq = problem[name]
    cdef Py_ssize_t n = len(seq), i
    cdef acb_ptr v = acb_vec_alloc(n + 1)
    try:
        for i in range(n):
            decode_acb(v + i, seq[i])
    except BaseException:
        _acb_vec_clear(v, n + 1)
        raise
    count[0] = n
    return v


cdef inline int64_t nallowed(const Prob *P, int64_t f) noexcept nogil:
    return P.astart[f + 1] - P.astart[f]

cdef inline int64_t dim_of(const Prob *P, int64_t f, int64_t digit) noexcept nogil:
    return P.adim[P.astart[f] + digit]

cdef inline int64_t J_of(const Prob *P, int64_t f, int64_t digit) noexcept nogil:
    return P.aJ[P.astart[f] + digit]

cdef inline uint64_t fields_hash(const int64_t *fields, int64_t k) noexcept nogil:
    cdef uint64_t h = <uint64_t>k + <uint64_t>0x9e3779b97f4a7c15
    cdef int64_t i
    for i in range(k):
        h ^= <uint64_t>fields[i]
        h *= <uint64_t>0xbf58476d1ce4e5b9
        h ^= h >> 31
    return h

cdef int bound_order(const void *a, const void *b) noexcept nogil:
    cdef int64_t x = (<const BoundDigit *>a).J
    cdef int64_t y = (<const BoundDigit *>b).J
    return (x > y) - (x < y)

cdef BindingRange matching_bindings(const Prob *P, Layout *L, int64_t f, int64_t digit) noexcept nogil:
    cdef int64_t g, J, a, b, m
    cdef BindingRange result
    if f == L.out:
        g = L.group_of_digit[digit]
    else:
        J = J_of(P, f, digit)
        a, b = 0, L.nJ
        while a < b:
            m = a + (b - a) // 2
            if L.multipole[m] < J:
                a = m + 1
            else:
                b = m
        if a == L.nJ or L.multipole[a] != J:
            result.first = result.end = 0
            return result
        g = a
    result.first = L.group_start[g]
    result.end = L.group_start[g + 1]
    return result

cdef void build_layout(Prob *P, Layout *L, int64_t out, int64_t nset,
                       const int64_t *k, const int64_t *fields) noexcept nogil:
    cdef int64_t cap = 1, nblock = 0, offset = 0
    cdef int64_t s, j, i, d, b, g, width, rest, ndigit
    cdef int64_t *storage
    cdef uint64_t pos
    cdef Set *S
    cdef Block *B
    cdef BoundDigit *digits
    L.out = out
    L.nset = nset
    L.sets = <Set *>xcalloc(nset + 1, sizeof(Set))
    while cap <= count_product(nset, 2):
        cap = count_product(cap, 2)
    L.index_capacity = cap
    L.set_index = <int64_t *>keep(P, scratch(cap))
    for s in range(nset):
        S = L.sets + s
        S.k = k[s]
        S.fld = fields
        fields += S.k
        L.maxrank = max(L.maxrank, S.k)
        S.first = nblock
        S.nblock = S.states = 1
        S.radix = <int64_t *>keep(P, scratch(S.k + 1))
        for j in range(S.k + 1):
            S.radix[j] = nallowed(P, out if j == S.k else S.fld[j])
            S.nblock = count_product(S.nblock, S.radix[j])
            if j < S.k:
                S.states = count_product(S.states, 2)
        nblock = count_sum(nblock, S.nblock)
        pos = fields_hash(S.fld, S.k) & <uint64_t>(cap - 1)
        while L.set_index[pos]:
            pos = (pos + 1) & <uint64_t>(cap - 1)
        L.set_index[pos] = s + 1
    L.nblock = nblock
    L.blocks = <Block *>xcalloc(nblock + 1, sizeof(Block))
    ndigit = nallowed(P, out)
    digits = <BoundDigit *>xmalloc_array(ndigit + 1, sizeof(BoundDigit))
    L.multipole = <int64_t *>keep(P, scratch(ndigit + 1))
    L.group_of_digit = <int64_t *>keep(P, scratch(ndigit + 1))
    for d in range(ndigit):
        digits[d].J = J_of(P, out, d)
        digits[d].digit = d
    qsort(digits, ndigit, sizeof(BoundDigit), bound_order)
    for i in range(ndigit):
        if i == 0 or digits[i].J != digits[i - 1].J:
            L.multipole[L.nJ] = digits[i].J
            L.nJ += 1
        L.group_of_digit[digits[i].digit] = L.nJ - 1
    free(digits)
    L.group_start = <int64_t *>keep(P, scratch(L.nJ + 1))
    L.block_order = <int64_t *>keep(P, scratch(nblock + 1))
    for s in range(nset):
        S = L.sets + s
        width = count_sum(count_product(2, S.k), 1)
        storage = <int64_t *>keep(P, scratch(count_sum(count_product(S.nblock, width), 1)))
        for b in range(S.nblock):
            B = L.blocks + S.first + b
            B.set = s
            B.dig = storage + b * width
            B.din = B.dig + S.k + 1
            rest = b
            for j in range(S.k, -1, -1):
                B.dig[j] = rest % S.radix[j]
                rest //= S.radix[j]
            B.dout = dim_of(P, out, B.dig[S.k])
            B.tsize = B.dout
            for j in range(S.k):
                B.din[j] = dim_of(P, S.fld[j], B.dig[j])
                B.tsize = count_product(B.tsize, B.din[j])
            B.offset = offset
            offset = count_sum(offset, count_product(S.states, B.tsize))
            L.group_start[L.group_of_digit[B.dig[S.k]] + 1] += 1
    for g in range(L.nJ):
        L.group_start[g + 1] += L.group_start[g]
    for b in range(nblock):
        B = L.blocks + b
        g = L.group_of_digit[B.dig[L.sets[B.set].k]]
        L.block_order[L.group_start[g]] = b
        L.group_start[g] += 1
    for g in range(L.nJ, 0, -1):
        L.group_start[g] = L.group_start[g - 1]
    L.group_start[0] = 0
    L.size = offset

cdef inline int64_t find_set(Layout *L, int64_t k, const int64_t *fields) noexcept nogil:
    cdef uint64_t mask = <uint64_t>(L.index_capacity - 1), pos = fields_hash(fields, k) & mask
    cdef int64_t s
    while L.set_index[pos]:
        s = L.set_index[pos] - 1
        if L.sets[s].k == k and (k == 0 or memcmp(L.sets[s].fld, fields, k * sizeof(int64_t)) == 0):
            return s
        pos = (pos + 1) & mask
    return -1


cdef struct Desc:
    int64_t k
    int64_t *fld
    int64_t *dig
    int64_t *din
    int64_t dout
    int64_t odig

cdef inline Desc description(int64_t *storage, int64_t width) noexcept nogil:
    cdef Desc d
    d.k = d.dout = d.odig = 0
    d.fld = storage
    d.dig = storage + width
    d.din = storage + 2 * width
    return d

cdef inline Desc block_desc(Layout *L, Block *B) noexcept nogil:
    cdef Set *S = L.sets + B.set
    cdef Desc d
    d.k = S.k
    d.fld = <int64_t *>S.fld
    d.dig = B.dig
    d.din = B.din
    d.dout = B.dout
    d.odig = B.dig[S.k]
    return d

cdef inline int64_t desc_size(const Desc *d) noexcept nogil:
    cdef int64_t j, n = d.dout
    for j in range(d.k):
        n = count_product(n, d.din[j])
    return n

cdef void merged(const Prob *P, const Desc *x, int64_t t, const Desc *b, int64_t *origin, Desc *d) noexcept nogil:
    cdef int64_t i = 0, j = 0
    d.k = 0
    while i < x.k or j < b.k:
        if i == t:
            i += 1
            continue
        if j >= b.k or (i < x.k and P.rank[x.fld[i]] < P.rank[b.fld[j]]):
            d.fld[d.k] = x.fld[i]
            d.dig[d.k] = x.dig[i]
            d.din[d.k] = x.din[i]
            origin[d.k] = i
            i += 1
        else:
            d.fld[d.k] = b.fld[j]
            d.dig[d.k] = b.dig[j]
            d.din[d.k] = b.din[j]
            origin[d.k] = -1 - j
            j += 1
        d.k += 1
    d.dout = x.dout
    d.odig = x.odig

cdef void contract(Prob *P, acb_ptr T, const Desc *td, const int64_t *origin,
                   acb_srcptr X, const Desc *xd, int64_t t, acb_srcptr B, const Desc *bd,
                   int64_t *xs, bint accumulate=True) noexcept nogil:
    cdef int64_t dc = xd.din[t]
    cdef int64_t *bs
    cdef int64_t *tx
    cdef int64_t *tb
    cdef int64_t *digits
    cdef int64_t j, u, xc, bc, index = 0, o, xo, bo
    if bd.dout != dc:
        fail(P, "a composition of legs of dimensions %ld and %ld", dc, bd.dout)
        return
    bs = xs + xd.k + 1
    tx = bs + bd.k + 1
    tb = tx + td.k + 1
    digits = tb + td.k + 1
    xs[xd.k] = 1
    for j in range(xd.k - 1, -1, -1):
        xs[j] = xs[j + 1] * xd.din[j]
    bs[bd.k] = 1
    for j in range(bd.k - 1, -1, -1):
        bs[j] = bs[j + 1] * bd.din[j]
    xc = xs[t + 1]
    bc = bs[0]
    for u in range(td.k):
        if origin[u] >= 0:
            tx[u] = xs[origin[u] + 1]
            tb[u] = 0
        else:
            tx[u] = 0
            tb[u] = bs[-origin[u]]
    for o in range(td.dout):
        memset(digits, 0, td.k * sizeof(int64_t))
        xo = o * xs[0]
        bo = 0
        while True:
            if accumulate:
                acb_dot(T + index, T + index, 0, X + xo, xc, B + bo, bc, dc, P.prec)
            else:
                acb_dot(T + index, NULL, 0, X + xo, xc, B + bo, bc, dc, P.prec)
            index += 1
            u = td.k - 1
            while u >= 0:
                digits[u] += 1
                if digits[u] < td.din[u]:
                    xo += tx[u]
                    bo += tb[u]
                    break
                xo -= tx[u] * (digits[u] - 1)
                bo -= tb[u] * (digits[u] - 1)
                digits[u] = 0
                u -= 1
            if u < 0:
                break


cdef inline int64_t state_digit(int64_t state, int64_t place) noexcept nogil:
    return (state >> place) & 1 if <uint64_t>place < 8 * sizeof(int64_t) else 0

cdef int64_t merged_state(const Desc *d, const int64_t *origin, int64_t xstate, int64_t bstate) noexcept nogil:
    cdef int64_t s = 0, u, bit
    for u in range(d.k - 1, -1, -1):
        bit = state_digit(xstate, origin[u]) if origin[u] >= 0 else state_digit(bstate, -1 - origin[u])
        s = (s << 1) | bit
    return s

cdef inline int64_t power_count(int64_t lo, int64_t hi) noexcept nogil:
    if hi < lo:
        return 0
    if lo < 0 and hi >= 0:
        return count_sum(count_sum(-(lo + 1), hi), 2)
    return count_sum(hi - lo, 1)

cdef Ser *ser_new(Layout *L, int64_t lo, int64_t hi) noexcept nogil:
    cdef Ser *s = <Ser *>xcalloc(1, sizeof(Ser))
    s.L = L
    s.lo = lo
    s.hi = hi
    s.size = L.size if L != NULL else 1
    s.v = acb_vec_alloc(count_sum(count_product(power_count(lo, hi), s.size), 1))
    return s

cdef void ser_free(Ser *s) noexcept nogil:
    if s != NULL:
        if not s.borrowed:
            _acb_vec_clear(s.v, count_sum(count_product(power_count(s.lo, s.hi), s.size), 1))
        free(s)

cdef Ser *relabel_series(Ser *source, Layout *layout) noexcept nogil:
    cdef Ser *view
    if source == NULL:
        return NULL
    view = <Ser *>xmalloc_array(1, sizeof(Ser))
    view[0] = source[0]
    view.L, view.borrowed = layout, True
    return view

cdef inline acb_ptr ser_at(Prob *P, Ser *s, int64_t p, const char *what) noexcept nogil:
    if s.lo <= p <= s.hi:
        return s.v + (p - s.lo) * s.size
    if not s.exact and p <= s.hi:
        P.err.set_WithStr(what, <long>p, <long>s.lo, <long>s.hi, "infinity")
    return NULL


cdef inline void join_range(PowerRange *dest, int64_t lo, int64_t hi) noexcept nogil:
    if hi < lo:
        return
    if dest.hi < dest.lo:
        dest.lo, dest.hi = lo, hi
    else:
        dest.lo = min(dest.lo, lo)
        dest.hi = max(dest.hi, hi)

cdef void derivative_ranges(Prob *P, TableSet ts, dict problem) except *:
    cdef int64_t nrow = 0, i, o, j
    cdef const int64_t *rows = ts.i64(problem, b"object_derivative_ranges", &nrow)
    cdef const int64_t *base
    cdef PowerRange *r
    P.derivative_start = <int64_t *>keep(P, scratch(P.no + 1))
    for o in range(P.no):
        P.derivative_start[o + 1] = count_sum(P.derivative_start[o], P.obj_jmax[o] + 1)
    P.derivative_range = <PowerRange *>keep(P, xcalloc(P.derivative_start[P.no] + 1, sizeof(PowerRange)))
    for o in range(P.no):
        r = P.derivative_range + P.derivative_start[o]
        base = P.obj_range + 2 * o
        r[0].lo, r[0].hi = base[0], base[1]
        for j in range(1, P.obj_jmax[o] + 1):
            r[j].lo, r[j].hi = 1, 0
    for i in range(0, nrow, 4):
        join_range(P.derivative_range + P.derivative_start[rows[i]] + rows[i + 1], rows[i + 2], rows[i + 3])
    for o in range(P.no):
        r = P.derivative_range + P.derivative_start[o]
        for j in range(P.obj_jmax[o], 1, -1):
            if r[j].hi >= r[j].lo:
                join_range(r + j - 1, r[j].lo, r[0].hi)


cdef int64_t scalar_reach(const Prob *P) noexcept nogil:
    cdef int64_t reach = 3, o, j
    cdef const int64_t *bounds
    cdef const PowerRange *r
    for o in range(P.no):
        r = P.derivative_range + P.derivative_start[o]
        for j in range(1, P.obj_jmax[o] + 1):
            if r[j].hi >= r[j].lo:
                reach = max(reach, r[j - 1].hi - r[j].lo)
        if P.sobj[P.obj_field[o]] == o and P.obj_used[o]:
            bounds = P.obj_range + 2 * o
            if bounds[1] >= bounds[0]:
                reach = max(reach, bounds[1] - bounds[0])
    return reach

cdef void scalar_series(Prob *P, int64_t reach) noexcept nogil:
    cdef slong prec = P.prec
    cdef int64_t k, fld, a
    cdef fmpz_t angular
    cdef acb_t nu2, two_lp1, neg_2lp5, c
    cdef Ser *f
    cdef Ser *invf
    cdef Ser *W
    cdef Ser *Wf
    P.scal = <Ser *>xcalloc(2, sizeof(Ser))
    f = ser_new(NULL, -1, 0)
    f.exact = 1
    acb_set_si(f.v, -1)
    acb_one(f.v + 1)
    invf = ser_new(NULL, -reach, 0)
    for k in range(reach + 1):
        acb_one(invf.v + k)
    P.scal[0], P.scal[1] = f[0], invf[0]
    free(f)
    free(invf)
    P.W = <Ser **>xcalloc(P.na + 1, sizeof(Ser *))
    P.Wf = <Ser **>xcalloc(P.na + 1, sizeof(Ser *))
    fmpz_init(angular)
    acb_init(nu2)
    acb_init(two_lp1)
    acb_init(neg_2lp5)
    acb_init(c)
    for fld in range(P.nf):
        acb_mul(nu2, P.nu + fld, P.nu + fld, prec)
        for a in range(P.astart[fld], P.astart[fld + 1]):
            if P.aJ[a] < 2:
                continue
            angular_integer(angular, P.aJ[a])
            fmpz_add_ui(angular, angular, 2)
            acb_set_fmpz(two_lp1, angular)
            acb_add_ui(neg_2lp5, two_lp1, 3, prec)
            acb_neg(neg_2lp5, neg_2lp5)
            W = ser_new(NULL, -4, 0)
            W.exact = 1
            acb_set_si(W.v, 3)
            acb_set(W.v + 1, neg_2lp5)
            acb_set(W.v + 2, two_lp1)
            acb_zero(W.v + 3)
            acb_set(W.v + 4, nu2)
            Wf = ser_new(NULL, -reach, 0)
            for k in range(reach + 1):
                acb_set(Wf.v + reach - k, nu2)
            acb_add(Wf.v + reach - 2, Wf.v + reach - 2, two_lp1, prec)
            acb_set_si(c, -3)
            acb_add(Wf.v + reach - 3, Wf.v + reach - 3, c, prec)
            P.W[a], P.Wf[a] = W, Wf
    fmpz_clear(angular)
    acb_clear(nu2)
    acb_clear(two_lp1)
    acb_clear(neg_2lp5)
    acb_clear(c)


cdef acb_srcptr root_value(Prob *P, int64_t root, const int64_t *nameidx) noexcept nogil:
    cdef int64_t index = 0, stride = 1, n
    cdef Names dep
    cdef size_t word
    cdef uint64_t bits
    if root < 0 or root >= P.nroot or P.rval[root] == NULL:
        fail(P, "root %ld is out of range or uninitialized", root)
        return NULL
    dep = P.rdep[root]
    for word in range(name_width(dep)):
        bits = name_word(dep, word)
        while bits:
            n = 64 * word + rwz_ctz(bits)
            if nameidx[n] < 0:
                fail(P, "a coefficient depends on a multipole its term does not bind (root %ld)", root)
                return NULL
            index = count_sum(index, count_product(nameidx[n], stride))
            stride = count_product(stride, P.dstart[n + 1] - P.dstart[n])
            bits &= bits - 1
    index = binding_rank(P.root_rows + root, index)
    if index < 0:
        fail(P, "root %ld has no instance %ld", root, index)
        return NULL
    return P.rval[root] + index

cdef inline void binomial(acb_ptr w, int64_t n, int64_t k) noexcept nogil:
    cdef fmpz_t b
    fmpz_init(b)
    fmpz_bin_uiui(b, <ulong>n, <ulong>k)
    acb_set_fmpz(w, b)
    fmpz_clear(b)

cdef void add_key_weights(acb_ptr dest, int64_t clo, int64_t chi, int kind, int64_t m,
                          acb_srcptr a, acb_ptr w, slong prec) noexcept nogil:
    cdef int64_t p, p_hi, j
    if acb_is_zero(a):
        return
    if kind == KPOLY:
        if clo <= m <= chi:
            acb_add(dest + (m - clo), dest + (m - clo), a, prec)
        return
    if kind == KR:
        if clo <= -m <= chi:
            acb_add(dest + (-m - clo), dest + (-m - clo), a, prec)
        return
    p_hi = min(chi, -m)
    for p in range(clo, p_hi + 1):
        j = -m - p
        binomial(w, m + j - 1, j)
        acb_addmul(dest + (p - clo), a, w, prec)


cdef struct Work:
    Prob *P
    Ser *target
    DescendPool *pool
    acb_ptr c
    int64_t clo
    int64_t chi
    int64_t m
    int64_t cap
    int64_t *field
    Ser **src
    int64_t *restlo
    int64_t *resthi
    int64_t wlo
    int64_t whi

cdef inline void work_ensure(Work *w, Prob *P, Ser *target, DescendPool *pool, int64_t n) noexcept nogil:
    cdef int64_t width = n + 1
    w.P = P
    w.target = target
    w.pool = pool
    w.m = 0
    if width > w.cap:
        w.cap = max(width, 16)
        free(w.field)
        free(w.src)
        w.field = scratch(count_product(3, w.cap))
        w.restlo = w.field + w.cap
        w.resthi = w.restlo + w.cap
        w.src = <Ser **>xmalloc_array(w.cap, sizeof(Ser *))

cdef inline void work_free(Work *w) noexcept nogil:
    free(w.field)
    free(w.src)
    memset(w, 0, sizeof(Work))

cdef bint work_window(Work *w) noexcept nogil:
    cdef int64_t elo = w.clo, ehi = w.chi, r
    while elo <= ehi and acb_is_zero(w.c + (elo - w.clo)):
        elo += 1
    while ehi >= elo and acb_is_zero(w.c + (ehi - w.clo)):
        ehi -= 1
    w.restlo[w.m] = w.resthi[w.m] = 0
    for r in range(w.m - 1, -1, -1):
        w.restlo[r] = w.restlo[r + 1] + w.src[r].lo
        w.resthi[r] = w.resthi[r + 1] + w.src[r].hi
    w.wlo = w.target.lo - ehi
    w.whi = w.target.hi - elo
    return elo <= ehi

cdef Ser *object_series(Prob *P, int64_t o, int64_t j) noexcept nogil:
    if o < 0:
        fail(P, "an object placeholder has no infinity series in the stage")
        return NULL
    if j > P.obj_jmax[o]:
        fail(P, "object %ld read at derivative %ld above its maximum", o, j)
        return NULL
    if P.E[o][j] == NULL:
        fail(P, "object %ld (field %ld) read before its field's step", o, P.obj_field[o])
        return NULL
    return P.E[o][j]

cdef inline Block *result_block(Layout *L, int64_t s, const Desc *d) noexcept nogil:
    cdef Set *S = L.sets + s
    cdef int64_t index = 0, j
    for j in range(d.k):
        index = index * S.radix[j] + d.dig[j]
    return L.blocks + S.first + index * S.radix[d.k] + d.odig

cdef void land(Work *w, const Desc *d, const int64_t *bits, acb_srcptr X, int64_t acc) noexcept nogil:
    cdef Layout *L = w.target.L
    cdef int64_t s = find_set(L, d.k, d.fld), state = 0, j, n, p, i
    cdef Block *B
    cdef acb_srcptr c
    cdef acb_ptr T
    if s < 0:
        fail(w.P, "a composed term lands outside the field sets of its layout")
        return
    B = result_block(L, s, d)
    for j in range(d.k - 1, -1, -1):
        state = (state << 1) | bits[j]
    n = desc_size(d)
    if n != B.tsize:
        fail(w.P, "a composed tensor of %ld entries for a block of %ld", n, B.tsize)
        return
    for p in range(w.target.lo, w.target.hi + 1):
        i = p - acc
        if i < w.clo or i > w.chi:
            continue
        c = w.c + (i - w.clo)
        if acb_is_zero(c):
            continue
        T = w.target.v + (p - w.target.lo) * w.target.size + B.offset + state * B.tsize
        _acb_vec_scalar_addmul(T, X, n, c, w.P.prec)

cdef void map_identity(Work *w, const Desc *input, const int64_t *bits) noexcept nogil:
    cdef int64_t i, j, power, state, s, hit
    cdef BindingRange bindings
    cdef Block *B
    cdef Desc d
    cdef Ser *Y
    cdef acb_ptr T
    cdef acb_srcptr value
    cdef int64_t stack_states[64]
    cdef int64_t *states
    if w.m == 0:
        s = find_set(w.target.L, 1, input.fld)
        if s < 0:
            fail(w.P, "an identity state outside its target layout")
            return
        B = result_block(w.target.L, s, input)
        for power in range(max(w.target.lo, w.clo), min(w.target.hi, w.chi) + 1):
            T = w.target.v + (power - w.target.lo) * w.target.size + B.offset + bits[0] * B.tsize
            for i in range(input.dout):
                acb_add(T + i * (input.dout + 1), T + i * (input.dout + 1), w.c + power - w.clo, w.P.prec)
        return
    Y = w.src[0]
    bindings = matching_bindings(w.P, Y.L, input.fld[0], input.dig[0])
    states = &stack_states[0] if Y.L.maxrank < 64 else scratch(Y.L.maxrank + 1)
    for hit in range(bindings.first, bindings.end):
        B = Y.L.blocks + Y.L.block_order[hit]
        d = block_desc(Y.L, B)
        d.odig = input.odig
        for state in range(Y.L.sets[B.set].states):
            for j in range(d.k):
                states[j] = state_digit(state, j)
            for power in range(max(Y.lo, w.wlo), min(Y.hi, w.whi) + 1):
                value = Y.v + (power - Y.lo) * Y.size + B.offset + state * B.tsize
                if not _acb_vec_is_zero(value, B.tsize):
                    land(w, &d, states, value, power)
    if states != &stack_states[0]:
        free(states)

cdef void descend(Work *w, int64_t r, const Desc *d, const int64_t *bits, acb_srcptr X, int64_t acc) noexcept nogil:
    cdef Prob *P = w.P
    cdef int64_t t = 0, stop = d.k, field, m, hit, width, n, i, sb, u
    cdef Ser *E
    cdef Layout *LB
    cdef BindingRange bindings
    cdef Block *B
    cdef Desc bd, td
    cdef int64_t *storage = NULL
    cdef int64_t *origin
    cdef int64_t *nbits
    cdef acb_ptr Y = NULL
    cdef acb_srcptr Ei, Bs
    if failed(P):
        return
    if r == w.m:
        land(w, d, bits, X, acc)
        return
    field = w.field[r]
    while t < stop:
        m = t + (stop - t) // 2
        if P.rank[d.fld[m]] < P.rank[field]:
            t = m + 1
        else:
            stop = m
    if t == d.k or d.fld[t] != field:
        fail(P, "a placeholder whose leg is no leg of its term")
        return
    E = w.src[r]
    LB = E.L
    bindings = matching_bindings(P, LB, d.fld[t], d.dig[t])
    for hit in range(bindings.first, bindings.end):
        B = LB.blocks + LB.block_order[hit]
        bd = block_desc(LB, B)
        width = count_sum(count_sum(d.k, bd.k), 1)
        n = d.dout
        for u in range(d.k):
            if u != t:
                n = count_product(n, d.din[u])
        for u in range(bd.k):
            n = count_product(n, bd.din[u])
        _pool_ensure_level(w.pool, r, count_product(10, width), n, &Y, &storage)
        td = description(storage, width)
        origin = storage + 3 * width
        nbits = origin + width
        merged(P, d, t, &bd, origin, &td)
        for i in range(E.lo, E.hi + 1):
            if acc + i + w.restlo[r + 1] > w.whi or acc + i + w.resthi[r + 1] < w.wlo:
                continue
            Ei = E.v + (i - E.lo) * E.size + B.offset
            for sb in range(LB.sets[B.set].states):
                Bs = Ei + sb * B.tsize
                if _acb_vec_is_zero(Bs, B.tsize):
                    continue
                contract(P, Y, &td, origin, X, d, t, Bs, &bd, storage + 5 * width, False)
                for u in range(td.k):
                    nbits[u] = bits[origin[u]] if origin[u] >= 0 else state_digit(sb, -1 - origin[u])
                descend(w, r + 1, &td, nbits, Y, acc + i)
        if failed(P):
            return


cdef inline void binding_digits(int64_t b, int64_t nleg, const int64_t *radix, int64_t *dig) noexcept nogil:
    cdef int64_t j
    for j in range(nleg, -1, -1):
        dig[j] = b % radix[j]
        b //= radix[j]

cdef void rest_values(Work *work, int64_t rest, int64_t *nameidx, acb_ptr w,
                      int64_t *storage, acb_ptr *cbuf, int64_t *ccap) noexcept nogil:
    cdef Prob *P = work.P
    cdef Ser *target = work.target
    cdef slong prec = P.prec
    cdef int64_t out = target.L.out, identity = P.rest_identity[rest]
    cdef int64_t s0 = P.slot_start[rest], ns = P.slot_start[rest + 1] - s0, width = ns + 1
    cdef int64_t *radix = storage
    cdef int64_t *dig = radix + width
    cdef int64_t *bits = dig + width
    cdef Desc d
    cdef int64_t nbind = 1, sumhi = 0
    cdef int64_t j, f, n, o, kind, t0, nt, edge, t, m, clo, chi, r, demanded, cneed, b, leaf
    cdef Ser *E
    cdef PowerRange *bounds
    cdef acb_srcptr X, a
    for j in range(ns):
        f = P.slot_field[s0 + j]
        if P.slot_kind[s0 + j] == SINT:
            n = P.slot_name[s0 + j]
            radix[j] = P.dstart[n + 1] - P.dstart[n]
        else:
            radix[j] = nallowed(P, f)
        nbind = count_product(nbind, radix[j])
    radix[ns] = nallowed(P, out)
    nbind = count_product(nbind, radix[ns])
    if identity:
        nbind = radix[ns]
    for j in range(ns):
        if P.slot_kind[s0 + j] != SOBJ or P.slot_obj[s0 + j] < 0:
            continue
        o = P.slot_obj[s0 + j]
        if not P.obj_used[o]:
            return
        bounds = P.derivative_range + P.derivative_start[o] + P.slot_j[s0 + j]
        if bounds.hi < bounds.lo:
            return
    for j in range(ns):
        if P.slot_kind[s0 + j] != SOBJ:
            continue
        f = P.slot_field[s0 + j]
        E = object_series(P, P.slot_obj[s0 + j], P.slot_j[s0 + j])
        if E == NULL:
            return
        work.field[work.m] = f
        work.src[work.m] = E
        work.m += 1
        sumhi += E.hi
    t0 = P.term_start[rest]
    nt = P.term_start[rest + 1] - t0
    if nt == 0:
        return
    edge = INT64_MIN
    for t in range(t0, t0 + nt):
        kind, m = P.term_kind[t], P.term_m[t]
        edge = max(edge, m if kind == KPOLY else -m)
    chi, clo = edge, target.lo - sumhi
    for r in range(work.m):
        demanded = target.lo - edge - (sumhi - work.src[r].hi)
        if demanded < work.src[r].lo:
            fail(P, "rest %ld reads field %ld at infinity down to %ld, its range starts at %ld",
                 rest, work.field[r], demanded, work.src[r].lo)
    if failed(P) or chi < clo:
        return
    work.clo, work.chi = clo, chi
    cneed = power_count(clo, chi)
    if cneed > ccap[0]:
        if cbuf[0] != NULL:
            _acb_vec_clear(cbuf[0], ccap[0])
        ccap[0] = max(cneed, 64)
        cbuf[0] = acb_vec_alloc(ccap[0])
    work.c = cbuf[0]
    for b in range(nbind):
        if identity:
            dig[0] = dig[ns] = b
        else:
            binding_digits(b, ns, radix, dig)
        memset(bits, 0, width * sizeof(int64_t))
        X = NULL
        if not identity:
            leaf = P.leaf_off[P.leaf_start[rest] + b]
            if leaf < 0:
                continue
            X = P.leaf + leaf
        d = description(bits + width, width)
        for j in range(ns):
            kind = P.slot_kind[s0 + j]
            if kind == SINT:
                continue
            f = P.slot_field[s0 + j]
            d.fld[d.k] = f
            d.dig[d.k] = dig[j]
            d.din[d.k] = dim_of(P, f, dig[j])
            bits[d.k] = kind == SP
            d.k += 1
        d.dout = dim_of(P, out, dig[ns])
        d.odig = dig[ns]
        for n in range(P.nn):
            nameidx[n] = -1
        for j in range(ns + 1):
            if j < ns and P.slot_kind[s0 + j] == SINT:
                nameidx[P.slot_name[s0 + j]] = dig[j]
                continue
            f = P.slot_field[s0 + j] if j < ns else out
            if P.fname[f] >= 0:
                nameidx[P.fname[f]] = P.adom[P.astart[f] + dig[j]]
        _acb_vec_zero(work.c, cneed)
        for t in range(t0, t0 + nt):
            a = root_value(P, P.term_root[t], nameidx)
            if a == NULL:
                break
            add_key_weights(work.c, clo, chi, <int>P.term_kind[t], P.term_m[t], a, w, prec)
        if failed(P):
            break
        if work_window(work):
            if identity:
                map_identity(work, &d, bits)
            else:
                descend(work, 0, &d, bits, X, 0)
        if failed(P):
            break


cdef void record_part(Prob *P, int64_t first, int64_t last, int64_t nchunk, int64_t *next_chunk,
                      Ser *target) noexcept nogil:
    cdef acb_t w
    cdef int64_t *nameidx = scratch(P.nn + 1)
    cdef int64_t *storage = NULL
    cdef int64_t storage_cap = 0, ccap = 0, chunk, rest, ns, need
    cdef acb_ptr cbuf = NULL
    cdef DescendPool pool
    cdef Work work
    memset(&pool, 0, sizeof(DescendPool))
    memset(&work, 0, sizeof(Work))
    acb_init(w)
    while not failed(P):
        chunk = rwz_atomic_add(next_chunk, 1)
        if chunk >= nchunk:
            break
        for rest in range(first + chunk * CHUNK, min(first + (chunk + 1) * CHUNK, last)):
            ns = P.slot_start[rest + 1] - P.slot_start[rest]
            work_ensure(&work, P, target, &pool, ns)
            need = count_product(6, ns + 1)
            if need > storage_cap:
                storage_cap = max(need, 64)
                storage = <int64_t *>xrealloc_array(storage, storage_cap, sizeof(int64_t))
            memset(storage, 0, <size_t>need * sizeof(int64_t))
            rest_values(&work, rest, nameidx, w, storage, &cbuf, &ccap)
            if failed(P):
                break
    if cbuf != NULL:
        _acb_vec_clear(cbuf, ccap)
    free(storage)
    work_free(&work)
    _pool_free(&pool)
    free(nameidx)
    acb_clear(w)

cdef void record_values(Prob *P, int64_t record, Ser *target) noexcept nogil:
    cdef int64_t first = P.rec_rest[record], last = P.rec_rest[record + 1]
    cdef int64_t nchunk = (last - first + CHUNK - 1) // CHUNK
    cdef int64_t active = min(nchunk, <int64_t>P.threads), next_chunk = 0, i, n
    cdef Ser **part
    if target.hi < target.lo or not active or failed(P):
        return
    if active == 1:
        record_part(P, first, last, nchunk, &next_chunk, target)
        return
    n = count_product(power_count(target.lo, target.hi), target.size)
    part = <Ser **>xcalloc(active, sizeof(Ser *))
    for i in range(active):
        part[i] = ser_new(target.L, target.lo, target.hi)
    for i in prange(active, schedule='static', num_threads=<int>active):
        record_part(P, first, last, nchunk, &next_chunk, part[i])
    if not failed(P):
        for i in range(active):
            _acb_vec_add(target.v, target.v, part[i].v, n, P.prec)
    for i in range(active):
        ser_free(part[i])
    free(part)


cdef void compose_sources(Prob *P, Layout *L, acb_ptr T, acb_srcptr X,
                          int64_t l, bint divided=False) noexcept nogil:
    cdef int64_t b, t, o, hit, width, s, sx, sg, st, cap = 0, need
    cdef Block *B
    cdef Block *G
    cdef Block *TB
    cdef Desc d, gd, td
    cdef Ser *S
    cdef Layout *LS
    cdef BindingRange bindings
    cdef int64_t *storage = NULL
    cdef int64_t *origin
    cdef acb_srcptr Sl, Xs, Gs
    for b in range(L.nblock):
        if failed(P):
            break
        B = L.blocks + b
        d = block_desc(L, B)
        for t in range(d.k):
            o = P.sobj[d.fld[t]]
            if o < 0 or not P.obj_used[o] or P.obj_range[2 * o] > P.obj_range[2 * o + 1]:
                continue
            S = P.Sf[o] if divided else P.E[o][0]
            if S == NULL:
                fail(P, "the source of field %ld read before its step", d.fld[t])
                free(storage)
                return
            Sl = ser_at(P, S, l, "a lower source")
            if Sl == NULL:
                continue
            LS = S.L
            bindings = matching_bindings(P, LS, d.fld[t], d.dig[t])
            for hit in range(bindings.first, bindings.end):
                G = LS.blocks + LS.block_order[hit]
                if G.dig[LS.sets[G.set].k] != d.dig[t]:
                    continue
                gd = block_desc(LS, G)
                width = count_sum(count_sum(d.k, gd.k), 1)
                need = count_product(9, width)
                if need > cap:
                    cap = max(need, 64)
                    storage = <int64_t *>xrealloc_array(storage, cap, sizeof(int64_t))
                memset(storage, 0, <size_t>need * sizeof(int64_t))
                td = description(storage, width)
                origin = storage + 3 * width
                merged(P, &d, t, &gd, origin, &td)
                s = find_set(L, td.k, td.fld)
                if s < 0:
                    free(storage)
                    fail(P, "a state rule lands outside the layout")
                    return
                TB = result_block(L, s, &td)
                for sx in range(L.sets[B.set].states):
                    if not (sx >> t & 1):
                        continue
                    Xs = X + B.offset + sx * B.tsize
                    if _acb_vec_is_zero(Xs, B.tsize):
                        continue
                    for sg in range(LS.sets[G.set].states):
                        Gs = Sl + G.offset + sg * G.tsize
                        if _acb_vec_is_zero(Gs, G.tsize):
                            continue
                        st = merged_state(&td, origin, sx, sg)
                        contract(P, T + TB.offset + st * TB.tsize, &td, origin, Xs, &d, t,
                                 Gs, &gd, storage + 4 * width)
    free(storage)


cdef void hadamard(acb_ptr v, int64_t n, acb_ptr temp, slong prec) noexcept nogil:
    cdef int64_t step = 1, a, j
    while step < n:
        a = 0
        while a < n:
            for j in range(a, a + step):
                acb_add(temp, v + j, v + j + step, prec)
                acb_sub(v + j + step, v + j, v + j + step, prec)
                acb_swap(v + j, temp)
            a += 2 * step
        step *= 2

cdef void infinity_projector(Prob *P, Layout *L, acb_ptr X, bint minus) noexcept nogil:
    cdef int64_t s, i, j, n, b, e
    cdef Set *S
    cdef Block *B
    cdef acb_ptr scale, dual, base
    cdef acb_t value
    acb_init(value)
    for s in range(L.nset):
        S = L.sets + s
        scale = acb_vec_alloc(S.states)
        dual = acb_vec_alloc(S.states)
        acb_one(scale)
        n = 1
        for j in range(S.k):
            for i in range(n):
                acb_mul(scale + n + i, scale + i, P.nu + S.fld[j], P.prec)
                if minus:
                    acb_neg(scale + n + i, scale + n + i)
            n *= 2
        for i in range(n):
            acb_inv(dual + i, scale + i, P.prec)
            acb_mul_2exp_si(dual + i, dual + i, -S.k)
        for b in range(S.first, S.first + S.nblock):
            B = L.blocks + b
            for e in range(B.tsize):
                base = X + B.offset + e
                acb_dot(value, NULL, 0, base, B.tsize, scale, 1, n, P.prec)
                for i in range(n):
                    acb_mul(base + i * B.tsize, value, dual + i, P.prec)
        _acb_vec_clear(scale, n)
        _acb_vec_clear(dual, n)
    acb_clear(value)

cdef void spectral_off(Prob *P, Layout *L, acb_ptr X, acb_srcptr w) noexcept nogil:
    cdef slong prec = P.prec
    cdef int64_t s, k, n, i, bit, j, b, entry
    cdef Set *S
    cdef Block *B
    cdef acb_ptr scale, inverse, g, v, base
    cdef acb_t e, x, y
    for s in range(L.nset):
        S = L.sets + s
        k, n = S.k, S.states
        scale = acb_vec_alloc(n)
        inverse = acb_vec_alloc(n)
        g = acb_vec_alloc(n)
        v = acb_vec_alloc(n)
        acb_init(e)
        acb_init(x)
        acb_init(y)
        acb_one(scale)
        for i in range(1, n):
            bit = i & -i
            j = rwz_ctz(<uint64_t>bit)
            acb_mul(scale + i, scale + (i ^ bit), P.nu + S.fld[j], prec)
        for i in range(n):
            acb_inv(inverse + i, scale + i, prec)
            acb_mul_2exp_si(inverse + i, inverse + i, -k)
            if i == 0 or i == n - 1:
                continue
            acb_zero(e)
            for j in range(k):
                if i >> j & 1:
                    acb_sub(e, e, P.nu + S.fld[j], prec)
                else:
                    acb_add(e, e, P.nu + S.fld[j], prec)
            acb_sub(x, e, w, prec)
            acb_add(y, e, w, prec)
            acb_mul(x, x, y, prec)
            acb_inv(g + i, x, prec)
        for b in range(S.first, S.first + S.nblock):
            B = L.blocks + b
            for entry in range(B.tsize):
                base = X + B.offset + entry
                for i in range(n):
                    acb_mul(v + i, base + i * B.tsize, scale + i, prec)
                hadamard(v, n, x, prec)
                acb_zero(v)
                acb_zero(v + n - 1)
                for i in range(1, n - 1):
                    acb_mul(v + i, v + i, g + i, prec)
                hadamard(v, n, x, prec)
                for i in range(n):
                    acb_mul(base + i * B.tsize, v + i, inverse + i, prec)
        _acb_vec_clear(scale, n)
        _acb_vec_clear(inverse, n)
        _acb_vec_clear(g, n)
        _acb_vec_clear(v, n)
        acb_clear(e)
        acb_clear(x)
        acb_clear(y)


cdef Ser *S_over_f(Prob *P, int64_t o) noexcept nogil:
    cdef Ser *S
    cdef Ser *r
    cdef int64_t lo, hi, k, n
    cdef acb_ptr T
    if P.Sf[o] != NULL:
        return P.Sf[o]
    S = P.E[o][0]
    if S == NULL:
        return NULL
    lo, hi, n = S.lo, S.hi, S.size
    r = ser_new(S.L, lo, hi)
    for k in range(hi, lo - 1, -1):
        T = r.v + (k - lo) * n
        if k == hi:
            _acb_vec_set(T, S.v + (k - lo) * n, n)
        else:
            _acb_vec_add(T, T + n, S.v + (k - lo) * n, n, P.prec)
    P.Sf[o] = r
    return r

cdef void derivative_power(Prob *P, Ser *Y, Ser *out, int form, int64_t k) noexcept nogil:
    cdef Layout *L = Y.L
    cdef slong prec = P.prec
    cdef Ser *f = &P.scal[0]
    cdef Ser *invf = &P.scal[1]
    cdef acb_ptr T = out.v + (k - out.lo) * out.size
    cdef acb_t x
    cdef int64_t j, i, l, b, t, fld, a, s
    cdef Block *B
    cdef Set *S
    cdef Ser *Wser
    cdef acb_srcptr Yi, qcoef, wl, y
    cdef acb_ptr z
    acb_init(x)
    if form == 1:
        j = k + 1
        if j != 0 and Y.lo <= j <= Y.hi:
            acb_set_si(x, j)
            _acb_vec_scalar_addmul(T, Y.v + (j - Y.lo) * Y.size, L.size, x, prec)
    else:
        for j in range(max(Y.lo, k + 1 - f.hi), min(Y.hi, k + 1 - f.lo) + 1):
            if j:
                acb_mul_si(x, f.v + (k - j + 1 - f.lo), j, prec)
                _acb_vec_scalar_addmul(T, Y.v + (j - Y.lo) * Y.size, L.size, x, prec)
    for i in range(Y.lo, Y.hi + 1):
        if failed(P):
            break
        l = k - i
        Yi = Y.v + (i - Y.lo) * Y.size
        qcoef = ser_at(P, invf, l, "1/f") if form == 1 else NULL
        for b in range(L.nblock):
            if failed(P):
                break
            B = L.blocks + b
            S = L.sets + B.set
            for t in range(S.k):
                fld = S.fld[t]
                a = P.astart[fld] + B.dig[t]
                Wser = P.W[a] if form == 0 else P.Wf[a]
                if Wser == NULL:
                    fail(P, "no potential for field %ld", fld)
                    break
                wl = ser_at(P, Wser, l, "V + nu^2")
                for s in range(S.states):
                    y = Yi + B.offset + s * B.tsize
                    z = T + B.offset + (s ^ (<int64_t>1 << t)) * B.tsize
                    if not (s >> t & 1):
                        if form == 0:
                            if l == 0:
                                _acb_vec_add(z, z, y, B.tsize, prec)
                        elif qcoef != NULL:
                            _acb_vec_scalar_addmul(z, y, B.tsize, qcoef, prec)
                    elif wl != NULL:
                        _acb_vec_scalar_addmul(z, y, B.tsize, wl, prec)
        compose_sources(P, L, T, Yi, l, form == 1)
    acb_clear(x)

cdef void derivative(Prob *P, Ser *Y, Ser *out, int form) noexcept nogil:
    cdef int64_t s, t, o, k, n = power_count(out.lo, out.hi)
    cdef Layout *L = Y.L
    if failed(P):
        return
    if form == 1:
        for s in range(L.nset):
            for t in range(L.sets[s].k):
                o = P.sobj[L.sets[s].fld[t]]
                if o >= 0:
                    S_over_f(P, o)
    for k in prange(n, schedule='static', chunksize=1, num_threads=P.threads):
        derivative_power(P, Y, out, form, out.lo + k)

cdef void subtract_potential(Prob *P, Layout *L, int64_t x, Ser *T, Ser *Y) noexcept nogil:
    cdef int64_t b, n, k, j
    cdef Block *B
    cdef Ser *Wx
    cdef acb_srcptr w, y
    cdef acb_ptr t
    for b in range(L.nblock):
        if failed(P):
            break
        B = L.blocks + b
        Wx = P.W[P.astart[x] + B.dig[L.sets[B.set].k]]
        if Wx == NULL:
            fail(P, "no potential for field %ld", x)
            break
        n = L.sets[B.set].states * B.tsize
        for k in range(T.lo, T.hi + 1):
            for j in range(Y.lo, Y.hi + 1):
                w = ser_at(P, Wx, k - j, "V + nu^2")
                if w != NULL:
                    t = T.v + (k - T.lo) * L.size + B.offset
                    y = Y.v + (j - Y.lo) * L.size + B.offset
                    _acb_vec_scalar_submul(t, y, n, w, P.prec)

cdef Ser *operator_of(Prob *P, Ser *Y, int64_t lo, int64_t hi, int64_t dy_hi, int64_t x) noexcept nogil:
    cdef Ser *DY = ser_new(Y.L, lo, dy_hi)
    cdef Ser *R = ser_new(Y.L, lo, hi)
    derivative(P, Y, DY, 0)
    derivative(P, DY, R, 0)
    subtract_potential(P, Y.L, x, R, Y)
    ser_free(Y)
    ser_free(DY)
    return R

cdef Ser *operator_series(Prob *P, Layout *L, acb_srcptr X, int64_t q, int64_t x) noexcept nogil:
    cdef Ser *Y = ser_new(L, q, q)
    _acb_vec_set(Y.v, X, L.size)
    return operator_of(P, Y, 0, q, q, x)


cdef void derivatives(Prob *P, int64_t o) noexcept nogil:
    cdef int64_t j
    cdef PowerRange bounds
    cdef Ser *prev
    cdef Ser *result
    if not P.obj_used[o]:
        return
    for j in range(1, P.obj_jmax[o] + 1):
        if failed(P):
            return
        bounds = P.derivative_range[P.derivative_start[o] + j]
        if bounds.hi < bounds.lo:
            continue
        prev = P.E[o][j - 1]
        result = ser_new(prev.L, bounds.lo, bounds.hi)
        derivative(P, prev, result, 1)
        P.E[o][j] = result

cdef void relabel_object(Prob *P, int64_t o) noexcept nogil:
    cdef int64_t j, previous = P.object_alias[o]
    for j in range(P.obj_jmax[o] + 1):
        P.E[o][j] = relabel_series(P.E[previous][j], P.lay + P.obj_layout[o])

cdef void record_object(Prob *P, int64_t o) noexcept nogil:
    cdef const int64_t *bounds
    if P.object_alias[o] >= 0:
        relabel_object(P, o)
        return
    bounds = P.obj_range + 2 * o
    P.E[o][0] = ser_new(P.lay + P.obj_layout[o], bounds[0], bounds[1])
    if P.obj_used[o]:
        record_values(P, P.obj_record[o], P.E[o][0])
    derivatives(P, o)

cdef void store_piece(Prob *P, Piece *piece, Layout *L, acb_srcptr X, int64_t power, int64_t field) noexcept nogil:
    piece.power = power
    piece.X = acb_vec_alloc(L.size)
    _acb_vec_set(piece.X, X, L.size)
    piece.Lser = operator_series(P, L, X, power, field)

cdef inline int64_t radial_pieces(int64_t p_inf) noexcept nogil:
    return count_sum(p_inf, 2) if p_inf >= 0 else 0

cdef void field_step(Prob *P, const int64_t *row) noexcept nogil:
    cdef slong prec = P.prec
    cdef int64_t x = row[STEP_FIELD], Sobj = row[STEP_S], Dobj = row[STEP_D], pinf = row[STEP_PINF]
    cdef Layout *LX = P.lay + row[STEP_LAYOUT]
    cdef int64_t E = LX.size, Rlo, Rhi, np = 0, i, p, q, npieces, nq
    cdef int64_t dlo, dhi, slo, shi, k
    cdef FieldRes *F = P.res + x
    cdef int sign
    cdef Piece *pieces
    cdef acb_ptr Fv, term, local
    cdef acb_t w, z
    cdef acb_srcptr Lp, Rk
    cdef Ser *D
    cdef Ser *S
    cdef Ser *Y
    cdef Ser *LD
    if P.field_alias[x] >= 0:
        F[0] = P.res[P.field_alias[x]]
        if Sobj >= 0:
            relabel_object(P, Sobj)
        if Dobj >= 0:
            relabel_object(P, Dobj)
        return
    Rlo = 0 if pinf >= 0 else INT64_MAX
    Rhi = pinf
    if Sobj >= 0 and P.obj_used[Sobj] and P.obj_range[2 * Sobj] <= P.obj_range[2 * Sobj + 1]:
        Rlo = min(Rlo, P.obj_range[2 * Sobj])
        Rhi = max(Rhi, P.obj_range[2 * Sobj + 1])
    if Rlo <= Rhi:
        F.R = ser_new(LX, Rlo, Rhi)
        record_values(P, row[STEP_RECORD], F.R)
        if failed(P):
            return
    nq = radial_pieces(pinf)
    npieces = count_product(2, count_sum(pinf, 1) if pinf >= 0 else 0)
    pieces = <Piece *>xcalloc(npieces + 1, sizeof(Piece))
    Fv = acb_vec_alloc(E)
    term = acb_vec_alloc(E)
    local = acb_vec_alloc(E)
    acb_init(w)
    acb_init(z)
    acb_set(w, P.nu + x)
    for p in range(pinf, -1, -1):
        if failed(P):
            break
        _acb_vec_set(Fv, F.R.v + (p - F.R.lo) * E, E)
        for i in range(np):
            Lp = ser_at(P, pieces[i].Lser, p, "L of a piece")
            if Lp != NULL:
                _acb_vec_sub(Fv, Fv, Lp, E, prec)
        _acb_vec_zero(local, E)
        for sign in range(-1, 2, 2):
            _acb_vec_set(term, Fv, E)
            infinity_projector(P, LX, term, sign < 0)
            acb_mul_si(z, w, (p + 1) * sign, prec)
            acb_mul_2exp_si(z, z, 1)
            acb_inv(z, z, prec)
            _acb_vec_scalar_addmul(local, term, E, z, prec)
        store_piece(P, pieces + np, LX, local, p + 1, x)
        Lp = ser_at(P, pieces[np].Lser, p, "L of a piece")
        if Lp != NULL:
            _acb_vec_sub(Fv, Fv, Lp, E, prec)
        np += 1
        spectral_off(P, LX, Fv, w)
        store_piece(P, pieces + np, LX, Fv, p, x)
        np += 1
    F.pinf, F.size = pinf, E
    F.rp = <acb_ptr *>xcalloc(nq + 1, sizeof(acb_ptr))
    for q in range(nq):
        F.rp[q] = acb_vec_alloc(E)
    for i in range(np):
        q = pieces[i].power
        _acb_vec_add(F.rp[q], F.rp[q], pieces[i].X, E, prec)
        _acb_vec_clear(pieces[i].X, E)
        ser_free(pieces[i].Lser)
    free(pieces)
    F.done = 1
    _acb_vec_clear(Fv, E)
    _acb_vec_clear(term, E)
    _acb_vec_clear(local, E)
    acb_clear(w)
    acb_clear(z)
    if failed(P):
        return

    if Dobj >= 0 and P.obj_used[Dobj] and P.obj_range[2 * Dobj] <= P.obj_range[2 * Dobj + 1]:
        dlo, dhi = P.obj_range[2 * Dobj], P.obj_range[2 * Dobj + 1]
        D = ser_new(LX, dlo, dhi)
        for k in range(max(dlo, <int64_t>0), min(dhi, nq - 1) + 1):
            _acb_vec_set(D.v + (k - dlo) * E, F.rp[k], E)
        P.E[Dobj][0] = D
        derivatives(P, Dobj)
    if Sobj >= 0 and P.obj_used[Sobj] and P.obj_range[2 * Sobj] <= P.obj_range[2 * Sobj + 1]:
        slo, shi = P.obj_range[2 * Sobj], P.obj_range[2 * Sobj + 1]
        S = ser_new(LX, slo, shi)
        if F.R != NULL:
            for k in range(slo, shi + 1):
                Rk = ser_at(P, F.R, k, "a raw end value")
                if Rk != NULL:
                    _acb_vec_set(S.v + (k - slo) * E, Rk, E)
        if nq > 0:
            Y = ser_new(LX, 0, nq - 1)
            for q in range(nq):
                _acb_vec_set(Y.v + q * E, F.rp[q], E)
            LD = operator_of(P, Y, slo, shi, max(shi, nq - 1), x)
            for k in range(slo, shi + 1):
                _acb_vec_sub(S.v + (k - slo) * E, S.v + (k - slo) * E, LD.v + (k - slo) * E, E, prec)
            ser_free(LD)
        P.E[Sobj][0] = S
        derivatives(P, Sobj)
    ser_free(F.R)
    F.R = NULL


cdef struct RootGroup:
    EvaluatorData *ev
    Py_buffer roots
    Py_buffer numbers
    bint has_roots
    bint has_numbers

cdef struct RootSelection:
    Prob *P
    EvaluatorData *ev
    const int64_t *numbers

cdef void select_digits(RootSelection *q, Names dep, int64_t name, int64_t entry, int64_t stop,
                        int64_t index, int64_t stride, AcceptBinding accept, void *builder) noexcept nogil:
    cdef int64_t j, next_stride
    while name < q.ev.nfree and not has_name(dep, name):
        name += 1
    if name == q.ev.nfree:
        accept(builder, index)
        return
    while entry < stop and q.P.support_name[entry] < name:
        entry += 1
    next_stride = count_product(stride, q.ev.domsize[name])
    if entry < stop and q.P.support_name[entry] == name:
        for j in range(q.P.support_start[entry], q.P.support_start[entry + 1]):
            select_digits(q, dep, name + 1, entry + 1, stop, index + stride * q.P.support_digit[j], next_stride, accept, builder)
    else:
        for j in range(q.ev.domsize[name]):
            select_digits(q, dep, name + 1, entry, stop, index + stride * j, next_stride, accept, builder)

cdef void select_root(void *context, int64_t r, Names dep, AcceptBinding accept, void *builder) noexcept nogil:
    cdef RootSelection *q = <RootSelection *>context
    cdef int64_t s = q.P.root_support[q.numbers[r]], first, stop, j
    if s < 0:
        return
    first, stop = q.P.support_first[s], q.P.support_first[s + 1]
    for j in range(first, stop):
        if has_name(dep, q.P.support_name[j]):
            select_digits(q, dep, 0, first, stop, 0, 1, accept, builder)
            return
    accept(builder, -1)

cdef void root_values(Prob *P, tuple kernels) except *:
    cdef Py_ssize_t nkernel = len(kernels), k
    cdef RootGroup *groups = <RootGroup *>xcalloc(nkernel + 1, sizeof(RootGroup))
    cdef RootGroup *group
    cdef Topology *topology = NULL
    cdef int64_t *union_roots = NULL
    cdef int64_t total = 0, at = 0, n, r, number
    cdef const int64_t *numbers
    cdef Names *dep
    cdef BindingRows *rows
    cdef RootSelection selection
    cdef acb_ptr *values
    cdef Evaluator ev
    P.rdep = <Names *>keep(P, xcalloc(P.nroot + 1, sizeof(Names)))
    P.root_rows = <BindingRows *>keep(P, xcalloc(P.nroot + 1, sizeof(BindingRows)))
    selection.P = P
    P.rval = <acb_ptr *>xcalloc(P.nroot + 1, sizeof(acb_ptr))
    try:
        for k in range(nkernel):
            evaluator, roots, kernel_numbers = kernels[k]
            if not isinstance(evaluator, Evaluator):
                raise TypeError("a root kernel requires a numeric._evaluator.Evaluator")
            ev = <Evaluator>evaluator
            group = groups + k
            group.ev = &ev.data
            PyObject_GetBuffer(roots, &group.roots, PyBUF_C_CONTIGUOUS)
            group.has_roots = True
            PyObject_GetBuffer(kernel_numbers, &group.numbers, PyBUF_C_CONTIGUOUS)
            group.has_numbers = True
            if group.roots.len != group.numbers.len:
                raise ValueError("a kernel's roots and their numbers differ in length")
            total = count_sum(total, group.roots.len // sizeof(int64_t))
        if nkernel:
            union_roots = scratch(total + 1)
            for k in range(nkernel):
                n = groups[k].roots.len // sizeof(int64_t)
                memcpy(union_roots + at, groups[k].roots.buf, n * sizeof(int64_t))
                at += n
            topology = evaluator_topology(groups[0].ev, total, union_roots)
            free(union_roots)
            union_roots = NULL
        for k in range(nkernel):
            group = groups + k
            n = group.roots.len // sizeof(int64_t)
            numbers = <const int64_t *>group.numbers.buf
            for r in range(n):
                if numbers[r] < 0 or numbers[r] >= P.nroot:
                    raise IndexError(f"root number {numbers[r]} outside 0..{P.nroot - 1}")
            dep = <Names *>xcalloc(n + 1, sizeof(Names))
            rows = <BindingRows *>xcalloc(n + 1, sizeof(BindingRows))
            selection.ev, selection.numbers = group.ev, numbers
            values = <acb_ptr *>xcalloc(n + 1, sizeof(acb_ptr))
            try:
                evaluator_static_selected(group.ev, n, <const int64_t *>group.roots.buf, dep, rows, values,
                                          P.threads, topology, select_root, &selection)
                for r in range(n):
                    number = numbers[r]
                    P.rdep[number] = dep[r]
                    P.root_rows[number] = rows[r]
                    rows[r].index = NULL
                    P.rval[number] = values[r]
                    values[r] = NULL
            finally:
                for r in range(n):
                    if values[r] != NULL:
                        _acb_vec_clear(values[r], rows[r].count)
                    free(rows[r].index)
                free(rows)
                free(values)
                free(dep)
    finally:
        free(union_roots)
        evaluator_topology_free(topology)
        for k in range(nkernel):
            if groups[k].has_roots:
                PyBuffer_Release(&groups[k].roots)
            if groups[k].has_numbers:
                PyBuffer_Release(&groups[k].numbers)
        free(groups)


cdef struct Schedule:
    const int64_t *steps
    int64_t ngroup
    const int64_t *groups
    const int64_t *group_fields

cdef void load_problem(Prob *P, TableSet ts, dict problem, Schedule *tasks) except *:
    cdef int64_t n, l
    cdef const int64_t *lout
    cdef const int64_t *lstart
    cdef const int64_t *setk
    cdef const int64_t *setfs
    cdef const int64_t *setf
    P.prec = PyLong_AsLongLong(problem["prec"])
    P.threads = <int>max(<int64_t>1, PyLong_AsLongLong(problem.get("threads", 1)))
    P.rank = ts.i64(problem, b"field_rank", &P.nf)
    P.fname = ts.i64(problem, b"field_name")
    P.field_alias = ts.i64(problem, b"field_alias")
    P.object_alias = ts.i64(problem, b"object_alias")
    P.sobj = ts.i64(problem, b"field_source")
    P.astart = ts.i64(problem, b"allowed_start")
    P.aJ = ts.i64(problem, b"allowed_J")
    P.adim = ts.i64(problem, b"allowed_dim")
    P.adom = ts.i64(problem, b"allowed_domain")
    P.nu = _decode_balls(problem, "field_nu", &P.nnu)
    P.dstart = ts.i64(problem, b"domain_start", &n)
    P.nn = n - 1
    lout = ts.i64(problem, b"layout_out", &P.nl)
    lstart = ts.i64(problem, b"layout_set_start")
    setk = ts.i64(problem, b"set_k")
    setfs = ts.i64(problem, b"set_field_start")
    setf = ts.i64(problem, b"set_field")
    P.rec_rest = ts.i64(problem, b"record_rest_start")
    P.rest_identity = ts.i64(problem, b"rest_identity")
    P.slot_start = ts.i64(problem, b"slot_start")
    P.slot_field = ts.i64(problem, b"slot_field")
    P.slot_kind = ts.i64(problem, b"slot_kind")
    P.slot_obj = ts.i64(problem, b"slot_object")
    P.slot_j = ts.i64(problem, b"slot_derivative")
    P.slot_name = ts.i64(problem, b"slot_name")
    P.leaf_start = ts.i64(problem, b"leaf_start")
    P.leaf_off = ts.i64(problem, b"leaf_offset")
    P.term_start = ts.i64(problem, b"term_start")
    P.term_kind = ts.i64(problem, b"term_kind")
    P.term_m = ts.i64(problem, b"term_m")
    P.term_root = ts.i64(problem, b"term_root")
    P.nroot = PyLong_AsLongLong(problem["roots"])
    P.root_support = ts.i64(problem, b"root_support")
    P.support_first = ts.i64(problem, b"support_first")
    P.support_name = ts.i64(problem, b"support_name")
    P.support_start = ts.i64(problem, b"support_start")
    P.support_digit = ts.i64(problem, b"support_digit")
    P.leaf = _decode_balls(problem, "leaf_values", &P.nleaf)
    P.obj_field = ts.i64(problem, b"object_field", &P.no)
    P.obj_kind = ts.i64(problem, b"object_kind")
    P.obj_layout = ts.i64(problem, b"object_layout")
    P.obj_record = ts.i64(problem, b"object_record")
    P.obj_jmax = ts.i64(problem, b"object_jmax")
    P.obj_range = ts.i64(problem, b"object_range")
    P.obj_used = ts.i64(problem, b"object_used")
    tasks.groups = ts.i64(problem, b"groups", &tasks.ngroup)
    tasks.group_fields = ts.i64(problem, b"group_fields")
    tasks.steps = ts.i64(problem, b"steps", NULL)
    P.na = P.astart[P.nf]
    P.res = <FieldRes *>xcalloc(P.nf + 1, sizeof(FieldRes))
    P.lay = <Layout *>xcalloc(P.nl + 1, sizeof(Layout))
    for l in range(P.nl):
        build_layout(P, P.lay + l, lout[l], lstart[l + 1] - lstart[l], setk + lstart[l], setf + setfs[lstart[l]])


cdef void run_groups(Prob *P, const Schedule *tasks) noexcept nogil:
    cdef int64_t o, g, i
    cdef const int64_t *G
    P.E = <Ser ***>xcalloc(P.no + 1, sizeof(Ser **))
    P.Sf = <Ser **>xcalloc(P.no + 1, sizeof(Ser *))
    for o in range(P.no):
        P.E[o] = <Ser **>xcalloc(P.obj_jmax[o] + 2, sizeof(Ser *))
    for g in range(tasks.ngroup // GROUP_WIDTH):
        if failed(P):
            return
        G = tasks.groups + g * GROUP_WIDTH
        for i in range(G[GROUP_STEPS_FIRST], G[GROUP_STEPS_END]):
            if failed(P):
                return
            field_step(P, tasks.steps + STEP_WIDTH * i)
        for i in range(G[GROUP_FIELDS_FIRST], G[GROUP_FIELDS_END]):
            for o in range(P.no):
                if failed(P):
                    return
                if P.obj_kind[o] >= 2 and P.obj_field[o] == tasks.group_fields[i]:
                    record_object(P, o)


cdef void release(Prob *P) noexcept nogil:
    cdef int i
    cdef int64_t o, j, a, f, q, r, l
    cdef size_t alloc
    cdef FieldRes *F
    cdef Ser *scalar_value
    if P.E != NULL:
        for o in range(P.no):
            if P.E[o] != NULL:
                for j in range(P.obj_jmax[o] + 1):
                    ser_free(P.E[o][j])
                free(P.E[o])
        free(P.E)
    if P.Sf != NULL:
        for o in range(P.no):
            ser_free(P.Sf[o])
        free(P.Sf)
    if P.scal != NULL:
        for i in range(2):
            scalar_value = &P.scal[i]
            _acb_vec_clear(scalar_value.v, power_count(scalar_value.lo, scalar_value.hi) + 1)
        free(P.scal)
    for a in range(P.na):
        if P.W != NULL:
            ser_free(P.W[a])
        if P.Wf != NULL:
            ser_free(P.Wf[a])
    free(P.W)
    free(P.Wf)
    if P.res != NULL:
        for f in range(P.nf):
            if P.field_alias[f] >= 0:
                continue
            F = P.res + f
            ser_free(F.R)
            if not F.done:
                continue
            for q in range(radial_pieces(F.pinf)):
                if F.rp[q] != NULL:
                    _acb_vec_clear(F.rp[q], F.size)
            free(F.rp)
        free(P.res)
    if P.nu != NULL:
        _acb_vec_clear(P.nu, P.nnu + 1)
    if P.rval != NULL:
        for r in range(P.nroot):
            if P.rval[r] != NULL:
                _acb_vec_clear(P.rval[r], P.root_rows[r].count)
            free(P.root_rows[r].index)
        free(P.rval)
    if P.leaf != NULL:
        _acb_vec_clear(P.leaf, P.nleaf + 1)
    if P.lay != NULL:
        for l in range(P.nl):
            free(P.lay[l].sets)
            free(P.lay[l].blocks)
        free(P.lay)
    if P.allocs != NULL:
        for alloc in range(P.allocs.size()):
            free(P.allocs[0][alloc])


def run(problem):
    cdef Prob P
    cdef ThreadError err
    cdef vector[void *] allocs
    cdef Schedule tasks
    cdef TableSet ts = TableSet()
    cdef tuple root_owners = ()
    cdef int64_t f, q
    cdef FieldRes *F
    if not isinstance(problem, dict):
        raise TypeError("the completion problem must be a dict")
    memset(&P, 0, sizeof(Prob))
    memset(&tasks, 0, sizeof(Schedule))
    P.err = &err
    P.allocs = &allocs
    try:
        load_problem(&P, ts, <dict>problem, &tasks)
        root_owners = tuple((<dict>problem)["root_kernels"])
        root_values(&P, root_owners)
        derivative_ranges(&P, ts, <dict>problem)
        with nogil:
            scalar_series(&P, scalar_reach(&P))
            run_groups(&P, &tasks)
        if err.failed():
            raise ValueError((<bytes>err.c_str()).decode("utf-8"))
        owned = {}
        for f in range(P.nf):
            F = P.res + f
            if not F.done or P.field_alias[f] >= 0:
                continue
            owned[f] = [(q, take_balls(F.rp + q, F.size)) for q in range(radial_pieces(F.pinf))]
        pieces = [(f, power, values) for f in range(P.nf) if P.res[f].done
                  for power, values in owned[P.field_alias[f] if P.field_alias[f] >= 0 else f]]
        return {"pieces": pieces}
    finally:
        release(&P)
