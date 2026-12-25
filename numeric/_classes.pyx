# distutils: language = c++
# cython: language_level=3, boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True
from cpython.buffer cimport PyBUF_C_CONTIGUOUS, PyBUF_FORMAT, Py_buffer
from cpython.bytes cimport PyBytes_AS_STRING, PyBytes_FromStringAndSize
from cython.parallel cimport parallel, prange, threadid
from libc.stdint cimport INT64_MAX, int32_t, int64_t, uint8_t, uint64_t
from libc.stdlib cimport free, qsort
from libc.string cimport memcmp, memcpy, memset
from libcpp.vector cimport vector
from openmp cimport omp_get_wtime

import numpy as np

from numeric.flint_api cimport (
    _acb_vec_add,
    _acb_vec_clear,
    _acb_vec_is_zero,
    _acb_vec_scalar_addmul,
    _acb_vec_set,
    acb_addmul,
    acb_clear,
    acb_dot,
    acb_init,
    acb_is_zero,
    acb_ptr,
    acb_set_fmpq,
    acb_srcptr,
    acb_swap,
    acb_t,
    fmpq_clear,
    fmpq_init,
    fmpq_is_zero,
    fmpq_mul_fmpz,
    fmpq_neg,
    fmpq_one,
    fmpq_pow_si,
    fmpq_sub,
    fmpq_t,
    fmpq_zero,
    fmpz_add,
    fmpz_add_ui,
    fmpz_addmul_ui,
    fmpz_bin_uiui,
    fmpz_clear,
    fmpz_init,
    fmpz_set_ui,
    fmpz_t,
    slong,
)
from numeric._common cimport (
    BindingRows,
    FlatMap4,
    NamePool,
    Names,
    NativeBalls,
    SpanPool,
    TableSet,
    _BallView,
    acb_vec_alloc,
    array_bytes,
    binding_index,
    binding_rank,
    count_product,
    count_sum,
    decode_acb,
    int64_row_order,
    intern_words,
    mask_digits,
    mask_offset,
    mask_size,
    name_bit,
    name_word,
    names_clear,
    names_difference,
    names_from_rows,
    names_init,
    names_intersection,
    names_union,
    put_int64,
    pylong_of_fmpz,
    round_up_64,
    rwz_atomic_or,
    rwz_ctz,
    rwz_popcount,
    take_balls,
    word_count,
    xcalloc,
    xmalloc_array,
    xrealloc_array,
)
from numeric._evaluator cimport (
    AcceptBinding,
    Evaluator,
    evaluator_static_selected,
)


ctypedef struct _ClassArena:
    void **items
    int64_t n, capacity


cdef void *_class_alloc(_ClassArena *a, size_t count, size_t width) noexcept nogil:
    if a.n == a.capacity:
        a.capacity = count_product(a.capacity, 2) if a.capacity else 16
        a.items = <void **>xrealloc_array(a.items, a.capacity, sizeof(void *))
    a.items[a.n] = xcalloc(count, width)
    a.n += 1
    return a.items[a.n - 1]


cdef void _class_clear_arena(_ClassArena *a) noexcept nogil:
    cdef int64_t i
    for i in range(a.n):
        free(a.items[i])
    free(a.items)


ctypedef struct _ClassRowTable:
    const char *data
    int64_t n, width
    int size


cdef void _class_rows(TableSet pin, object tables, const char *name, int64_t width, _ClassRowTable *rows) except *:
    cdef Py_buffer *view
    cdef bytes fmt
    cdef str key = name.decode("ascii")
    table = np.asarray(tables[key])
    if not table.dtype.isnative:
        table = table.astype(table.dtype.newbyteorder("="))
    view = pin.pin_buffer(table, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT)
    fmt = <bytes>view.format if view.format != NULL else b"B"
    if (not ((view.itemsize == 4 and fmt.endswith(b"i")) or
             (view.itemsize == 8 and fmt.endswith((b"l", b"q")))) or view.len % (width * view.itemsize)):
        pin.unpin_last(True)
        raise ValueError(f"class_plan: table {key} is not rows of {width} int32 or int64")
    rows.data = <const char *>view.buf
    rows.n = view.len // (width * view.itemsize)
    rows.width = width
    rows.size = view.itemsize


cdef inline int64_t _class_cell(const _ClassRowTable *rows, int64_t r, int64_t c) noexcept nogil:
    cdef int64_t index = r * rows.width + c
    return (<const int32_t *>rows.data)[index] if rows.size == 4 else (<const int64_t *>rows.data)[index]


ctypedef struct _ClassStructure:
    int64_t first[4]
    int64_t nleg, nname, nmonomial, nvariable
    _ClassRowTable terms, products
    const int64_t *group_of
    const int64_t *succ_start
    const int64_t *succ
    int64_t *rep_entry
    int64_t *entry_root
    int64_t *entry_base
    uint8_t *entry_kind
    const int64_t *monomial_start
    const int64_t *monomial_variable
    const int64_t *variable_kind
    const int64_t *variable_key
    const int64_t *leg_start
    const int64_t *leg
    const int64_t *name_start
    const int64_t *name
    const int64_t *image
    const int64_t *name_image


cdef inline void _class_successors(const _ClassStructure *g, int64_t x, vector[int64_t] *out) noexcept nogil:
    cdef int64_t i, k
    out.clear()
    if x >= g.first[2]:
        k = g.group_of[x - g.first[2]]
        for i in range(g.succ_start[k], g.succ_start[k + 1]):
            out.push_back(g.succ[i])
    else:
        for i in range(g.rep_entry[x], g.rep_entry[x + 1]):
            if g.entry_kind[i]:
                out.push_back(g.entry_base[i])


cdef inline void _class_sort_small(int64_t *values, int64_t n) noexcept nogil:
    cdef int64_t i, j, x
    for i in range(1, n):
        x = values[i]
        j = i
        while j and values[j - 1] > x:
            values[j] = values[j - 1]
            j -= 1
        values[j] = x


cdef int64_t _class_scalar_entry(const _ClassStructure *g, SpanPool *leaves, int64_t sigma, int64_t m,
                                 const int64_t *legs, int64_t nlegs) noexcept nogil:
    cdef int64_t nv = g.monomial_start[m + 1] - g.monomial_start[m], nvar = 0
    cdef int64_t *key = <int64_t *>xmalloc_array(count_sum(count_sum(3, nv), nlegs), sizeof(int64_t))
    cdef int64_t v, i, j, result
    for v in range(g.monomial_start[m], g.monomial_start[m + 1]):
        i = g.monomial_variable[v]
        if g.variable_kind[i] == 1:
            key[3 + nvar] = i
            nvar += 1
    key[0] = count_sum(count_sum(3, nvar), nlegs)
    key[1] = sigma
    key[2] = nvar
    memcpy(key + 3 + nvar, legs, array_bytes(nlegs, sizeof(int64_t)))
    _class_sort_small(key + 3 + nvar, nlegs - 1)
    for i in range(nlegs - 1):
        j = 3 + nvar + i
        if key[j] == legs[nlegs - 1] or (i and key[j] == key[j - 1]):
            free(key)
            return -5
    result = leaves.intern(key, key[0])
    free(key)
    return result


cdef bytes _class_bytes(int64_t count, size_t width, void **data):
    cdef bytes result = PyBytes_FromStringAndSize(NULL, count_product(count, width))
    data[0] = <void *>PyBytes_AS_STRING(result)
    return result


cdef void _class_parse_structure(TableSet pin, object tables, _ClassStructure *g, int64_t nsigma, int64_t nfree,
                                 const int64_t **wanted, int64_t *nwanted) except *:
    cdef int64_t nsizes, nv, nkeys, nleg_start, nleg, nname_start, nname, nimage, nname_image
    cdef int64_t ngroup, nstart, nsucc, i
    cdef const int64_t *sizes = pin.i64(tables, "sizes", &nsizes)
    if nsigma < 1 or nsizes != 3 or nfree < 0:
        raise ValueError("class_plan: invalid sizes, nsigma or nfree")
    for i in range(3):
        g.first[i + 1] = count_sum(g.first[i], sizes[i])
    _class_rows(pin, tables, "terms", 3, &g.terms)
    _class_rows(pin, tables, "products", 3, &g.products)
    g.monomial_start = pin.i64(tables, "monomial_start", &g.nmonomial)
    g.monomial_variable = pin.i64(tables, "monomial_variable", &nv)
    g.variable_kind = pin.i64(tables, "variable_kind", &g.nvariable)
    g.variable_key = pin.i64(tables, "variable_key", &nkeys)
    g.leg_start = pin.i64(tables, "object_leg_start", &nleg_start)
    g.leg = pin.i64(tables, "object_leg", &nleg)
    g.name_start = pin.i64(tables, "object_name_start", &nname_start)
    g.name = pin.i64(tables, "object_name", &nname)
    g.image = pin.i64(tables, "image", &nimage)
    g.name_image = pin.i64(tables, "name_image", &nname_image)
    wanted[0] = pin.i64(tables, "wanted", nwanted)
    nwanted[0] //= 2
    g.nmonomial -= 1
    g.nleg = nimage // nsigma
    g.nname = nname_image // nsigma
    g.group_of = pin.i64(tables, "group_of", &ngroup)
    g.succ_start = pin.i64(tables, "succ_start", &nstart)
    g.succ = pin.i64(tables, "succ", &nsucc)


cdef inline void _class_spread_reach(const _ClassStructure *g, uint64_t *bits, int64_t x,
                                     int64_t words, vector[int64_t] *scratch) noexcept nogil:
    cdef size_t j
    cdef int64_t q
    cdef uint64_t word
    _class_successors(g, x, scratch)
    for j in range(scratch.size()):
        for q in range(words):
            word = bits[x * words + q]
            if word:
                rwz_atomic_or(bits + (<int64_t>(scratch[0][j])) * words + q, word)


ctypedef struct _ClassImagePlan:
    int64_t *at
    int64_t *level
    int64_t *scalar
    int64_t *monomial
    int64_t *sigma
    int64_t *rep
    int64_t *object_level
    uint64_t *mask
    int64_t *leg_start
    int64_t *leg
    SpanPool *leaves
    int64_t name_words, nscalar, levels


cdef int _class_fill_image(const _ClassStructure *g, _ClassImagePlan *data, int64_t s) noexcept nogil:
    cdef int64_t x, y, bit, nlegs, j, k, leaf, e
    cdef int64_t *legs
    cdef int64_t *scalar = data.scalar + s * data.nscalar
    cdef const int64_t *names = g.name_image + s * g.nname
    cdef const int64_t *image = g.image + s * g.nleg
    cdef int failure = 0
    for k in range(data.nscalar):
        scalar[k] = -1
    for x in range(g.first[3]):
        y = data.at[s * g.first[3] + x]
        if y < 0:
            continue
        data.sigma[y] = s
        data.rep[y] = x
        data.object_level[y] = s * data.levels + data.level[x]
        nlegs = g.leg_start[x + 1] - g.leg_start[x]
        legs = data.leg + data.leg_start[y]
        for j in range(g.name_start[x], g.name_start[x + 1]):
            bit = names[g.name[j]]
            if bit < 0:
                failure |= 1
            else:
                data.mask[y * data.name_words + bit // 64] |= <uint64_t>1 << (bit % 64)
        for j in range(nlegs):
            legs[j] = image[g.leg[g.leg_start[x] + j]]
        for e in range(g.rep_entry[x], g.rep_entry[x + 1]):
            if not g.entry_kind[e]:
                k = g.entry_base[e]
                leaf = _class_scalar_entry(g, &data.leaves[s], s, data.monomial[k], legs, nlegs)
                if leaf < 0:
                    failure |= 2
                else:
                    scalar[k] = leaf
    return failure


cdef void _class_parallel_reach(const _ClassStructure *g, uint64_t *bits, int64_t words, int64_t nlevel,
                                const int64_t *start, const int64_t *order, int threads) noexcept nogil:
    cdef vector[vector[int64_t]] scratch
    cdef int64_t l, i
    scratch.resize(<size_t>threads)
    for l in range(nlevel - 1, -1, -1):
        for i in prange(start[l], start[l + 1], num_threads=threads, schedule='dynamic', chunksize=64):
            _class_spread_reach(g, bits, order[i], words, &scratch[<size_t>threadid()])


cdef int _class_parallel_images(const _ClassStructure *g, _ClassImagePlan *plan, int64_t nsigma, int threads) noexcept nogil:
    cdef int failed = 0
    cdef int64_t s
    for s in prange(nsigma, num_threads=threads, schedule='dynamic', chunksize=1):
        failed |= _class_fill_image(g, plan, s)
    return failed


def class_plan(dict tables, int64_t nsigma, int64_t nfree, int threads=1):
    cdef TableSet pin = TableSet()
    cdef _ClassArena arena
    cdef _ClassStructure g
    cdef _ClassImagePlan image
    cdef vector[int64_t] stack, out, monomials, roots, root_start, leaf_sigma, var_start, var, leg_start, legs
    cdef vector[SpanPool] leaf_pools
    cdef SpanPool *local
    cdef _ClassRowTable *rows
    cdef const int64_t *wanted = NULL
    cdef const int64_t *key
    cdef int64_t *cursor
    cdef int64_t *rank
    cdef int64_t *distinct
    cdef int64_t *level_start
    cdef int64_t *order
    cdef int64_t *root_slot
    cdef int64_t *targets
    cdef uint64_t *seen
    cdef uint64_t *bits
    cdef uint64_t *used
    cdef uint8_t *state
    cdef uint64_t bitsw
    cdef int64_t nwanted, count, nentries, maxroot = -1, rwords, ndistinct = 0, nlevel = 0, words
    cdef int64_t nformed = 0, nscalar = 0, x, y, r, s, i, j, k, q, b, w, e, base, m, v, l, pos, leaf_base
    cdef size_t uj
    cdef int kind, failed
    cdef double clock[7]
    cdef double seconds[6]
    if threads < 1:
        raise ValueError("threads must be positive")
    memset(&arena, 0, sizeof(_ClassArena))
    memset(&g, 0, sizeof(_ClassStructure))
    memset(&image, 0, sizeof(_ClassImagePlan))
    _class_parse_structure(pin, tables, &g, nsigma, nfree, &wanted, &nwanted)
    count = g.first[3]
    result = {}
    try:
        clock[0] = omp_get_wtime()
        cursor = <int64_t *>_class_alloc(&arena, count + 2, sizeof(int64_t))
        for b in range(2):
            rows = &g.terms if b == 0 else &g.products
            for i in range(rows.n):
                x = _class_cell(rows, i, 0) + g.first[b]
                m = _class_cell(rows, i, 1)
                if not g.first[b] <= x < g.first[b + 1] or not 0 <= m < (g.nmonomial if b == 0 else g.first[1]):
                    raise ValueError("a classes table refers outside its range")
                r = _class_cell(rows, i, 2)
                if r < 0:
                    raise ValueError("a negative root")
                maxroot = max(maxroot, r)
                cursor[x + 1] += 1
        for x in range(count):
            cursor[x + 1] = count_sum(cursor[x + 1], cursor[x])
        nentries = cursor[count]
        result["entry_start"] = _class_bytes(count + 1, 8, <void **>&g.rep_entry)
        result["entry_root"] = _class_bytes(nentries, 8, <void **>&g.entry_root)
        result["entry_base"] = _class_bytes(nentries, 8, <void **>&g.entry_base)
        result["entry_kind"] = _class_bytes(nentries, 1, <void **>&g.entry_kind)
        memcpy(g.rep_entry, cursor, array_bytes(count + 1, sizeof(int64_t)))
        rwords = maxroot // 64 + 1
        seen = <uint64_t *>_class_alloc(&arena, rwords + 1, sizeof(uint64_t))
        rank = <int64_t *>_class_alloc(&arena, rwords + 1, sizeof(int64_t))
        for b in range(2):
            rows = &g.terms if b == 0 else &g.products
            for j in range(rows.n):
                x = g.first[b] + _class_cell(rows, j, 0)
                m = _class_cell(rows, j, 1)
                r = _class_cell(rows, j, 2)
                kind = 1
                base = m
                if b == 0:
                    kind = 0
                    for v in range(g.monomial_start[m], g.monomial_start[m + 1]):
                        i = g.monomial_variable[v]
                        if g.variable_kind[i] == 2:
                            kind = 1
                            base = g.first[2] + g.variable_key[i]
                            break
                    if not kind:
                        base = nscalar
                        nscalar += 1
                        monomials.push_back(m)
                e = cursor[x]
                cursor[x] += 1
                seen[r // 64] |= <uint64_t>1 << (r % 64)
                g.entry_root[e] = r
                g.entry_base[e] = base
                g.entry_kind[e] = kind
        for w in range(rwords):
            rank[w] = ndistinct
            ndistinct += rwz_popcount(seen[w])
        distinct = <int64_t *>_class_alloc(&arena, ndistinct + 1, sizeof(int64_t))
        pos = 0
        for w in range(rwords):
            bitsw = seen[w]
            while bitsw:
                distinct[pos] = 64 * w + rwz_ctz(bitsw)
                pos += 1
                bitsw &= bitsw - 1
        for e in range(nentries):
            r = g.entry_root[e]
            g.entry_root[e] = rank[r // 64] + rwz_popcount(seen[r // 64] & ((<uint64_t>1 << (r % 64)) - 1))
        words = word_count(nsigma)
        clock[1] = omp_get_wtime()
        state = <uint8_t *>_class_alloc(&arena, count + 1, 1)
        image.level = <int64_t *>_class_alloc(&arena, count + 1, sizeof(int64_t))
        for w in range(nwanted):
            x = wanted[2 * w]
            if state[x] == 2:
                continue
            stack.push_back(x)
            while not stack.empty():
                x = stack.back()
                if state[x] == 2:
                    stack.pop_back()
                    continue
                _class_successors(&g, x, &out)
                if state[x] == 0:
                    state[x] = 1
                    for uj in range(out.size()):
                        y = out[uj]
                        if state[y] == 1:
                            raise ValueError("the classes of the record form a cycle")
                        if not state[y]:
                            stack.push_back(y)
                else:
                    for uj in range(out.size()):
                        image.level[x] = max(image.level[x], image.level[out[uj]] + 1)
                    nlevel = max(nlevel, image.level[x] + 1)
                    state[x] = 2
                    stack.pop_back()
        clock[2] = omp_get_wtime()
        bits = <uint64_t *>_class_alloc(&arena, count_product(count, words) + 1, sizeof(uint64_t))
        for w in range(nwanted):
            s = wanted[2 * w + 1]
            bits[wanted[2 * w] * words + s // 64] |= <uint64_t>1 << (s % 64)
        level_start = <int64_t *>_class_alloc(&arena, nlevel + 2, sizeof(int64_t))
        order = <int64_t *>_class_alloc(&arena, count + 1, sizeof(int64_t))
        for x in range(count):
            if state[x]:
                level_start[image.level[x] + 1] += 1
        for l in range(nlevel):
            level_start[l + 1] += level_start[l]
        memcpy(cursor, level_start, array_bytes(nlevel + 1, sizeof(int64_t)))
        for x in range(count):
            if state[x]:
                l = image.level[x]
                order[cursor[l]] = x
                cursor[l] += 1
        _class_parallel_reach(&g, bits, words, nlevel, level_start, order, threads)
        result["object_at"] = _class_bytes(count_product(nsigma, count), 8, <void **>&image.at)
        for s in range(nsigma):
            for x in range(count):
                y = -1
                if state[x] and (bits[x * words + s // 64] >> (s % 64)) & 1:
                    y = nformed
                    nformed += 1
                image.at[s * count + x] = y
        image.name_words = word_count(nfree)
        result["object_sigma"] = _class_bytes(nformed, 8, <void **>&image.sigma)
        result["object_rep"] = _class_bytes(nformed, 8, <void **>&image.rep)
        result["object_level"] = _class_bytes(nformed, 8, <void **>&image.object_level)
        result["object_mask"] = _class_bytes(count_product(nformed, image.name_words), 8, <void **>&image.mask)
        memset(image.mask, 0, array_bytes(count_product(nformed, image.name_words), 8))
        clock[3] = omp_get_wtime()
        result["object_leg_start"] = _class_bytes(nformed + 1, 8, <void **>&image.leg_start)
        image.leg_start[0] = 0
        for s in range(nsigma):
            for x in range(count):
                y = image.at[s * count + x]
                if y >= 0:
                    image.leg_start[y + 1] = count_sum(image.leg_start[y], g.leg_start[x + 1] - g.leg_start[x])
        result["object_leg"] = _class_bytes(image.leg_start[nformed], 8, <void **>&image.leg)
        result["scalar_leaf"] = _class_bytes(count_product(nsigma, nscalar), 8, <void **>&image.scalar)
        image.monomial = monomials.data()
        image.levels = nlevel
        result["levels_per_image"] = nlevel
        image.nscalar = nscalar
        leaf_pools.resize(<size_t>nsigma)
        image.leaves = leaf_pools.data()
        failed = _class_parallel_images(&g, &image, nsigma, threads)
        if failed:
            raise ValueError("a multipole of a formed class is not a free name of its kernels"
                             if failed & 1 else "a repeated leg of a scalar entry")
        leaf_base = 0
        var_start.push_back(0)
        leg_start.push_back(0)
        for s in range(nsigma):
            local = &leaf_pools[<size_t>s]
            for k in range(nscalar):
                if image.scalar[s * nscalar + k] >= 0:
                    image.scalar[s * nscalar + k] = count_sum(leaf_base, image.scalar[s * nscalar + k])
            for j in range(local.count()):
                key = local.ptr(j)
                leaf_sigma.push_back(key[1])
                for i in range(key[2]):
                    var.push_back(key[3 + i])
                for i in range(3 + key[2], key[0]):
                    legs.push_back(key[i])
                var_start.push_back(<int64_t>var.size())
                leg_start.push_back(<int64_t>legs.size())
            leaf_base = count_sum(leaf_base, local.count())
        clock[4] = omp_get_wtime()
        used = <uint64_t *>_class_alloc(&arena, count_product(ndistinct, words) + 1, sizeof(uint64_t))
        result["root_slot"] = _class_bytes(count_product(nsigma, ndistinct), 8, <void **>&root_slot)
        for x in range(count):
            if state[x]:
                for e in range(g.rep_entry[x], g.rep_entry[x + 1]):
                    for q in range(words):
                        used[g.entry_root[e] * words + q] |= bits[x * words + q]
        for s in range(nsigma):
            root_start.push_back(<int64_t>roots.size())
            for r in range(ndistinct):
                root_slot[s * ndistinct + r] = -1
                if (used[r * words + s // 64] >> (s % 64)) & 1:
                    root_slot[s * ndistinct + r] = <int64_t>roots.size()
                    roots.push_back(distinct[r])
        root_start.push_back(<int64_t>roots.size())
        clock[5] = omp_get_wtime()
        result["targets"] = _class_bytes(nwanted, 8, <void **>&targets)
        for w in range(nwanted):
            targets[w] = image.at[wanted[2 * w + 1] * count + wanted[2 * w]]
        put_int64(result, "roots", roots.data(), <int64_t>roots.size())
        put_int64(result, "root_start", root_start.data(), <int64_t>root_start.size())
        put_int64(result, "leaf_sigma", leaf_sigma.data(), <int64_t>leaf_sigma.size())
        put_int64(result, "leaf_variable_start", var_start.data(), <int64_t>var_start.size())
        put_int64(result, "leaf_variable", var.data(), <int64_t>var.size())
        put_int64(result, "leaf_leg_start", leg_start.data(), <int64_t>leg_start.size())
        put_int64(result, "leaf_leg", legs.data(), <int64_t>legs.size())
        clock[6] = omp_get_wtime()
        for i in range(6):
            seconds[i] = clock[i + 1] - clock[i]
        result["seconds"] = PyBytes_FromStringAndSize(<const char *>seconds, sizeof(seconds))
        return result
    finally:
        _class_clear_arena(&arena)



ctypedef struct _ClassContext:
    const int64_t *domsize
    int64_t nfree
    const int64_t *mask_free
    const int64_t *dim_start
    const int64_t *dims
    slong prec
    Names *dep
    acb_ptr *root
    BindingRows *root_rows
    NamePool *names


ctypedef struct _ClassTensors:
    int64_t count, total
    Names *mask
    const int64_t *leg_start
    const int64_t *leg
    int64_t *base
    int64_t *start
    acb_ptr values
    acb_ptr *own
    int64_t *size
    BindingRows *bindings
    int64_t *geometry
    int64_t *possible
    int64_t *needed
    Names *leg_names
    uint8_t *nonzero


cdef void _class_tensors(TableSet pin, object tables, bytes prefix, _ClassTensors *t, _ClassContext *c) except *:
    cdef int64_t width = word_count(c.nfree)
    cdef bytes mask_key = prefix + b"_mask"
    cdef bytes start_key = prefix + b"_leg_start"
    cdef bytes leg_key = prefix + b"_leg"
    cdef const int64_t *wire = pin.i64(tables, mask_key, &t.count)
    t.count //= width
    t.mask = names_from_rows(c.names, wire, t.count, width)
    t.leg_start = pin.i64(tables, start_key, NULL)
    t.leg = pin.i64(tables, leg_key, NULL)


cdef inline int64_t _class_leg_dim(const _ClassContext *c, int64_t leg, const int64_t *digits) noexcept nogil:
    cdef int64_t f = c.mask_free[leg]
    return c.dims[c.dim_start[leg] + (digits[f] if f >= 0 else 0)]


cdef inline int64_t _class_legs(const _ClassTensors *t, int64_t i, const int64_t **legs) noexcept nogil:
    legs[0] = t.leg + t.leg_start[i]
    return t.leg_start[i + 1] - t.leg_start[i]


cdef inline int64_t _class_leg_size(const _ClassContext *c, const int64_t *legs, int64_t n, const int64_t *digits) noexcept nogil:
    cdef int64_t size = 1, j
    for j in range(n):
        size = count_product(size, _class_leg_dim(c, legs[j], digits))
    return size


cdef inline acb_srcptr _class_value(const _ClassContext *c, const _ClassTensors *t, int64_t i,
                                    const int64_t *digits) noexcept nogil:
    cdef int64_t index = mask_offset(c.domsize, t.mask[i], digits), rank, row
    rank = binding_rank(t.bindings + i, index) if t.bindings != NULL else index
    if rank < 0:
        return NULL
    row = t.base[i] + rank
    if t.start[row] < 0 or not t.nonzero[row]:
        return NULL
    return (t.own[i] if t.own != NULL else t.values) + t.start[row]


ctypedef struct _ClassSupport:
    Names names, rows
    int full, sparse
    int64_t count


ctypedef struct _ClassRead:
    int64_t support, next


ctypedef struct _ClassDemand:
    _ClassContext *context
    _ClassSupport *support
    int64_t count
    int64_t capacity
    FlatMap4 *shapes
    FlatMap4 *operations
    FlatMap4 *projections
    FlatMap4 *subscriptions
    FlatMap4 *combinations
    int64_t *head
    _ClassRead *reads
    int64_t nread
    int64_t cread


cdef int64_t _class_store(_ClassDemand *a, Names names, Names rows, int form, int64_t count) noexcept nogil:
    cdef int64_t token
    if not count:
        return 0
    token = a.shapes.get(<int64_t>names, <int64_t>rows, form, 0)
    if token >= 0:
        return token
    a.count += 1
    token = a.count
    if token >= a.capacity:
        a.capacity = count_product(a.capacity, 2) if a.capacity else 32
        a.support = <_ClassSupport *>xrealloc_array(a.support, a.capacity, sizeof(_ClassSupport))
    a.support[token].names = names
    a.support[token].rows = rows
    a.support[token].full = form == 1
    a.support[token].sparse = form == 2
    a.support[token].count = count
    a.shapes.put(<int64_t>names, <int64_t>rows, form, 0, token)
    return token


cdef int64_t _class_support_bits(_ClassDemand *a, Names names, const uint64_t *bits, int64_t n,
                                 int64_t selected) noexcept nogil:
    cdef int64_t words, i, w
    cdef uint64_t member
    cdef uint64_t *indices
    cdef Names rows
    if not selected or n == selected:
        return _class_store(a, names, 0, 1, selected)
    words = word_count(n)
    if selected < words:
        indices = <uint64_t *>xmalloc_array(selected, sizeof(uint64_t))
        i = 0
        for w in range(words):
            member = bits[w]
            while member:
                indices[i] = 64 * w + rwz_ctz(member) + 1
                i += 1
                member &= member - 1
        rows = intern_words(a.context.names, indices, selected)
        free(indices)
        return _class_store(a, names, rows, 2, selected)
    return _class_store(a, names, intern_words(a.context.names, bits, words), 0, selected)


cdef int64_t _class_support_rows(_ClassDemand *a, Names names, int64_t n, int64_t *rows, int64_t count) noexcept nogil:
    cdef int64_t words, j, token
    cdef uint64_t *bits
    if not count or n == count:
        return _class_store(a, names, 0, 1, count)
    words = word_count(n)
    if count < words:
        for j in range(count):
            rows[j] += 1
        return _class_store(a, names, intern_words(a.context.names, <const uint64_t *>rows, count), 2, count)
    bits = <uint64_t *>xcalloc(words, sizeof(uint64_t))
    for j in range(count):
        bits[rows[j] // 64] |= <uint64_t>1 << (rows[j] % 64)
    token = _class_store(a, names, intern_words(a.context.names, bits, words), 0, count)
    free(bits)
    return token


ctypedef struct _ClassCursor:
    _ClassSupport support
    int64_t rank, word
    uint64_t bits


cdef inline _ClassCursor _class_cursor(_ClassSupport support) noexcept nogil:
    cdef _ClassCursor cursor
    cursor.support = support
    cursor.rank, cursor.word, cursor.bits = 0, 0, 0
    return cursor


cdef inline int64_t _class_next(_ClassCursor *cursor) noexcept nogil:
    cdef int64_t rank = cursor.rank, row
    if rank == cursor.support.count:
        return -1
    cursor.rank += 1
    if cursor.support.full:
        return rank
    if cursor.support.sparse:
        return <int64_t>name_word(cursor.support.rows, rank) - 1
    while not cursor.bits:
        cursor.bits = name_word(cursor.support.rows, cursor.word)
        cursor.word += 1
    row = 64 * (cursor.word - 1) + rwz_ctz(cursor.bits)
    cursor.bits &= cursor.bits - 1
    return row


cdef BindingRows _class_binding_rows(_ClassSupport support) noexcept nogil:
    cdef BindingRows result
    cdef _ClassCursor cursor
    cdef int64_t r
    result.count = support.count
    result.index = NULL
    if not support.full:
        result.index = <int64_t *>xmalloc_array(support.count, sizeof(int64_t))
        cursor = _class_cursor(support)
        for r in range(support.count):
            result.index[r] = _class_next(&cursor)
    return result


cdef int64_t _class_project(_ClassDemand *a, int64_t token, Names target) noexcept nogil:
    cdef _ClassContext *c = a.context
    cdef _ClassSupport source
    cdef _ClassCursor cursor
    cdef int64_t result, n, common_size, nkeep = 0, row, unique, r, j, count, added
    cdef int64_t *digits
    cdef int64_t *keep
    cdef int64_t *out
    cdef Names common, extra
    if not token:
        return 0
    source = a.support[token]
    if source.names == target:
        return token
    result = a.projections.get(token, <int64_t>target, 0, 0)
    if result >= 0:
        return result
    n = mask_size(c.domsize, target)
    if source.full or not target:
        result = _class_store(a, target, 0, 1, n)
    else:
        common = names_intersection(c.names, target, source.names)
        common_size = mask_size(c.domsize, common)
        digits = <int64_t *>xmalloc_array(c.nfree + 1, sizeof(int64_t))
        keep = <int64_t *>xmalloc_array(source.count, sizeof(int64_t))
        cursor = _class_cursor(source)
        row = _class_next(&cursor)
        while row >= 0:
            if common == source.names:
                keep[nkeep] = row
            else:
                mask_digits(c.domsize, source.names, row, digits)
                keep[nkeep] = mask_offset(c.domsize, common, digits)
            nkeep += 1
            row = _class_next(&cursor)
        if common != source.names:
            qsort(keep, nkeep, sizeof(int64_t), int64_row_order)
            unique = 0
            for r in range(nkeep):
                if not unique or keep[unique - 1] != keep[r]:
                    keep[unique] = keep[r]
                    unique += 1
            nkeep = unique
        if nkeep == common_size:
            result = _class_store(a, target, 0, 1, n)
        elif common == target:
            result = _class_support_rows(a, target, n, keep, nkeep)
        else:
            extra = names_difference(c.names, target, common)
            added = mask_size(c.domsize, extra)
            count = count_product(nkeep, added)
            out = <int64_t *>xmalloc_array(count, sizeof(int64_t))
            for r in range(nkeep):
                mask_digits(c.domsize, common, keep[r], digits)
                for j in range(added):
                    mask_digits(c.domsize, extra, j, digits)
                    out[r * added + j] = mask_offset(c.domsize, target, digits)
            qsort(out, count, sizeof(int64_t), int64_row_order)
            result = _class_support_rows(a, target, n, out, count)
            free(out)
        free(keep)
        free(digits)
    a.projections.put(token, <int64_t>target, 0, 0, result)
    return result


cdef int64_t _class_combine(_ClassDemand *a, int64_t left, int64_t right, bint either) noexcept nogil:
    cdef _ClassContext *c = a.context
    cdef _ClassSupport x, y
    cdef _ClassCursor first, second
    cdef vector[int64_t] rows
    cdef int64_t result, n, ix, iy, u, v
    cdef Names names
    if left == right:
        return left
    if not left or not right:
        return (left if left else right) if either else 0
    if left > right:
        left, right = right, left
    result = a.operations.get(left, right, either, 0)
    if result >= 0:
        return result
    x, y = a.support[left], a.support[right]
    names = names_union(c.names, x.names, y.names)
    n = mask_size(c.domsize, names)
    if x.full or y.full:
        if either or (x.full and y.full):
            result = _class_store(a, names, 0, 1, n)
        else:
            result = _class_project(a, right if x.full else left, names)
    else:
        ix = _class_project(a, left, names)
        iy = _class_project(a, right, names)
        if not ix or not iy:
            result = (ix if ix else iy) if either else 0
        else:
            first, second = _class_cursor(a.support[ix]), _class_cursor(a.support[iy])
            u, v = _class_next(&first), _class_next(&second)
            while u >= 0 or v >= 0:
                if u == v:
                    rows.push_back(u)
                    u, v = _class_next(&first), _class_next(&second)
                elif v < 0 or (u >= 0 and u < v):
                    if either:
                        rows.push_back(u)
                    u = _class_next(&first)
                else:
                    if either:
                        rows.push_back(v)
                    v = _class_next(&second)
                if not either and (u < 0 or v < 0):
                    break
            result = _class_support_rows(a, names, n, rows.data(), <int64_t>rows.size())
    a.operations.put(left, right, either, 0, result)
    return result


cdef void _class_subscribe(_ClassDemand *a, int64_t slot, int64_t support) noexcept nogil:
    cdef int64_t head = a.head[slot]
    cdef _ClassRead first
    if head:
        first = a.reads[head - 1]
        if first.support == support or (first.next and a.subscriptions.get(slot, support, 0, 0) >= 0):
            return
        if not first.next:
            a.subscriptions.put(slot, first.support, 0, 0, head - 1)
        a.subscriptions.put(slot, support, 0, 0, a.nread)
    if a.nread == a.cread:
        a.cread = count_product(a.cread, 2) if a.cread else 128
        a.reads = <_ClassRead *>xrealloc_array(a.reads, a.cread, sizeof(_ClassRead))
    a.reads[a.nread].support = support
    a.reads[a.nread].next = head
    a.nread += 1
    a.head[slot] = a.nread


cdef void _class_geometry(_ClassDemand *a, _ClassTensors *t, bint leaf) noexcept nogil:
    cdef _ClassContext *c = a.context
    cdef int64_t *digits = <int64_t *>xmalloc_array(c.nfree + 1, sizeof(int64_t))
    cdef int64_t i, j, nl, f, n, selected, row, offset, l
    cdef const int64_t *legs
    cdef uint64_t *bits
    cdef Names names
    cdef bint present
    t.geometry = <int64_t *>xcalloc(t.count + 1, sizeof(int64_t))
    t.possible = <int64_t *>xcalloc(t.count + 1, sizeof(int64_t))
    t.needed = <int64_t *>xcalloc(t.count + 1, sizeof(int64_t))
    t.leg_names = <Names *>xcalloc(t.count + 1, sizeof(Names))
    if leaf:
        t.nonzero = <uint8_t *>xcalloc(t.base[t.count] + 1, 1)
    for i in range(t.count - 1, -1, -1):
        nl = _class_legs(t, i, &legs)
        for j in range(nl):
            f = c.mask_free[legs[j]]
            if f >= 0:
                t.leg_names[i] = names_union(c.names, t.leg_names[i], name_bit(c.names, f))
        names = t.mask[i] if leaf else t.leg_names[i]
        n = mask_size(c.domsize, names)
        selected = 0
        bits = <uint64_t *>xcalloc(word_count(n), sizeof(uint64_t))
        for j in range(n - 1, -1, -1):
            mask_digits(c.domsize, names, j, digits)
            if leaf:
                row = t.base[i] + j
                offset = t.start[row]
                if offset < 0:
                    continue
                t.nonzero[row] = not _acb_vec_is_zero(t.values + offset, _class_leg_size(c, legs, nl, digits))
                if not t.nonzero[row]:
                    continue
            else:
                present = True
                for l in range(nl):
                    if not _class_leg_dim(c, legs[l], digits):
                        present = False
                        break
                if not present:
                    continue
            bits[j // 64] |= <uint64_t>1 << (j % 64)
            selected += 1
        t.geometry[i] = _class_support_bits(a, names, bits, n, selected)
        if leaf:
            t.possible[i] = t.geometry[i]
        free(bits)
    free(digits)


cdef inline void _class_layout_row(_ClassContext *c, _ClassTensors *t, int64_t i, int64_t *digits) noexcept nogil:
    cdef const int64_t *legs
    cdef int64_t nl = _class_legs(t, i, &legs), j, size = 0
    for j in range(t.bindings[i].count):
        mask_digits(c.domsize, t.mask[i], binding_index(t.bindings + i, j), digits)
        t.start[t.base[i] + j] = size
        size = count_sum(size, _class_leg_size(c, legs, nl, digits))
    t.size[i] = size


cdef void _class_layout(_ClassDemand *a, _ClassTensors *t, int64_t threads) noexcept nogil:
    cdef int64_t i, token, stride = round_up_64(a.context.nfree + 1, sizeof(int64_t))
    cdef int64_t *digits = <int64_t *>xmalloc_array(count_product(stride, threads), sizeof(int64_t))
    cdef BindingRows *rows
    t.base = <int64_t *>xcalloc(t.count + 1, sizeof(int64_t))
    t.own = <acb_ptr *>xcalloc(t.count + 1, sizeof(acb_ptr))
    t.size = <int64_t *>xcalloc(t.count + 1, sizeof(int64_t))
    t.bindings = <BindingRows *>xcalloc(t.count + 1, sizeof(BindingRows))
    for i in range(t.count):
        token = _class_project(a, t.needed[i], t.mask[i])
        rows = t.bindings + i
        if token:
            rows[0] = _class_binding_rows(a.support[token])
        t.base[i + 1] = count_sum(t.base[i], rows.count)
    t.start = <int64_t *>xmalloc_array(t.base[t.count] + 1, sizeof(int64_t))
    t.nonzero = <uint8_t *>xcalloc(t.base[t.count] + 1, 1)
    for i in prange(t.count, num_threads=<int>threads, schedule='dynamic', chunksize=16):
        _class_layout_row(a.context, t, i, digits + threadid() * stride)
    free(digits)


cdef void _class_tensors_clear(_ClassTensors *t, bint leaf) noexcept nogil:
    cdef int64_t i
    if t.bindings != NULL:
        for i in range(t.count):
            free(t.bindings[i].index)
    free(t.bindings)
    free(t.geometry)
    free(t.possible)
    free(t.needed)
    free(t.leg_names)
    free(t.nonzero)
    free(t.mask)
    if leaf:
        if t.values != NULL:
            _acb_vec_clear(t.values, t.total + 1)
    else:
        if t.own != NULL:
            for i in range(t.count):
                if t.own[i] != NULL:
                    _acb_vec_clear(t.own[i], t.size[i])
        free(t.own)
        free(t.size)
        free(t.base)
        free(t.start)


cdef void _class_demand_clear(_ClassDemand *a) noexcept nogil:
    free(a.reads)
    free(a.head)
    free(a.support)


ctypedef struct _ClassFunctions:
    const int64_t *group_start
    const int64_t *group_class
    const int64_t *key_pole
    const int64_t *key_power
    const int64_t *group_dropped
    const int64_t *group_own
    const int64_t *combo_start
    const int64_t *combo_own
    const int64_t *combo_child_start
    const int64_t *combo_child
    const int64_t *own_start
    const int64_t *own_class
    const int64_t *label_kind
    const int64_t *rep_first
    const int64_t *group_of
    const int64_t *succ_start
    const int64_t *succ
    int64_t ngroup
    FlatMap4 *destination


cdef void _class_read_functions(TableSet pin, object tables, _ClassFunctions *fn) except *:
    fn.group_start = pin.i64(tables, "group_start", &fn.ngroup)
    fn.group_class = pin.i64(tables, "group_class", NULL)
    fn.key_pole = pin.i64(tables, "key_pole", NULL)
    fn.key_power = pin.i64(tables, "key_power", NULL)
    fn.group_dropped = pin.i64(tables, "group_dropped", NULL)
    fn.group_own = pin.i64(tables, "group_own", NULL)
    fn.combo_start = pin.i64(tables, "combo_start", NULL)
    fn.combo_own = pin.i64(tables, "combo_own", NULL)
    fn.combo_child_start = pin.i64(tables, "combo_child_start", NULL)
    fn.combo_child = pin.i64(tables, "combo_child", NULL)
    fn.own_start = pin.i64(tables, "own_start", NULL)
    fn.own_class = pin.i64(tables, "own_class", NULL)
    fn.label_kind = pin.i64(tables, "label_kind", NULL)
    fn.rep_first = pin.i64(tables, "rep_first", NULL)
    fn.group_of = pin.i64(tables, "group_of", NULL)
    fn.succ_start = pin.i64(tables, "succ_start", NULL)
    fn.succ = pin.i64(tables, "succ", NULL)
    fn.ngroup -= 1


cdef int64_t _class_factors(const _ClassFunctions *fn, int64_t own, int64_t q,
                            const int64_t **objects, int64_t *counts) noexcept nogil:
    cdef int64_t n = 1, j, child
    objects[0] = fn.own_class + fn.own_start[own]
    counts[0] = fn.own_start[own + 1] - fn.own_start[own]
    if q >= 0:
        n += fn.combo_child_start[q + 1] - fn.combo_child_start[q]
        for j in range(1, n):
            child = fn.combo_child[fn.combo_child_start[q] + j - 1]
            objects[j] = fn.group_class + fn.group_start[child]
            counts[j] = fn.group_start[child + 1] - fn.group_start[child]
    return n


cdef bint _class_product_names(const _ClassContext *c, const _ClassFunctions *fn, const _ClassTensors *X,
                               const int64_t *at, int64_t nrep, int64_t s, int64_t nf, const int64_t **objects,
                               const int64_t *n, Names output, int64_t *representative, Names *bound) noexcept nogil:
    cdef Names names = output
    cdef int64_t j, i
    for j in range(nf):
        representative[j] = -1
        for i in range(n[j]):
            representative[j] = at[s * nrep + objects[j][i]]
            if representative[j] >= 0:
                break
        if representative[j] < 0:
            return False
        names = names_union(c.names, names, X.leg_names[representative[j]])
    bound[0] = names
    return True


cdef void _class_group_bindings(_ClassDemand *a, const _ClassFunctions *fn, _ClassTensors *X, const int64_t *at,
                                int64_t nrep, int64_t s, int64_t g, bint backward) noexcept nogil:
    cdef _ClassContext *c = a.context
    cdef int64_t first = fn.combo_start[g], end = fn.combo_start[g + 1], maxf = 1, j, q, own, nf, y, i, combo
    cdef int64_t target, joint, factor, active, reachable
    cdef Names output = 0, common, bound
    cdef bint present = False
    cdef const int64_t **objects
    cdef int64_t *n
    cdef int64_t *representative
    for j in range(fn.group_start[g], fn.group_start[g + 1]):
        y = at[s * nrep + fn.group_class[j]]
        if y >= 0:
            output = names_union(c.names, output, X.leg_names[y])
            present |= (X.needed[y] if backward else X.geometry[y]) != 0
    if not present:
        return
    for q in range(first, end):
        maxf = max(maxf, 1 + fn.combo_child_start[q + 1] - fn.combo_child_start[q])
    objects = <const int64_t **>xmalloc_array(maxf, sizeof(int64_t *))
    n = <int64_t *>xmalloc_array(maxf, 2 * sizeof(int64_t))
    representative = n + maxf
    for combo in range(first - (fn.group_own[g] >= 0), end):
        q = -1 if combo < first else combo
        own = fn.group_own[g] if q < 0 else fn.combo_own[q]
        nf = _class_factors(fn, own, q, objects, n)
        if not _class_product_names(c, fn, X, at, nrep, s, nf, objects, n, output, representative, &bound):
            continue
        joint = 0
        for j in range(fn.group_start[g], fn.group_start[g + 1]):
            y = at[s * nrep + fn.group_class[j]]
            if y >= 0:
                target = X.needed[y] if backward else X.geometry[y]
                common = names_intersection(c.names, X.mask[y], bound)
                joint = _class_combine(a, joint, _class_project(a, target, common), True)
        for j in range(nf):
            if not joint:
                break
            factor = 0
            for i in range(n[j]):
                y = at[s * nrep + objects[j][i]]
                if y >= 0:
                    common = names_intersection(c.names, X.mask[y], bound)
                    factor = _class_combine(a, factor, _class_project(a, X.possible[y], common), True)
            joint = _class_combine(a, joint, factor, False)
        if not joint:
            continue
        if not backward:
            for j in range(fn.group_start[g], fn.group_start[g + 1]):
                y = at[s * nrep + fn.group_class[j]]
                if y >= 0:
                    common = names_intersection(c.names, X.mask[y], bound)
                    reachable = _class_combine(a, X.geometry[y], _class_project(a, joint, common), False)
                    X.possible[y] = _class_combine(a, X.possible[y], reachable, True)
        else:
            active = _class_project(a, joint, bound)
            if not active:
                continue
            a.combinations.put(s, g, q, 0, active)
            a.combinations.put(s, g, -2, 0, 0)
            for j in range(nf):
                for i in range(n[j]):
                    y = at[s * nrep + objects[j][i]]
                    if y >= 0:
                        common = names_intersection(c.names, X.mask[y], bound)
                        reachable = _class_combine(a, X.possible[y], _class_project(a, joint, common), False)
                        X.needed[y] = _class_combine(a, X.needed[y], reachable, True)
    free(objects)
    free(n)


ctypedef struct _ClassCounts:
    fmpz_t terms, products
    int64_t *work
    int64_t capacity
    int64_t _pad[4]


cdef int64_t *_class_workspace(_ClassCounts *count, int64_t words) noexcept nogil:
    if words > count.capacity:
        count.work = <int64_t *>xrealloc_array(count.work, words, sizeof(int64_t))
        count.capacity = words
    memset(count.work, 0, array_bytes(words, sizeof(int64_t)))
    return count.work


cdef inline int64_t _class_axis(const int64_t *legs, int64_t n, int64_t leg) noexcept nogil:
    cdef int64_t i
    for i in range(n):
        if legs[i] == leg:
            return i
    return -1


cdef bint _class_scale(const _ClassContext *c, acb_ptr out, const int64_t *legs, int64_t n,
                       acb_srcptr base, const int64_t *source, int64_t ns, acb_srcptr coefficient,
                       const int64_t *digits, _ClassCounts *count) noexcept nogil:
    cdef int64_t size = _class_leg_size(c, legs, n, digits), stride = 1, i, axis, x, k, idx
    cdef int64_t *strides
    cdef int64_t *dims
    if ns != n:
        return False
    if not memcmp(legs, source, array_bytes(n, sizeof(int64_t))):
        _acb_vec_scalar_addmul(out, base, size, coefficient, c.prec)
    else:
        strides = _class_workspace(count, count_product(2, n))
        dims = strides + n
        for i in range(ns - 1, -1, -1):
            axis = _class_axis(legs, n, source[i])
            if axis < 0:
                return False
            dims[axis] = _class_leg_dim(c, source[i], digits)
            strides[axis] = stride
            stride = count_product(stride, dims[axis])
        for x in range(size):
            k, idx = x, 0
            for i in range(n - 1, -1, -1):
                if not dims[i]:
                    return False
                idx += (k % dims[i]) * strides[i]
                k //= dims[i]
            acb_addmul(out + x, base + idx, coefficient, c.prec)
    fmpz_add_ui(count.terms, count.terms, size)
    fmpz_add_ui(count.products, count.products, size)
    return True


cdef bint _class_binary(const _ClassContext *c, acb_ptr out, const int64_t *target, int64_t nt,
                        acb_srcptr left, const int64_t *left_legs, int64_t nl,
                        acb_srcptr right, const int64_t *right_legs, int64_t nr,
                        const int64_t *digits, _ClassCounts *count) noexcept nogil:
    cdef int64_t cap = count_sum(count_sum(nt, nl), 1), n = nt + 1, size, summed = 1
    cdef int64_t *axes = _class_workspace(count, count_product(5, cap))
    cdef int64_t *dims = axes + cap
    cdef int64_t *ls = dims + cap
    cdef int64_t *rs = ls + cap
    cdef int64_t *counter = rs + cap
    cdef int64_t stride = 1, i, axis, joined = right_legs[nr - 1], x, y, k, digit, a, b, products
    cdef fmpz_t extent
    memcpy(axes, target, array_bytes(nt, sizeof(int64_t)))
    axes[nt] = joined
    for i in range(nl - 1, -1, -1):
        axis = nt if left_legs[i] == joined else _class_axis(target, nt, left_legs[i])
        if axis < 0:
            axes[n] = left_legs[i]
            axis = n
            n += 1
        ls[axis] += stride
        stride = count_product(stride, _class_leg_dim(c, left_legs[i], digits))
    stride = 1
    for i in range(nr - 1, -1, -1):
        axis = nt if i == nr - 1 else _class_axis(target, nt, right_legs[i])
        if axis < 0:
            axis = _class_axis(axes + nt + 1, n - nt - 1, right_legs[i])
            if axis < 0:
                return False
            axis += nt + 1
        rs[axis] += stride
        stride = count_product(stride, _class_leg_dim(c, right_legs[i], digits))
    for i in range(n):
        dims[i] = _class_leg_dim(c, axes[i], digits)
        if i >= nt:
            if not rs[i]:
                return False
            summed = count_product(summed, dims[i])
    size = _class_leg_size(c, target, nt, digits)
    fmpz_init(extent)
    fmpz_set_ui(extent, size)
    fmpz_addmul_ui(count.terms, extent, summed)
    if n == nt + 1 and summed > 0:
        for x in range(size):
            k, a, b = x, 0, 0
            for i in range(nt - 1, -1, -1):
                digit = k % dims[i]
                k //= dims[i]
                a += digit * ls[i]
                b += digit * rs[i]
            acb_dot(out + x, out + x, 0, left + a, ls[nt], right + b, rs[nt], summed, c.prec)
        fmpz_addmul_ui(count.products, extent, summed)
        fmpz_clear(extent)
        return True
    fmpz_clear(extent)
    for x in range(size):
        k, a, b, products = x, 0, 0, 0
        for i in range(nt - 1, -1, -1):
            digit = k % dims[i]
            k //= dims[i]
            a += digit * ls[i]
            b += digit * rs[i]
        for y in range(summed):
            if not acb_is_zero(left + a) and not acb_is_zero(right + b):
                acb_addmul(out + x, left + a, right + b, c.prec)
                products += 1
            for i in range(n - 1, nt - 1, -1):
                counter[i] += 1
                if counter[i] < dims[i]:
                    a += ls[i]
                    b += rs[i]
                    break
                counter[i] = 0
                a -= (dims[i] - 1) * ls[i]
                b -= (dims[i] - 1) * rs[i]
        fmpz_add_ui(count.products, count.products, products)
    return True


ctypedef struct _ClassKey:
    int64_t pole, power, code
    acb_srcptr value


ctypedef struct _ClassPart:
    int64_t pole, k, size
    acb_ptr value


ctypedef struct _ClassParts:
    _ClassPart *data
    int64_t n
    int64_t cap
    FlatMap4 *index


ctypedef struct _ClassFactor:
    _ClassKey *keys
    int64_t nkeys, cap, nlegs, size
    const int64_t *legs


ctypedef struct _ClassScratch:
    _ClassParts named
    _ClassParts next
    acb_t scale


cdef void _class_parts_clear(_ClassParts *parts) noexcept nogil:
    cdef int64_t i
    for i in range(parts.n):
        _acb_vec_clear(parts.data[i].value, parts.data[i].size + 1)
    parts.n = 0
    parts.index.reset()


cdef inline _ClassPart *_class_append_part(_ClassParts *p, int64_t pole,
                                           int64_t k, int64_t size, acb_ptr value) noexcept nogil:
    cdef _ClassPart *part
    if p.n == p.cap:
        p.cap = count_product(p.cap, 2) if p.cap else 16
        p.data = <_ClassPart *>xrealloc_array(p.data, p.cap, sizeof(_ClassPart))
    part = p.data + p.n
    part.pole, part.k, part.size, part.value = pole, k, size, value
    p.n += 1
    return part


cdef inline acb_ptr _class_part(_ClassParts *p, int64_t pole, int64_t k, int64_t size) noexcept nogil:
    cdef int64_t i = p.index.get(pole, k, 0, 0)
    if i >= 0:
        return p.data[i].value
    p.index.put(pole, k, 0, 0, p.n)
    return _class_append_part(p, pole, k, size, acb_vec_alloc(count_sum(size, 1))).value


cdef inline void _class_position(fmpq_t out, int64_t code) noexcept nogil:
    if code == -1:
        fmpq_zero(out)
    else:
        fmpq_one(out)


cdef bint _class_taylor(acb_ptr out, const _ClassFactor *factor, int64_t code, int64_t t,
                        slong prec, acb_t scale) noexcept nogil:
    cdef fmpq_t p, b, w
    cdef fmpz_t binomial
    cdef const _ClassKey *key
    cdef int64_t i, degree
    cdef bint used = False
    fmpq_init(p)
    fmpq_init(b)
    fmpq_init(w)
    fmpz_init(binomial)
    _class_position(p, code)
    for i in range(factor.nkeys):
        key = factor.keys + i
        if key.code == code:
            continue
        if key.code == -3:
            if key.power < t:
                continue
            fmpz_bin_uiui(binomial, key.power, t)
            fmpq_pow_si(w, p, key.power - t)
            fmpq_mul_fmpz(w, w, binomial)
        else:
            _class_position(b, key.code)
            fmpq_sub(w, p, b)
            degree = count_sum(key.power, t)
            fmpq_pow_si(w, w, -degree)
            fmpz_bin_uiui(binomial, degree - 1, t)
            fmpq_mul_fmpz(w, w, binomial)
            if t & 1:
                fmpq_neg(w, w)
        if not fmpq_is_zero(w):
            acb_set_fmpq(scale, w, prec)
            _acb_vec_scalar_addmul(out, key.value, factor.size, scale, prec)
            used = True
    fmpq_clear(p)
    fmpq_clear(b)
    fmpq_clear(w)
    fmpz_clear(binomial)
    return used


cdef bint _class_infinity(acb_ptr out, const _ClassFactor *factor, int64_t e, slong prec, acb_t scale) noexcept nogil:
    cdef fmpq_t b, w
    cdef fmpz_t binomial
    cdef const _ClassKey *key
    cdef int64_t i
    cdef bint used = False
    fmpq_init(b)
    fmpq_init(w)
    fmpz_init(binomial)
    for i in range(factor.nkeys):
        key = factor.keys + i
        if e <= 0:
            if key.code == -3 and key.power == -e:
                _acb_vec_add(out, out, key.value, factor.size, prec)
                used = True
        elif key.code != -3 and key.power <= e:
            _class_position(b, key.code)
            fmpq_pow_si(w, b, e - key.power)
            fmpz_bin_uiui(binomial, e - 1, e - key.power)
            fmpq_mul_fmpz(w, w, binomial)
            if not fmpq_is_zero(w):
                acb_set_fmpq(scale, w, prec)
                _acb_vec_scalar_addmul(out, key.value, factor.size, scale, prec)
                used = True
    fmpq_clear(b)
    fmpq_clear(w)
    fmpz_clear(binomial)
    return used


cdef inline int64_t _class_product_legs(const _ClassFactor *f, int64_t j, const int64_t *previous,
                                        int64_t nprevious, const int64_t *target, int64_t ntarget,
                                        bint last, int64_t *out) noexcept nogil:
    cdef int64_t n = 0, placeholder, l
    if last:
        memcpy(out, target, array_bytes(ntarget, sizeof(int64_t)))
        return ntarget
    placeholder = f[j].legs[f[j].nlegs - 1]
    for l in range(nprevious - 1):
        if previous[l] != placeholder:
            out[n] = previous[l]
            n += 1
    for l in range(f[j].nlegs - 1):
        out[n] = f[j].legs[l]
        n += 1
    _class_sort_small(out, n)
    out[n] = previous[nprevious - 1]
    return n + 1


ctypedef struct _ClassProduct:
    const _ClassContext *context
    const _ClassFactor *f
    int64_t nf, width
    const int64_t *legs
    const int64_t *nlegs
    const int64_t *size
    const int64_t *digits
    _ClassScratch *scratch
    _ClassCounts *counts


cdef inline bint _class_compose(const _ClassProduct *product, int64_t j, acb_ptr out,
                                acb_srcptr left, acb_srcptr right) noexcept nogil:
    cdef const _ClassFactor *f = product.f + j
    return _class_binary(product.context, out, product.legs + j * product.width, product.nlegs[j],
                         left, product.legs + (j - 1) * product.width, product.nlegs[j - 1],
                         right, f.legs, f.nlegs, product.digits, product.counts)


cdef inline acb_ptr *_class_tensor_list(int64_t n) noexcept nogil:
    return <acb_ptr *>xcalloc(n + 1, sizeof(acb_ptr))


cdef void _class_clear_list(acb_ptr *rows, int64_t n, int64_t size) noexcept nogil:
    cdef int64_t i
    for i in range(n):
        if rows[i] != NULL:
            _acb_vec_clear(rows[i], size + 1)
            rows[i] = NULL


cdef inline bint _class_put_part(const _ClassProduct *p, int64_t j, acb_ptr *regular, int64_t top,
                                 int64_t pole, int64_t k, acb_srcptr x, acb_srcptr y) noexcept nogil:
    cdef acb_ptr out = NULL
    if k >= 1:
        out = _class_part(&p.scratch.next, pole, k, p.size[j])
    elif j + 1 != p.nf and -k < top:
        if regular[-k] == NULL:
            regular[-k] = acb_vec_alloc(count_sum(p.size[j], 1))
        out = regular[-k]
    return out == NULL or _class_compose(p, j, out, x, y)


cdef inline void _swap_parts(_ClassParts *a, _ClassParts *b) noexcept nogil:
    cdef _ClassPart *data = a.data
    cdef int64_t n = a.n, cap = a.cap
    cdef FlatMap4 *idx = a.index
    a.data, a.n, a.cap, a.index = b.data, b.n, b.cap, b.index
    b.data, b.n, b.cap, b.index = data, n, cap, idx


cdef bint _class_principal(const _ClassProduct *p, int64_t code) noexcept nogil:
    cdef const _ClassFactor *f = p.f
    cdef _ClassScratch *scratch = p.scratch
    cdef const _ClassKey *key
    cdef const _ClassPart *x
    cdef slong prec = p.context.prec
    cdef acb_ptr into
    cdef acb_ptr *regular
    cdef acb_ptr *reg
    cdef acb_ptr *total
    cdef int64_t i, j, n, m, top = 0, t, u, v, regular_size = p.size[0]
    cdef int64_t *order = <int64_t *>xmalloc_array(p.nf, sizeof(int64_t))
    cdef int64_t pending, following, other
    cdef bint ok = True
    for j in range(p.nf):
        m = 0
        for i in range(f[j].nkeys):
            if f[j].keys[i].code == code:
                m = max(m, f[j].keys[i].power)
        order[j] = m
        top = count_sum(top, m)
    _class_parts_clear(&scratch.named)
    if not top:
        free(order)
        return True
    pending = top - order[0]
    for i in range(f[0].nkeys):
        key = f[0].keys + i
        if key.code == code:
            into = _class_part(&scratch.named, key.pole, key.power, p.size[0])
            _acb_vec_add(into, into, key.value, p.size[0], prec)
    regular = _class_tensor_list(top)
    reg = _class_tensor_list(top)
    total = _class_tensor_list(top)
    if p.nf > 1:
        for t in range(pending):
            regular[t] = acb_vec_alloc(count_sum(regular_size, 1))
            if not _class_taylor(regular[t], f, code, t, prec, scratch.scale):
                _acb_vec_clear(regular[t], regular_size + 1)
                regular[t] = NULL
    for j in range(1, p.nf):
        if not ok:
            break
        following = pending - order[j]
        other = top - order[j]
        for t in range(other):
            reg[t] = acb_vec_alloc(count_sum(f[j].size, 1))
            if not _class_taylor(reg[t], f + j, code, t, prec, scratch.scale):
                _acb_vec_clear(reg[t], f[j].size + 1)
                reg[t] = NULL
        _class_parts_clear(&scratch.next)
        for n in range(scratch.named.n):
            x = scratch.named.data + n
            for v in range(other):
                if reg[v] != NULL:
                    ok &= _class_put_part(p, j, total, following, x.pole, x.k - v, x.value, reg[v])
            for i in range(f[j].nkeys):
                key = f[j].keys + i
                if key.code == code:
                    ok &= _class_put_part(p, j, total, following, x.pole, count_sum(x.k, key.power), x.value, key.value)
        for u in range(pending):
            if regular[u] == NULL:
                continue
            for i in range(f[j].nkeys):
                key = f[j].keys + i
                if key.code == code:
                    ok &= _class_put_part(p, j, total, following, key.pole, key.power - u, regular[u], key.value)
            if j == p.nf - 1:
                continue
            for v in range(following - u):
                if reg[v] != NULL:
                    if total[u + v] == NULL:
                        total[u + v] = acb_vec_alloc(count_sum(p.size[j], 1))
                    ok &= _class_compose(p, j, total[u + v], regular[u], reg[v])
        _class_clear_list(reg, other, f[j].size)
        _class_clear_list(regular, pending, regular_size)
        pending = following
        regular, total = total, regular
        regular_size = p.size[j]
        _class_parts_clear(&scratch.named)
        _swap_parts(&scratch.named, &scratch.next)
    _class_clear_list(regular, top, regular_size)
    free(regular)
    free(reg)
    free(total)
    free(order)
    return ok


cdef bint _class_polynomial(const _ClassProduct *p) noexcept nogil:
    cdef const _ClassFactor *f = p.f
    cdef _ClassScratch *scratch = p.scratch
    cdef slong prec = p.context.prec
    cdef int64_t *degree = <int64_t *>xmalloc_array(p.nf, sizeof(int64_t))
    cdef int64_t i, j, degree_sum = 0, negative = 0, total, width, u, v, current_size = p.size[0]
    cdef acb_ptr *series = NULL
    cdef acb_ptr *data
    cdef acb_ptr *nxt
    cdef bint ok = True
    _class_parts_clear(&scratch.named)
    for j in range(p.nf):
        degree[j] = -INT64_MAX
        for i in range(f[j].nkeys):
            degree[j] = max(degree[j], f[j].keys[i].power if f[j].keys[i].code == -3 else -f[j].keys[i].power)
        if degree[j] > 0:
            degree_sum = count_sum(degree_sum, degree[j])
        else:
            negative = count_sum(negative, -degree[j])
    total = degree_sum - negative
    if total < 0:
        free(degree)
        return True
    width = count_sum(total, 1)
    for j in range(p.nf):
        data = _class_tensor_list(width)
        for u in range(width):
            data[u] = acb_vec_alloc(count_sum(f[j].size, 1))
            if not _class_infinity(data[u], f + j, u - degree[j], prec, scratch.scale):
                _acb_vec_clear(data[u], f[j].size + 1)
                data[u] = NULL
        if j == 0:
            series = data
            continue
        nxt = _class_tensor_list(width)
        for u in range(width):
            if series[u] == NULL:
                continue
            for v in range(width - u):
                if data[v] != NULL:
                    if nxt[u + v] == NULL:
                        nxt[u + v] = acb_vec_alloc(count_sum(p.size[j], 1))
                    ok &= _class_compose(p, j, nxt[u + v], series[u], data[v])
        _class_clear_list(data, width, f[j].size)
        _class_clear_list(series, width, current_size)
        free(data)
        free(series)
        series, current_size = nxt, p.size[j]
        if not ok:
            break
    if ok:
        for u in range(width):
            if series[u] != NULL:
                _class_append_part(&scratch.named, -1, total - u, current_size, series[u])
                series[u] = NULL
    _class_clear_list(series, width, current_size)
    free(series)
    free(degree)
    return ok


cdef inline void _class_push_key(_ClassFactor *f, int64_t pole, int64_t power,
                                 int64_t code, acb_srcptr value) noexcept nogil:
    cdef _ClassKey *key
    if value == NULL:
        return
    if f.nkeys == f.cap:
        f.cap = count_product(f.cap, 2) if f.cap else 32
        f.keys = <_ClassKey *>xrealloc_array(f.keys, f.cap, sizeof(_ClassKey))
    key = f.keys + f.nkeys
    key.pole, key.power, key.code, key.value = pole, power, code, value
    f.nkeys += 1


cdef void _class_factor_keys(const _ClassContext *c, const _ClassFunctions *fn, const _ClassTensors *X,
                             const int64_t *at, int64_t nrep, int64_t s, const int64_t *objects,
                             int64_t n, int64_t *digits, _ClassFactor *f) noexcept nogil:
    cdef int64_t i, rep, y, pole, power, code
    f.nkeys = 0
    for i in range(n):
        rep = objects[i]
        y = at[s * nrep + rep]
        if y < 0:
            continue
        pole, power = fn.key_pole[rep], fn.key_power[rep]
        code = -3 if pole < 0 else (-1 if fn.label_kind[pole] == 0 else -2)
        _class_push_key(f, pole, power, code, _class_value(c, X, y, digits))


cdef void _class_scatter_part(const _ClassContext *c, const _ClassFunctions *fn, _ClassTensors *X, const int64_t *at,
                              int64_t nrep, int64_t s, int64_t g, const _ClassPart *p, int64_t *digits) noexcept nogil:
    cdef int64_t rep, y, rank, binding
    cdef acb_ptr into
    rep = fn.destination.get(g, p.pole, p.k, 0)
    y = at[s * nrep + rep] if rep >= 0 else -1
    if y < 0 or X.own[y] == NULL:
        return
    binding = mask_offset(c.domsize, X.mask[y], digits)
    rank = binding_rank(X.bindings + y, binding)
    if rank >= 0:
        into = X.own[y] + X.start[X.base[y] + rank]
        _acb_vec_add(into, into, p.value, p.size, c.prec)


cdef void _class_scatter(const _ClassContext *c, const _ClassFunctions *fn, _ClassTensors *X, const int64_t *at,
                         int64_t nrep, int64_t s, int64_t g, const _ClassParts *parts, int64_t *digits) noexcept nogil:
    cdef int64_t i
    for i in range(parts.n):
        _class_scatter_part(c, fn, X, at, nrep, s, g, parts.data + i, digits)


cdef bint _class_group_product(_ClassDemand *a, const _ClassFunctions *fn, _ClassTensors *X, const int64_t *at,
                               int64_t nrep, int64_t s, int64_t g, _ClassScratch *scratch, _ClassCounts *counts) noexcept nogil:
    cdef const _ClassContext *c = a.context
    cdef int64_t y0 = -1, k, xk, q, q0, q1, own, maxf = 1, nf, choice, fo, viable, width
    cdef int64_t j, i, binding, code
    cdef const int64_t *xm
    cdef const int64_t **objects
    cdef int64_t *nobjects
    cdef int64_t *representative
    cdef int64_t *digits
    cdef int64_t *legs
    cdef int64_t *nlegs
    cdef int64_t *size
    cdef Names bound
    cdef _ClassFactor *f
    cdef _ClassCursor cursor
    cdef _ClassProduct product
    cdef _ClassPart direct
    cdef const _ClassKey *key
    cdef bint dropped, ok = True, mine, alone, empty, has_zero, has_one
    if a.combinations.get(s, g, -2, 0) < 0:
        return True
    for k in range(fn.group_start[g], fn.group_start[g + 1]):
        y0 = at[s * nrep + fn.group_class[k]]
        if y0 >= 0:
            break
    if y0 < 0:
        return True
    xk = _class_legs(X, y0, &xm)
    q0, q1, own = fn.combo_start[g], fn.combo_start[g + 1], fn.group_own[g]
    dropped = fn.group_dropped[g]
    for q in range(q0, q1):
        if a.combinations.get(s, g, q, 0) >= 0:
            maxf = max(maxf, 1 + fn.combo_child_start[q + 1] - fn.combo_child_start[q])
    f = <_ClassFactor *>xcalloc(maxf, sizeof(_ClassFactor))
    objects = <const int64_t **>xmalloc_array(maxf, sizeof(int64_t *))
    nobjects = <int64_t *>xmalloc_array(maxf, 4 * sizeof(int64_t))
    representative, nlegs, size = nobjects + maxf, nobjects + 2 * maxf, nobjects + 3 * maxf
    digits = <int64_t *>xcalloc(c.nfree + 1, sizeof(int64_t))
    product.context, product.f, product.nlegs, product.size = c, f, nlegs, size
    product.digits, product.scratch, product.counts = digits, scratch, counts
    q = q0
    mine = own >= 0
    while (q < q1 or mine) and ok:
        alone = mine and (q == q1 or own < fn.combo_own[q])
        if alone:
            choice, fo, mine = -1, own, False
        else:
            choice, fo = q, fn.combo_own[q]
            q += 1
        viable = a.combinations.get(s, g, choice, 0)
        if viable < 0:
            continue
        nf = _class_factors(fn, fo, choice, objects, nobjects)
        if not _class_product_names(c, fn, X, at, nrep, s, nf, objects, nobjects, X.leg_names[y0], representative, &bound):
            continue
        width = xk
        for j in range(nf):
            f[j].nlegs = _class_legs(X, representative[j], &f[j].legs)
            width = count_sum(width, f[j].nlegs)
        legs = <int64_t *>xmalloc_array(count_product(nf, width), sizeof(int64_t))
        nlegs[0] = f[0].nlegs
        memcpy(legs, f[0].legs, array_bytes(nlegs[0], sizeof(int64_t)))
        if nf == 1 and (xk != nlegs[0] or memcmp(xm, legs, array_bytes(xk, sizeof(int64_t)))):
            free(legs)
            ok = False
            break
        for j in range(1, nf):
            nlegs[j] = _class_product_legs(f, j, legs + (j - 1) * width, nlegs[j - 1], xm, xk, j == nf - 1, legs + j * width)
        product.legs, product.width, product.nf = legs, width, nf
        cursor = _class_cursor(a.support[viable])
        binding = _class_next(&cursor)
        while ok and binding >= 0:
            mask_digits(c.domsize, bound, binding, digits)
            binding = _class_next(&cursor)
            empty = False
            for j in range(nf):
                f[j].size = _class_leg_size(c, f[j].legs, f[j].nlegs, digits)
                size[j] = _class_leg_size(c, legs + j * width, nlegs[j], digits)
                if not f[j].size or not size[j]:
                    empty = True
                    break
            if empty:
                continue
            for j in range(nf):
                _class_factor_keys(c, fn, X, at, nrep, s, objects[j], nobjects[j], digits, f + j)
                if not f[j].nkeys:
                    empty = True
                    break
            if empty:
                continue
            if nf == 1:
                for i in range(f[0].nkeys):
                    key = f[0].keys + i
                    if dropped and key.code == -3:
                        continue
                    direct.pole, direct.k = key.pole, key.power
                    direct.size, direct.value = f[0].size, <acb_ptr>key.value
                    _class_scatter_part(c, fn, X, at, nrep, s, g, &direct, digits)
                continue
            has_zero = False
            has_one = False
            for j in range(nf):
                for i in range(f[j].nkeys):
                    code = f[j].keys[i].code
                    if code == -1:
                        has_zero = True
                    elif code == -2:
                        has_one = True
            if has_zero:
                ok = _class_principal(&product, -1)
                if ok:
                    _class_scatter(c, fn, X, at, nrep, s, g, &scratch.named, digits)
            if has_one and ok:
                ok = _class_principal(&product, -2)
                if ok:
                    _class_scatter(c, fn, X, at, nrep, s, g, &scratch.named, digits)
            if not dropped and ok:
                ok = _class_polynomial(&product)
                if ok:
                    _class_scatter(c, fn, X, at, nrep, s, g, &scratch.named, digits)
        free(legs)
    for j in range(maxf):
        free(f[j].keys)
    free(f)
    free(objects)
    free(nobjects)
    free(digits)
    return ok


ctypedef struct _ClassMapPlan:
    const int64_t *roots
    const int64_t *root_start
    const int64_t *level
    const int64_t *sigma
    const int64_t *rep
    const int64_t *entry_start
    const int64_t *entry_root
    const int64_t *entry_base
    const uint8_t *entry_kind
    const int64_t *at
    const int64_t *scalar_leaf
    const int64_t *root_slot
    int64_t nroot, nsigma, nrep, nscalar, ndistinct, nlevel
    int64_t *leader
    int64_t *formed_start
    int64_t *formed
    int64_t *released_start
    int64_t *released


cdef inline int64_t _class_base(const _ClassMapPlan *p, int64_t s, int64_t e) noexcept nogil:
    return p.at[s * p.nrep + p.entry_base[e]] if p.entry_kind[e] else p.scalar_leaf[s * p.nscalar + p.entry_base[e]]


cdef inline int64_t _class_root(const _ClassMapPlan *p, int64_t s, int64_t e) noexcept nogil:
    return p.root_slot[s * p.ndistinct + p.entry_root[e]]


cdef inline bint _class_flat(const _ClassFunctions *fn, int64_t rep) noexcept nogil:
    return fn.rep_first[2] <= rep < fn.rep_first[3]


cdef void _class_map_tables(TableSet pin, object tables, _ClassMapPlan *p, _ClassContext *c, _ClassFunctions *fn,
                            _ClassTensors *L, _ClassTensors *X, _ClassArena *arena) except *:
    cdef int64_t nat, g, k, rep, s
    c.mask_free = pin.i64(tables, "mask_free", NULL)
    c.dim_start = pin.i64(tables, "mask_dim_start", NULL)
    c.dims = pin.i64(tables, "mask_dim", NULL)
    p.roots = pin.i64(tables, "roots", &p.nroot)
    p.root_start = pin.i64(tables, "root_start", NULL)
    p.level = pin.i64(tables, "object_level", NULL)
    p.entry_root = pin.i64(tables, "entry_root", NULL)
    p.entry_base = pin.i64(tables, "entry_base", NULL)
    p.entry_kind = pin.u8(tables, "entry_kind", NULL)
    p.sigma = pin.i64(tables, "object_sigma", NULL)
    p.rep = pin.i64(tables, "object_rep", NULL)
    p.entry_start = pin.i64(tables, "entry_start", &p.nrep)
    p.at = pin.i64(tables, "object_at", &nat)
    p.scalar_leaf = pin.i64(tables, "scalar_leaf", &p.nscalar)
    p.root_slot = pin.i64(tables, "root_slot", &p.ndistinct)
    _class_read_functions(pin, tables, fn)
    _class_tensors(pin, tables, b"leaf", L, c)
    _class_tensors(pin, tables, b"object", X, c)
    L.base = <int64_t *>pin.i64(tables, "leaf_base", NULL)
    L.start = <int64_t *>pin.i64(tables, "leaf_start", NULL)
    p.nrep -= 1
    p.nsigma = nat // p.nrep if p.nrep else 1
    p.nscalar //= p.nsigma
    p.ndistinct //= p.nsigma
    p.leader = <int64_t *>_class_alloc(arena, count_product(p.nsigma, fn.ngroup) + 1, sizeof(int64_t))
    for g in range(fn.ngroup):
        for k in range(fn.group_start[g], fn.group_start[g + 1]):
            rep = fn.group_class[k]
            fn.destination.put(g, fn.key_pole[rep], fn.key_power[rep], 0, rep)
            for s in range(p.nsigma):
                if not p.leader[s * fn.ngroup + g] and p.at[s * p.nrep + rep] >= 0:
                    p.leader[s * fn.ngroup + g] = rep + 1


cdef void _class_schedule(_ClassMapPlan *p, const _ClassFunctions *fn, int64_t count,
                          const int64_t *wanted, int64_t nwanted, _ClassArena *arena) noexcept nogil:
    cdef int64_t x, y, w, s, rep, g, i, e, l
    cdef int64_t *last = <int64_t *>xcalloc(count + 1, sizeof(int64_t))
    cdef int64_t *current
    cdef int64_t *release
    for x in range(count):
        p.nlevel = max(p.nlevel, p.level[x] + 1)
        s, rep = p.sigma[x], p.rep[x]
        if _class_flat(fn, rep):
            g = fn.group_of[rep - fn.rep_first[2]]
            for i in range(fn.succ_start[g], fn.succ_start[g + 1]):
                y = p.at[s * p.nrep + fn.succ[i]]
                if y >= 0 and p.level[x] > last[y]:
                    last[y] = p.level[x]
        for e in range(p.entry_start[rep], p.entry_start[rep + 1]):
            if p.entry_kind[e]:
                y = _class_base(p, s, e)
                if p.level[x] > last[y]:
                    last[y] = p.level[x]
    for w in range(nwanted):
        x = wanted[w]
        if 0 <= x < count:
            last[x] = -1
    p.formed_start = <int64_t *>_class_alloc(arena, p.nlevel + 2, sizeof(int64_t))
    p.released_start = <int64_t *>_class_alloc(arena, p.nlevel + 2, sizeof(int64_t))
    p.formed = <int64_t *>_class_alloc(arena, count + 1, sizeof(int64_t))
    p.released = <int64_t *>_class_alloc(arena, count + 1, sizeof(int64_t))
    for x in range(count):
        p.formed_start[p.level[x] + 1] += 1
        if last[x] >= 0:
            p.released_start[max(last[x], p.level[x]) + 1] += 1
    for l in range(p.nlevel):
        p.formed_start[l + 1] += p.formed_start[l]
        p.released_start[l + 1] += p.released_start[l]
    current = <int64_t *>xmalloc_array(p.nlevel + 1, 2 * sizeof(int64_t))
    release = current + p.nlevel + 1
    memcpy(current, p.formed_start, array_bytes(p.nlevel + 1, sizeof(int64_t)))
    memcpy(release, p.released_start, array_bytes(p.nlevel + 1, sizeof(int64_t)))
    for x in range(count):
        l = p.level[x]
        p.formed[current[l]] = x
        current[l] += 1
        if last[x] >= 0:
            l = max(l, last[x])
            p.released[release[l]] = x
            release[l] += 1
    free(current)
    free(last)


cdef void _class_reach_maps(const _ClassMapPlan *p, const _ClassFunctions *fn, _ClassDemand *a,
                            _ClassTensors *L, _ClassTensors *X, const int64_t *wanted, int64_t nwanted) noexcept nogil:
    cdef int backward
    cdef int64_t w, x, step, l, i, s, rep, g, target, b, joint, token, e
    cdef _ClassTensors *B
    _class_geometry(a, L, True)
    _class_geometry(a, X, False)
    a.head = <int64_t *>xcalloc(p.nroot + 1, sizeof(int64_t))
    for backward in range(2):
        if backward:
            for w in range(nwanted):
                x = wanted[w]
                if 0 <= x < X.count:
                    X.needed[x] = X.possible[x]
        for step in range(p.nlevel):
            l = p.nlevel - 1 - step if backward else step
            for i in range(p.formed_start[l], p.formed_start[l + 1]):
                x = p.formed[i]
                s, rep = p.sigma[x], p.rep[x]
                if _class_flat(fn, rep):
                    g = fn.group_of[rep - fn.rep_first[2]]
                    if p.leader[s * fn.ngroup + g] == rep + 1:
                        _class_group_bindings(a, fn, X, p.at, p.nrep, s, g, backward)
                    continue
                target = X.needed[x] if backward else X.geometry[x]
                if not target:
                    continue
                for e in range(p.entry_start[rep], p.entry_start[rep + 1]):
                    B = X if p.entry_kind[e] else L
                    b = _class_base(p, s, e)
                    joint = _class_combine(a, target, B.possible[b], False)
                    if not joint:
                        continue
                    if backward:
                        _class_subscribe(a, _class_root(p, s, e), joint)
                        if p.entry_kind[e]:
                            token = _class_project(a, joint, B.mask[b])
                            B.needed[b] = _class_combine(a, B.needed[b], token, True)
                    else:
                        token = _class_project(a, joint, X.mask[x])
                        X.possible[x] = _class_combine(a, X.possible[x], token, True)


ctypedef struct _ClassSelectCtx:
    _ClassDemand *demand
    const int64_t *slots


cdef void _class_select_bindings(void *ctx, int64_t r, Names dep, AcceptBinding accept, void *builder) noexcept nogil:
    cdef _ClassSelectCtx *sel = <_ClassSelectCtx *>ctx
    cdef _ClassDemand *a = sel.demand
    cdef int64_t slot = sel.slots[r], read = a.head[slot], token = 0, row
    cdef Names target = names_union(a.context.names, dep, 0)
    cdef _ClassSupport sup
    cdef _ClassCursor cur
    while read:
        token = _class_combine(a, token, _class_project(a, a.reads[read - 1].support, target), True)
        read = a.reads[read - 1].next
    if not token:
        return
    sup = a.support[token]
    if sup.full:
        accept(builder, -1)
    else:
        cur = _class_cursor(sup)
        row = _class_next(&cur)
        while row >= 0:
            accept(builder, row)
            row = _class_next(&cur)


cdef void _class_coefficients(Evaluator ev, const _ClassMapPlan *p, _ClassDemand *a,
                              int64_t s, int64_t threads) except *:
    cdef _ClassContext *c = a.context
    cdef _ClassSelectCtx sel
    cdef int64_t r, k, slot, count
    cdef vector[int64_t] slots, roots
    cdef Names *dep
    cdef BindingRows *rows
    cdef acb_ptr *vals
    for r in range(p.root_start[s], p.root_start[s+1]):
        if a.head[r]:
            slots.push_back(r)
            roots.push_back(p.roots[r])
    count = <int64_t>slots.size()
    if not count:
        return
    sel.demand, sel.slots = a, slots.data()
    dep = <Names *>xcalloc(count, sizeof(Names))
    rows = <BindingRows *>xcalloc(count, sizeof(BindingRows))
    vals = <acb_ptr *>xcalloc(count, sizeof(acb_ptr))
    try:
        evaluator_static_selected(&ev.data, count, roots.data(), dep, rows, vals,
                                  threads, NULL, _class_select_bindings, &sel)
        for k in range(count):
            slot = slots[<size_t>k]
            c.dep[slot] = names_union(c.names, dep[k], 0)
            c.root_rows[slot] = rows[k]
            c.root[slot] = vals[k]
    finally:
        free(dep)
        free(rows)
        free(vals)


cdef void _class_clear_roots(_ClassContext *c, int64_t first, int64_t end) noexcept nogil:
    cdef int64_t r
    for r in range(first, end):
        if c.root[r] != NULL:
            _acb_vec_clear(c.root[r], c.root_rows[r].count)
            free(c.root_rows[r].index)


cdef inline acb_srcptr _class_coefficient(const _ClassContext *c, int64_t slot, const int64_t *digits) noexcept nogil:
    cdef int64_t index = mask_offset(c.domsize, c.dep[slot], digits)
    return c.root[slot] + binding_rank(c.root_rows + slot, index)


cdef bint _class_form(const _ClassMapPlan *p, const _ClassFunctions *fn, _ClassDemand *a,
                      _ClassTensors *X, _ClassTensors *L, int64_t x, int64_t *digits, _ClassCounts *counts) noexcept nogil:
    cdef _ClassContext *c = a.context
    cdef int64_t s = p.sigma[x], rep = p.rep[x], g, xk, bk, rank, e, b, slot, y, n
    cdef const int64_t *xm
    cdef const int64_t *bm
    cdef const BindingRows *rows
    cdef Names mask, extra
    cdef _ClassScratch scratch
    cdef FlatMap4 named_idx, next_idx
    cdef _ClassTensors *B
    cdef acb_ptr into
    cdef acb_srcptr base
    cdef bint ok = True
    if _class_flat(fn, rep):
        g = fn.group_of[rep - fn.rep_first[2]]
        if p.leader[s * fn.ngroup + g] != rep + 1:
            return True
        memset(&scratch, 0, sizeof(_ClassScratch))
        scratch.named.index = &named_idx
        scratch.next.index = &next_idx
        acb_init(scratch.scale)
        ok = _class_group_product(a, fn, X, p.at, p.nrep, s, g, &scratch, counts)
        _class_parts_clear(&scratch.named)
        _class_parts_clear(&scratch.next)
        free(scratch.named.data)
        free(scratch.next.data)
        acb_clear(scratch.scale)
        return ok
    if not X.needed[x]:
        return True
    mask = X.mask[x]
    xk = _class_legs(X, x, &xm)
    rows = X.bindings + x
    memset(digits, 0, array_bytes(c.nfree + 1, sizeof(int64_t)))
    for rank in range(rows.count):
        into = X.own[x] + X.start[X.base[x] + rank]
        mask_digits(c.domsize, mask, binding_index(rows, rank), digits)
        for e in range(p.entry_start[rep], p.entry_start[rep + 1]):
            B = X if p.entry_kind[e] else L
            b = _class_base(p, s, e)
            slot = _class_root(p, s, e)
            if not B.possible[b] or c.root[slot] == NULL:
                continue
            bk = _class_legs(B, b, &bm)
            extra = names_difference(c.names, B.mask[b], mask)
            n = mask_size(c.domsize, extra)
            for y in range(n):
                mask_digits(c.domsize, extra, y, digits)
                base = _class_value(c, B, b, digits)
                if base != NULL:
                    ok &= _class_scale(c, into, xm, xk, base, bm, bk,
                                       _class_coefficient(c, slot, digits), digits, counts)
    return ok


cdef inline int64_t _class_set_nonzero(_ClassTensors *X, int64_t x) noexcept nogil:
    cdef int64_t stop = X.size[x], j, offset
    if X.own[x] == NULL:
        return 0
    for j in range(X.base[x + 1] - 1, X.base[x] - 1, -1):
        offset = X.start[j]
        X.nonzero[j] = not _acb_vec_is_zero(X.own[x] + offset, stop - offset)
        stop = offset
    return X.size[x]


cdef int _class_compose_levels(const _ClassMapPlan *p, const _ClassFunctions *fn, _ClassDemand *a,
                               _ClassTensors *X, _ClassTensors *L, int64_t threads, _ClassCounts *total,
                               int64_t begin, int64_t end_level, int64_t *live_count, int64_t *peak) noexcept nogil:
    cdef int64_t current, first, end, i, x, live = live_count[0], stride = round_up_64(a.context.nfree + 1, sizeof(int64_t))
    cdef int64_t *digits = <int64_t *>xcalloc(count_product(threads, stride), sizeof(int64_t))
    cdef _ClassCounts *workers = <_ClassCounts *>xcalloc(threads, sizeof(_ClassCounts))
    cdef int error = 0
    for i in range(threads):
        fmpz_init(workers[i].terms)
        fmpz_init(workers[i].products)
    for current in range(begin, end_level):
        first, end = p.formed_start[current], p.formed_start[current + 1]
        with parallel(num_threads=<int>threads):
            for i in prange(first, end, schedule='static'):
                x = p.formed[i]
                if X.size[x]:
                    X.own[x] = acb_vec_alloc(X.size[x])
            for i in prange(first, end, schedule='dynamic', chunksize=1):
                error |= not _class_form(p, fn, a, X, L, p.formed[i], digits + threadid() * stride, workers + threadid())
            for i in prange(first, end, schedule='dynamic', chunksize=8):
                live += _class_set_nonzero(X, p.formed[i])
        if live > peak[0]:
            peak[0] = live
        for i in range(p.released_start[current], p.released_start[current + 1]):
            x = p.released[i]
            if X.own[x] != NULL:
                _acb_vec_clear(X.own[x], X.size[x])
                X.own[x] = NULL
                live -= X.size[x]
    for i in range(threads):
        fmpz_add(total.terms, total.terms, workers[i].terms)
        fmpz_add(total.products, total.products, workers[i].products)
        fmpz_clear(workers[i].terms)
        fmpz_clear(workers[i].products)
        free(workers[i].work)
    free(workers)
    free(digits)
    live_count[0] = live
    return error


cdef object _class_results(const _ClassContext *c, _ClassTensors *X, const int64_t *wanted, int64_t nwanted):
    cdef int64_t *readers = <int64_t *>xcalloc(X.count + 1, sizeof(int64_t))
    cdef int64_t w, x, n, nout, j, k, index, size, into, total = 0, offset
    cdef BindingRows *rows
    cdef int64_t *positions
    cdef int64_t *starts
    cdef acb_ptr packed = NULL
    cdef NativeBalls balls
    maps = []
    try:
        for w in range(nwanted):
            x = wanted[w]
            if 0 <= x < X.count:
                readers[x] += 1
        for w in range(nwanted):
            x = wanted[w]
            if not 0 <= x < X.count:
                raise ValueError("a wanted object is not formed")
            rows = X.bindings + x
            n = mask_size(c.domsize, X.mask[x])
            nout = 0
            total = 0
            for j in range(rows.count):
                if X.nonzero[X.base[x] + j]:
                    nout += 1
                    offset = X.start[X.base[x] + j]
                    size = (X.size[x] if j + 1 == rows.count else X.start[X.base[x] + j + 1]) - offset
                    total = count_sum(total, size)
            positions = NULL
            indices = None if nout == n else _class_bytes(nout, sizeof(int64_t), <void **>&positions)
            starts_bytes = _class_bytes(nout + 1, sizeof(int64_t), <void **>&starts)
            starts[0] = 0
            if nout == rows.count and readers[x] == 1 and X.own[x] != NULL:
                for j in range(rows.count):
                    if positions != NULL:
                        positions[j] = binding_index(rows, j)
                    starts[j + 1] = X.size[x] if j + 1 == rows.count else X.start[X.base[x] + j + 1]
                balls = take_balls(&X.own[x], X.size[x])
                readers[x] = 0
                maps.append((indices, starts_bytes, balls))
                continue
            packed = acb_vec_alloc(total) if total else NULL
            into = 0
            for j in range(rows.count):
                if not X.nonzero[X.base[x] + j]:
                    continue
                index = binding_index(rows, j)
                offset = X.start[X.base[x] + j]
                size = (X.size[x] if j + 1 == rows.count else X.start[X.base[x] + j + 1]) - offset
                if positions != NULL:
                    positions[into] = index
                starts[into + 1] = starts[into] + size
                if size:
                    if readers[x] == 1:
                        for k in range(size):
                            acb_swap(packed + starts[into] + k, X.own[x] + offset + k)
                    else:
                        _acb_vec_set(packed + starts[into], X.own[x] + offset, size)
                into += 1
            balls = take_balls(&packed, total)
            readers[x] -= 1
            if not readers[x] and X.own[x] != NULL:
                _acb_vec_clear(X.own[x], X.size[x])
                X.own[x] = NULL
            maps.append((indices, starts_bytes, balls))
        return maps
    finally:
        if packed != NULL:
            _acb_vec_clear(packed, total)
        free(readers)


def class_maps(list evaluators, dict tables, list leaves, list wanted, int64_t threads):
    cdef TableSet pin = TableSet()
    cdef Evaluator ev
    cdef NamePool names
    cdef _ClassArena arena
    cdef _ClassFunctions fn
    cdef _ClassContext c
    cdef _ClassDemand demand
    cdef FlatMap4 f_dest, d_shapes, d_ops, d_proj, d_sub, d_comb
    cdef _ClassMapPlan plan
    cdef _ClassTensors L, X
    cdef _ClassCounts operations
    cdef fmpz_t components
    cdef int64_t nwanted = len(wanted), x, j, s, live = 0, peak = 0
    cdef int64_t levels = tables["levels_per_image"]
    cdef int64_t *chosen
    cdef double started, composed_at, compose_seconds = 0
    if threads < 1:
        raise ValueError("threads must be positive")
    ev = evaluators[0]
    memset(&arena, 0, sizeof(_ClassArena))
    names_init(&names)
    memset(&fn, 0, sizeof(_ClassFunctions))
    memset(&c, 0, sizeof(_ClassContext))
    memset(&demand, 0, sizeof(_ClassDemand))
    memset(&plan, 0, sizeof(_ClassMapPlan))
    memset(&L, 0, sizeof(_ClassTensors))
    memset(&X, 0, sizeof(_ClassTensors))
    memset(&operations, 0, sizeof(_ClassCounts))
    fn.destination = &f_dest
    demand.shapes = &d_shapes
    demand.operations = &d_ops
    demand.projections = &d_proj
    demand.subscriptions = &d_sub
    demand.combinations = &d_comb
    fmpz_init(operations.terms)
    fmpz_init(operations.products)
    fmpz_init(components)
    c.domsize, c.nfree, c.prec, c.names = ev.data.domsize, ev.data.nfree, ev.data.prec, &names
    demand.context = &c
    try:
        _class_map_tables(pin, tables, &plan, &c, &fn, &L, &X, &arena)
        for value in leaves:
            L.total = count_sum(L.total, (<_BallView>value).count if isinstance(value, _BallView) else 1)
        L.values = acb_vec_alloc(count_sum(L.total, 1))
        j = 0
        for value in leaves:
            if isinstance(value, _BallView):
                (<_BallView>value).copy(L.values + j)
                j += (<_BallView>value).count
            else:
                decode_acb(L.values + j, value)
                j += 1
        chosen = <int64_t *>_class_alloc(&arena, nwanted + 1, sizeof(int64_t))
        for j in range(nwanted):
            chosen[j] = wanted[j]
        started = omp_get_wtime()
        _class_schedule(&plan, &fn, X.count, chosen, nwanted, &arena)
        _class_reach_maps(&plan, &fn, &demand, &L, &X, chosen, nwanted)
        d_sub.clear()
        _class_layout(&demand, &X, threads)
        for x in range(X.count):
            fmpz_add_ui(components, components, X.size[x])
        c.root_rows = <BindingRows *>xcalloc(plan.nroot + 1, sizeof(BindingRows))
        c.dep = <Names *>xcalloc(plan.nroot + 1, sizeof(Names))
        c.root = <acb_ptr *>xcalloc(plan.nroot + 1, sizeof(acb_ptr))
        for s in range(plan.nsigma):
            _class_coefficients(evaluators[s], &plan, &demand, s, threads)
            composed_at = omp_get_wtime()
            try:
                if _class_compose_levels(&plan, &fn, &demand, &X, &L, threads, &operations,
                                         s * levels, min((s+1)*levels, plan.nlevel), &live, &peak):
                    raise ValueError("the legs of a composition do not match its object")
            finally:
                _class_clear_roots(&c, plan.root_start[s], plan.root_start[s+1])
            compose_seconds += omp_get_wtime() - composed_at
        maps = _class_results(&c, &X, chosen, nwanted)
        return maps, {"coefficient_seconds": omp_get_wtime() - started - compose_seconds, "composition_seconds": compose_seconds,
                      "terms": pylong_of_fmpz(operations.terms), "products": pylong_of_fmpz(operations.products),
                      "components": pylong_of_fmpz(components), "live_components_peak": peak}
    finally:
        free(c.root)
        free(c.dep)
        free(c.root_rows)
        _class_demand_clear(&demand)
        _class_tensors_clear(&L, True)
        _class_tensors_clear(&X, False)
        names_clear(&names)
        fmpz_clear(components)
        fmpz_clear(operations.terms)
        fmpz_clear(operations.products)
        _class_clear_arena(&arena)
