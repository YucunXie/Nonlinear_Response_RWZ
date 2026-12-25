# distutils: language = c++
# cython: language_level=3, boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True
from cython.parallel cimport prange, threadid
from libc.stdint cimport int32_t, int64_t, uint8_t
from libc.stdlib cimport free, qsort
from libc.string cimport memcmp, memcpy, memset
from libcpp.vector cimport vector
from openmp cimport omp_get_wtime

from numeric.flint_api cimport (
    _acb_vec_add,
    _acb_vec_clear,
    _acb_vec_is_zero,
    _acb_vec_scalar_mul,
    _acb_vec_set,
    _acb_vec_sub,
    _acb_vec_swap,
    _acb_vec_zero,
    acb_add,
    acb_addmul,
    acb_clear,
    acb_div_ui,
    acb_dot,
    acb_get_mag,
    acb_get_mag_lower,
    acb_get_mid,
    acb_imagref,
    acb_init,
    acb_inv,
    acb_is_finite,
    acb_is_zero,
    acb_mul,
    acb_neg,
    acb_one,
    acb_ptr,
    acb_realref,
    acb_set,
    acb_set_round,
    acb_sqr,
    acb_srcptr,
    acb_struct,
    acb_sub,
    acb_sub_ui,
    acb_swap,
    acb_t,
    acb_zero,
    arb_clear,
    arb_init,
    arb_midref,
    arb_radref,
    arb_t,
    arb_zero,
    arf_clear,
    arf_get_fmpz_2exp,
    arf_init,
    arf_set_mag,
    arf_t,
    flint_free,
    flint_malloc,
    flint_realloc,
    fmpz_bits,
    fmpz_clear,
    fmpz_fits_si,
    fmpz_get_si,
    fmpz_init,
    fmpz_t,
    mag_clear,
    mag_cmp,
    mag_div,
    mag_hypot,
    mag_init,
    mag_is_inf,
    mag_is_zero,
    mag_max,
    mag_mul_lower,
    mag_struct,
    mag_t,
    mag_zero,
    slong,
)
from numeric._common cimport (
    BindingRows,
    FlatMap4,
    Key4,
    NamePool,
    Names,
    SpanPool,
    TableSet,
    _BallView,
    acb_vec_alloc,
    array_bytes,
    binding_rank,
    count_product,
    count_sum,
    decode_acb,
    decode_points,
    encode_arb,
    encode_jet,
    has_name,
    int64_row_order,
    mask_digits,
    mask_offset,
    mask_size,
    names_clear,
    names_difference,
    names_from_rows,
    names_init,
    names_union,
    put_int64,
    round_up_64,
    word_count,
    xcalloc,
    xmalloc_array,
    xrealloc_array,
)
from numeric._evaluator cimport (
    Evaluator,
    EvaluatorData,
    Plan,
    Topology,
    evaluator_plan,
    evaluator_plan_dynamic,
    evaluator_points,
    evaluator_release,
    evaluator_topology,
    evaluator_topology_free,
    jet_addmul,
    jet_mul,
)


cdef inline void *_eng_grow(void *rows, int64_t used, int64_t *cap, size_t width) noexcept nogil:
    if used == cap[0]:
        cap[0] = count_product(2, cap[0]) if cap[0] else 1024
        return xrealloc_array(rows, cap[0], width)
    return rows


cdef inline int64_t *_eng_ints(int64_t n) noexcept nogil:
    return <int64_t *>xcalloc(count_sum(n, 1), sizeof(int64_t))


cdef struct EngApp:
    int64_t out_slot, node, in_slot, request, factor


cdef struct EngEntry:
    int64_t row, column, request


cdef struct EngNode:
    int64_t rule, nlocal, nslot
    int64_t *slot_start
    int64_t *master_row
    int64_t applications_start, applications_end, entries_start, entries_end


cdef struct EngData:
    EvaluatorData **evaluators
    Plan **plans
    int64_t nevaluator, nfree, maxitems, nalpha, mode_space, threads
    slong length, prec
    const int64_t *domsize
    NamePool names
    Names *block_mask
    Names *monomial_mask

    const int64_t *field_free
    const int64_t *field_start
    const int64_t *ncomp
    const int64_t *space
    const int64_t *state_fields
    const int64_t *state_start
    const int64_t *block_start
    const int64_t *rule_kind
    const int64_t *rule_block
    const int64_t *rule_pole
    const int64_t *rule_inverse
    const int64_t *rule_power
    const int64_t *r0_rule
    const int64_t *term_start
    const int64_t *term_target
    const int64_t *term_row
    const int64_t *term_column
    const int64_t *term_monomial
    const int64_t *term_root
    const int64_t *term_perm
    const int64_t *entry_start
    const int64_t *entry_row
    const int64_t *entry_column
    const int64_t *entry_root
    const int64_t *entry_perm
    const int64_t *action_rule
    const int64_t *action_local
    const int64_t *action_monomial
    const int64_t *action_root
    const int64_t *smaster_block
    const int64_t *smaster_pole
    const int64_t *smaster_local
    const int64_t *monomial_leaf
    int64_t naction_rows, nblock, nsmaster

    const int64_t *angular_instance
    const int64_t *sparse_start
    const int64_t *sparse_count
    const int64_t *binding_index
    const int64_t *instance_block
    const int64_t *block_leg
    const int64_t *block_value
    const int64_t *leg_space
    const int64_t *leg_variance
    const int64_t *leg_dim
    acb_ptr angular_values
    int64_t nangular_values

    int64_t nmaster
    int64_t *master_smaster
    int64_t *master_combo
    int64_t *master_digits
    FlatMap4 *master_map
    FlatMap4 *smaster_map
    FlatMap4 *node_map
    FlatMap4 *request_map
    EngNode *nodes
    EngApp *applications
    EngEntry *entries
    EngApp *actions
    int64_t *action_start
    int64_t nnode, cnode, nsource, source_apps, max_source_nslot
    int64_t napplication, capplication, nentry, centry, naction, caction
    int64_t *source_release
    int64_t *release_next
    int64_t nderow
    int64_t *derow_node
    int64_t *derow_slot
    int64_t *master_derow
    acb_ptr factors
    int64_t nfactor, cfactor, nreq, creq
    int64_t *req_root
    int64_t *req_binding
    int64_t *req_perm

    int64_t *pattern_bits
    int64_t *pattern_count
    acb_ptr *pattern_nu
    acb_ptr points
    acb_ptr stat
    acb_ptr source_weights
    int64_t source_weight_size
    acb_ptr *dyns
    int64_t ndyn, npoints
    int64_t *ndyns
    int64_t *position
    acb_ptr shift
    int64_t ninst, nvrow, nvterm, pV
    int64_t *inst_block
    int64_t *inst_start
    int64_t *vrow_master
    int64_t *vptr
    int64_t *vsplit
    int64_t *vcol
    int64_t *vpow
    acb_ptr vval
    double seconds_actions, seconds_rows, seconds_static, seconds_points


cdef inline Names _eng_rule_mask(EngData *e, int64_t r) noexcept nogil:
    return e.block_mask[e.rule_block[r]]


cdef inline Names _eng_master_mask(EngData *e, int64_t m) noexcept nogil:
    return e.block_mask[e.smaster_block[m]]


cdef inline int64_t _eng_field_offset(EngData *e, int64_t f, const int64_t *digits) noexcept nogil:
    return e.field_start[f] + (digits[e.field_free[f]] if e.field_free[f] >= 0 else 0)


cdef int64_t _eng_combos(EngData *e, int64_t state, const int64_t *digits) noexcept nogil:
    cdef int64_t j, total = 1
    for j in range(e.state_start[state], e.state_start[state + 1]):
        total = count_product(total, e.ncomp[_eng_field_offset(e, e.state_fields[j], digits)])
    return total


cdef int64_t _eng_channels(EngData *e, int64_t state, const int64_t *digits, int64_t combo,
                           int64_t *fields, int64_t *spaces, int64_t *components) noexcept nogil:
    cdef int64_t n = e.state_start[state + 1] - e.state_start[state]
    cdef int64_t j, f, off
    for j in range(n - 1, -1, -1):
        f = e.state_fields[e.state_start[state] + j]
        off = _eng_field_offset(e, f, digits)
        fields[j], spaces[j], components[j] = f, e.space[off], combo % e.ncomp[off]
        combo = combo // e.ncomp[off]
    return n


cdef int64_t _eng_binding(EngData *e, int64_t m, const int64_t *digits) noexcept nogil:
    cdef int64_t binding = mask_offset(e.domsize, e.monomial_mask[m], digits)
    cdef int64_t first = e.sparse_start[m], instance
    cdef BindingRows sparse
    if first >= 0:
        sparse.count = e.sparse_count[m]
        sparse.index = <int64_t *>(e.binding_index + first)
        binding = binding_rank(&sparse, binding)
        if binding < 0:
            return -1
    instance = e.angular_instance[m] + binding
    return instance if e.instance_block[instance] < e.instance_block[instance + 1] else -1


cdef bint _eng_angular(const EngData *e, int64_t instance, int64_t nin, const int64_t *fi, const int64_t *si,
                       const int64_t *ci, int64_t nout, const int64_t *fo, const int64_t *so, const int64_t *co,
                       uint8_t *leg_scratch, acb_ptr out, int64_t *single) noexcept nogil:
    cdef int64_t block, leg, i, j, idx, comp, match, first, end
    cdef uint8_t *ui = leg_scratch
    cdef uint8_t *uo = ui + e.maxitems + 1
    cdef bint any_hit = False, mismatch, is_leg
    acb_zero(out)
    for block in range(e.instance_block[instance], e.instance_block[instance + 1]):
        first, end = e.block_leg[block], e.block_leg[block + 1]
        memset(ui, 0, nin)
        memset(uo, 0, nout)
        mismatch = False
        for i in range(nin):
            is_leg = False
            for leg in range(first, end):
                if e.leg_space[leg] == si[i]:
                    is_leg = True
                    break
            if is_leg:
                continue
            match = -1
            for j in range(nout):
                if not uo[j] and so[j] == si[i]:
                    match = j
                    break
            if match < 0 or fo[match] != fi[i] or co[match] != ci[i]:
                mismatch = True
                break
            ui[i], uo[match] = 1, 1
        if mismatch:
            continue
        idx = 0
        for leg in range(first, end):
            comp = -1
            if e.leg_variance[leg] == 0:
                for i in range(nin):
                    if not ui[i] and si[i] == e.leg_space[leg]:
                        comp, ui[i] = ci[i], 1
                        break
            else:
                for j in range(nout):
                    if not uo[j] and so[j] == e.leg_space[leg]:
                        comp, uo[j] = co[j], 1
                        break
            if comp < 0:
                mismatch = True
                break
            idx = count_sum(count_product(idx, e.leg_dim[leg]), comp)
        for i in range(nin):
            if not ui[i]:
                mismatch = True
        for j in range(nout):
            if not uo[j]:
                mismatch = True
        if not mismatch:
            idx += e.block_value[block]
            acb_add(out, out, e.angular_values + idx, e.prec)
            single[0] = -1 if any_hit else idx
            any_hit = True
    return any_hit and not acb_is_zero(out)


cdef int64_t _eng_request(EngData *e, int64_t root, int64_t perm, Names mask, const int64_t *digits) except -1:
    cdef int64_t offset = mask_offset(e.domsize, mask, digits)
    cdef int64_t r = e.request_map.get(root, perm, <int64_t>mask, offset)
    cdef int64_t j
    if r >= 0:
        return r
    if perm < 0 or perm >= e.nevaluator or e.evaluators[perm] == NULL:
        raise ValueError(f"a coefficient at permutation {perm}, which has no evaluator")
    if e.nreq == e.creq:
        e.creq = count_product(2, e.creq) if e.creq else 1024
        e.req_root = <int64_t *>xrealloc_array(e.req_root, e.creq, sizeof(int64_t))
        e.req_perm = <int64_t *>xrealloc_array(e.req_perm, e.creq, sizeof(int64_t))
        e.req_binding = <int64_t *>xrealloc_array(e.req_binding, count_product(e.creq, max(e.nfree, 1)), sizeof(int64_t))
    r = e.nreq
    e.nreq += 1
    e.req_root[r], e.req_perm[r] = root, perm
    for j in range(e.nfree):
        e.req_binding[r * e.nfree + j] = digits[j] if has_name(mask, j) else -1
    e.request_map.put(root, perm, <int64_t>mask, offset, r)
    return r


cdef int64_t _eng_factor(EngData *e, acb_srcptr value, int64_t single) noexcept nogil:
    cdef int64_t i
    if single >= 0:
        return single
    i = e.nfactor
    e.factors = <acb_ptr>_eng_grow(e.factors, i, &e.cfactor, sizeof(acb_struct))
    acb_init(e.factors + i)
    acb_set(e.factors + i, value)
    e.nfactor += 1
    return count_sum(e.nangular_values, i)


cdef inline acb_srcptr _eng_factor_at(EngData *e, int64_t f) noexcept nogil:
    return e.angular_values + f if f < e.nangular_values else e.factors + (f - e.nangular_values)


cdef int64_t _eng_pair(EngData *e, int64_t instance, const int64_t *digits, int64_t a, int64_t ci,
                       int64_t b, int64_t co, int64_t *v, uint8_t *leg_scratch) except? -3:
    cdef int64_t stride = e.maxitems + 1, single = -1, result = -2
    cdef int64_t n1 = _eng_channels(e, a, digits, ci, v, v + stride, v + 2 * stride)
    cdef int64_t n2 = _eng_channels(e, b, digits, co, v + 3 * stride, v + 4 * stride, v + 5 * stride)
    cdef acb_t value
    acb_init(value)
    if _eng_angular(e, instance, n1, v, v + stride, v + 2 * stride, n2, v + 3 * stride, v + 4 * stride,
                    v + 5 * stride, leg_scratch, value, &single):
        result = _eng_factor(e, value, single)
    acb_clear(value)
    return result


cdef int64_t _eng_node(EngData *e, int64_t rule, const int64_t *digits, int64_t *v, uint8_t *leg_scratch) except -1:
    cdef Names mask = _eng_rule_mask(e, rule), extra
    cdef int64_t rule_off = mask_offset(e.domsize, mask, digits)
    cdef int64_t node = e.node_map.get(rule, rule_off, 0, 0)
    cdef int64_t *d
    cdef EngNode *n
    cdef int64_t block = e.rule_block[rule], t, x, local, channel, smaster, row, m, target, tn, req, nin, nout, ci, co, factor
    cdef int64_t inverse, j, column, first, width, ins, outs, instance
    if node >= 0:
        return node
    d = _eng_ints(e.nfree)
    try:
        if e.rule_kind[rule]:
            for t in range(e.term_start[rule], e.term_start[rule + 1]):
                target, m = e.term_target[t], e.term_monomial[t]
                outs = e.block_start[block] + e.term_row[t]
                if not _eng_combos(e, outs, digits):
                    continue
                ins = e.block_start[e.rule_block[target]] + e.term_column[t]
                extra = names_difference(&e.names, names_union(&e.names, e.monomial_mask[m], _eng_rule_mask(e, target)), mask)
                for x in range(mask_size(e.domsize, extra)):
                    memcpy(d, digits, e.nfree * sizeof(int64_t))
                    mask_digits(e.domsize, extra, x, d)
                    if _eng_combos(e, ins, d) and (not e.monomial_leaf[m] or _eng_binding(e, m, d) >= 0):
                        _eng_node(e, target, d, v, leg_scratch)
        node = e.nnode
        e.nodes = <EngNode *>_eng_grow(e.nodes, node, &e.cnode, sizeof(EngNode))
        n = e.nodes + node
        memset(n, 0, sizeof(EngNode))
        e.nnode += 1
        n.rule = rule
        n.nlocal = e.block_start[block + 1] - e.block_start[block]
        n.slot_start = _eng_ints(n.nlocal)
        for local in range(n.nlocal):
            n.slot_start[local + 1] = count_sum(n.slot_start[local], _eng_combos(e, e.block_start[block] + local, digits))
        n.nslot = n.slot_start[n.nlocal]
        n.applications_start, n.entries_start = e.napplication, e.nentry
        if not e.rule_kind[rule]:
            n.master_row = _eng_ints(n.nslot)
            for local in range(n.nlocal):
                smaster = e.smaster_map.get(block, e.rule_pole[rule], local, 0)
                for channel in range(n.slot_start[local + 1] - n.slot_start[local]):
                    row = -1
                    if smaster >= 0:
                        row = e.master_map.get(smaster, mask_offset(e.domsize, _eng_master_mask(e, smaster), digits), channel, 0)
                    if row < 0:
                        raise ValueError(f"the master of block {block}, pole {e.rule_pole[rule]}, state {local} reached by the source is absent")
                    n.master_row[n.slot_start[local] + channel] = row
        else:
            for t in range(e.term_start[rule], e.term_start[rule + 1]):
                target, m = e.term_target[t], e.term_monomial[t]
                extra = names_difference(&e.names, names_union(&e.names, e.monomial_mask[m], _eng_rule_mask(e, target)), mask)
                outs = e.block_start[block] + e.term_row[t]
                ins = e.block_start[e.rule_block[target]] + e.term_column[t]
                nout = n.slot_start[e.term_row[t] + 1] - n.slot_start[e.term_row[t]]
                if not nout:
                    continue
                for x in range(mask_size(e.domsize, extra)):
                    memcpy(d, digits, e.nfree * sizeof(int64_t))
                    mask_digits(e.domsize, extra, x, d)
                    nin = _eng_combos(e, ins, d)
                    if not nin:
                        continue
                    instance = -1
                    if e.monomial_leaf[m]:
                        instance = _eng_binding(e, m, d)
                        if instance < 0:
                            continue
                    else:
                        width = e.state_start[ins + 1] - e.state_start[ins]
                        if (width != e.state_start[outs + 1] - e.state_start[outs] or
                                memcmp(e.state_fields + e.state_start[ins], e.state_fields + e.state_start[outs],
                                       width * sizeof(int64_t))):
                            raise ValueError("A leaf-free IBP term connects different field lists")
                    tn = _eng_node(e, target, d, v, leg_scratch)
                    n = e.nodes + node
                    req = -1
                    for co in range(nout):
                        for ci in range(co if instance < 0 else 0, co + 1 if instance < 0 else nin):
                            factor = -1 if instance < 0 else _eng_pair(e, instance, d, ins, ci, outs, co, v, leg_scratch)
                            if factor == -2:
                                continue
                            if req < 0:
                                req = _eng_request(e, e.term_root[t], e.term_perm[t], names_union(&e.names, mask, extra), d)
                            e.applications = <EngApp *>_eng_grow(e.applications, e.napplication, &e.capplication, sizeof(EngApp))
                            e.applications[e.napplication] = EngApp(n.slot_start[e.term_row[t]] + co, tn,
                                                                    e.nodes[tn].slot_start[e.term_column[t]] + ci, req, factor)
                            e.napplication += 1
            inverse = e.rule_inverse[rule]
            for j in range(e.entry_start[inverse], e.entry_start[inverse + 1]):
                row, column = e.entry_row[j], e.entry_column[j]
                first, width = n.slot_start[row], n.slot_start[row + 1] - n.slot_start[row]
                if not width:
                    continue
                req = _eng_request(e, e.entry_root[j], e.entry_perm[j], mask, digits)
                for channel in range(width):
                    e.entries = <EngEntry *>_eng_grow(e.entries, e.nentry, &e.centry, sizeof(EngEntry))
                    e.entries[e.nentry] = EngEntry(first + channel, n.slot_start[column] + channel, req)
                    e.nentry += 1
        e.nodes[node].applications_end, e.nodes[node].entries_end = e.napplication, e.nentry
        e.node_map.put(rule, rule_off, 0, 0, node)
        return node
    finally:
        free(d)


cdef void _eng_order_actions(EngData *e) noexcept nogil:
    cdef int64_t alpha, j
    cdef EngApp *ordered
    e.action_start = _eng_ints(e.nalpha)
    if e.nalpha <= 1 or not e.naction:
        e.action_start[e.nalpha] = e.naction
        return
    for j in range(e.naction):
        e.action_start[e.actions[j].out_slot + 1] += 1
    for alpha in range(e.nalpha):
        e.action_start[alpha + 1] += e.action_start[alpha]
    ordered = <EngApp *>xmalloc_array(e.naction, sizeof(EngApp))
    for j in range(e.naction):
        alpha = e.actions[j].out_slot
        ordered[e.action_start[alpha]] = e.actions[j]
        e.action_start[alpha] += 1
    for alpha in range(e.nalpha, 0, -1):
        e.action_start[alpha] = e.action_start[alpha - 1]
    e.action_start[0] = 0
    free(e.actions)
    e.actions, e.caction = ordered, e.naction


cdef struct _ActValPool:
    acb_ptr buf
    int64_t used, cap
    int64_t _pad[5]


cdef inline int64_t _act_pool_push(_ActValPool *pool, acb_srcptr val) noexcept nogil:
    cdef int64_t idx = pool.used
    if idx == pool.cap:
        pool.cap = count_product(2, pool.cap) if pool.cap else 64
        pool.buf = <acb_ptr>flint_realloc(pool.buf, array_bytes(pool.cap, sizeof(acb_struct)))
        for idx in range(pool.used, pool.cap):
            acb_init(pool.buf + idx)
        idx = pool.used
    acb_set(pool.buf + idx, val)
    pool.used = idx + 1
    return idx


cdef void _eng_scan_action_row(EngData *e, int64_t a, int64_t tid, int64_t *d, int64_t *v,
                               uint8_t *leg_scratch, _ActValPool *pool, vector[int64_t] *hits) noexcept nogil:
    cdef int64_t rule = e.action_rule[a], m = e.action_monomial[a]
    cdef Names mask = names_union(&e.names, e.monomial_mask[m], _eng_rule_mask(e, rule))
    cdef int64_t state = e.block_start[e.rule_block[rule]] + e.action_local[a]
    cdef int64_t stride = e.maxitems + 1, outfield = -1
    cdef int64_t x, j, instance, c, count, alpha, single, slot
    cdef vector[int64_t] local_hits
    cdef acb_t value
    acb_init(value)
    for x in range(mask_size(e.domsize, mask)):
        for j in range(e.nfree):
            d[j] = -1
        mask_digits(e.domsize, mask, x, d)
        instance = _eng_binding(e, m, d)
        if instance < 0:
            continue
        for c in range(_eng_combos(e, state, d)):
            count = _eng_channels(e, state, d, c, v, v + stride, v + 2 * stride)
            for alpha in range(e.nalpha):
                single = -1
                if not _eng_angular(e, instance, count, v, v + stride, v + 2 * stride, 1, &outfield,
                                    &e.mode_space, &alpha, leg_scratch, value, &single):
                    continue
                slot = -1 if single >= 0 else _act_pool_push(pool, value)
                local_hits.push_back(x)
                local_hits.push_back(c)
                local_hits.push_back(alpha)
                local_hits.push_back(single)
                local_hits.push_back(tid)
                local_hits.push_back(slot)
    acb_clear(value)
    hits.swap(local_hits)


cdef void _eng_build_instances(EngData *e, list masters, list master_shifts, int64_t threads) except *:
    cdef int64_t team = max(<int64_t>1, threads)
    cdef int64_t d_stride = round_up_64(e.nfree + 1, sizeof(int64_t))
    cdef int64_t v_stride = round_up_64(count_product(6, count_sum(e.maxitems, 1)), sizeof(int64_t))
    cdef int64_t leg_stride = round_up_64(count_product(2, count_sum(e.maxitems, 1)), 1)
    cdef int64_t *d_all = <int64_t *>xcalloc(count_product(team, d_stride), sizeof(int64_t))
    cdef int64_t *v_all = <int64_t *>xcalloc(count_product(team, v_stride), sizeof(int64_t))
    cdef uint8_t *leg_all = <uint8_t *>xcalloc(count_product(team, leg_stride), 1)
    cdef _ActValPool *pools = <_ActValPool *>xcalloc(team, sizeof(_ActValPool))
    cdef int64_t *d = d_all
    cdef int64_t *last_use = NULL
    cdef vector[vector[int64_t]] row_hits
    cdef FlatMap4 rows
    cdef Names mask, bmask
    cdef int64_t j, mu, combo, r, a, rule, m, x, prev_x, node, req, first, c, count, alpha, single
    cdef int64_t tid, slot_idx, factor, block, slot, row
    cdef size_t k, nhit
    cdef double started, acted
    cdef object item
    rows.init(1024)
    e.master_map.init(1024)
    e.smaster_map.init(1024)
    e.node_map.init(1024)
    e.request_map.init(65536)
    try:
        for j in range(e.nsmaster):
            e.smaster_map.put(e.smaster_block[j], e.smaster_pole[j], e.smaster_local[j], 0, j)
        for item in masters:
            if not isinstance(item, tuple) or len(item) != 3 + e.nfree:
                raise ValueError("masters: (symbolic master, combination, a digit per free multipole, master)")
            r = item[2 + e.nfree]
            if r < 0 or r > e.nmaster:
                raise ValueError("masters: a master index is an earlier instance's master or the next one")
            if r == e.nmaster:
                e.nmaster += 1
        if len(master_shifts) != e.nmaster:
            raise ValueError("master_shifts: one shift 1 - r_pole per deduplicated master")
        e.master_smaster = _eng_ints(e.nmaster)
        e.master_combo = _eng_ints(e.nmaster)
        e.master_digits = _eng_ints(count_product(e.nmaster, e.nfree))
        e.master_derow = _eng_ints(e.nmaster)
        e.derow_node = _eng_ints(e.nmaster)
        e.derow_slot = _eng_ints(e.nmaster)
        e.shift = acb_vec_alloc(e.nmaster + 1)
        for r in range(e.nmaster):
            decode_acb(e.shift + r, master_shifts[r])
        count = 0
        for item in masters:
            mu, combo, r = item[0], item[1], item[2 + e.nfree]
            for j in range(e.nfree):
                d[j] = item[2 + j]
            if r == count:
                e.master_smaster[r], e.master_combo[r] = mu, combo
                memcpy(e.master_digits + r * e.nfree, d, e.nfree * sizeof(int64_t))
                count += 1
            e.master_map.put(mu, mask_offset(e.domsize, _eng_master_mask(e, mu), d), combo, 0, r)
        for a in range(e.naction_rows):
            if not e.monomial_leaf[e.action_monomial[a]]:
                raise ValueError("An integrand monomial has no leaf")
        started = omp_get_wtime()
        row_hits.resize(<size_t>e.naction_rows)
        if e.naction_rows > 0:
            with nogil:
                for a in prange(e.naction_rows, schedule="dynamic", chunksize=1, num_threads=<int>team):
                    tid = threadid()
                    _eng_scan_action_row(e, a, tid, d_all + tid * d_stride, v_all + tid * v_stride,
                                         leg_all + tid * leg_stride, pools + tid, &row_hits[<size_t>a])
        for a in range(e.naction_rows):
            nhit = row_hits[<size_t>a].size()
            if not nhit:
                continue
            rule, m = e.action_rule[a], e.action_monomial[a]
            mask = names_union(&e.names, e.monomial_mask[m], _eng_rule_mask(e, rule))
            prev_x = -1
            req = -1
            node = -1
            first = 0
            for k in range(0, nhit, 6):
                x = row_hits[<size_t>a][k]
                c = row_hits[<size_t>a][k + 1]
                alpha = row_hits[<size_t>a][k + 2]
                single = row_hits[<size_t>a][k + 3]
                tid = row_hits[<size_t>a][k + 4]
                slot_idx = row_hits[<size_t>a][k + 5]
                if x != prev_x:
                    prev_x = x
                    for j in range(e.nfree):
                        d[j] = -1
                    mask_digits(e.domsize, mask, x, d)
                    req = _eng_request(e, e.action_root[a], 0, mask, d)
                    node = _eng_node(e, rule, d, v_all, leg_all)
                    first = e.nodes[node].slot_start[e.action_local[a]]
                factor = single if single >= 0 else _eng_factor(e, pools[tid].buf + slot_idx, -1)
                e.actions = <EngApp *>_eng_grow(e.actions, e.naction, &e.caction, sizeof(EngApp))
                e.actions[e.naction] = EngApp(alpha, node, first + c, req, factor)
                e.naction += 1
        _eng_order_actions(e)
        e.nsource, e.source_apps = e.nnode, e.napplication
        last_use = _eng_ints(e.nsource)
        e.source_release, e.release_next = _eng_ints(e.nsource), _eng_ints(e.nsource)
        for node in range(e.nsource):
            if e.nodes[node].master_row == NULL and e.nodes[node].nslot > e.max_source_nslot:
                e.max_source_nslot = e.nodes[node].nslot
            last_use[node] = node
            for j in range(e.nodes[node].applications_start, e.nodes[node].applications_end):
                last_use[e.applications[j].node] = node
        for j in range(e.naction):
            last_use[e.actions[j].node] = e.nsource
        for node in range(e.nsource):
            e.release_next[node] = e.source_release[last_use[node]]
            e.source_release[last_use[node]] = node + 1
        acted = omp_get_wtime()
        e.seconds_actions = acted - started
        for r in range(e.nmaster):
            mu = e.master_smaster[r]
            block = e.smaster_block[mu]
            if block < 0 or block >= e.nblock or e.r0_rule[block] < 0:
                raise ValueError(f"no rule of r^0 for block {block}, which has a master (Reduction.close)")
            bmask = e.block_mask[block]
            for j in range(e.nfree):
                d[j] = e.master_digits[r * e.nfree + j] if has_name(bmask, j) else -1
            node = _eng_node(e, e.r0_rule[block], d, v_all, leg_all)
            slot = e.nodes[node].slot_start[e.smaster_local[mu]] + e.master_combo[r]
            row = rows.get(node, slot, 0, 0)
            if row < 0:
                row = e.nderow
                e.nderow += 1
                rows.put(node, slot, 0, 0, row)
                e.derow_node[row], e.derow_slot[row] = node, slot
            e.master_derow[r] = row
        e.seconds_rows = omp_get_wtime() - acted
    finally:
        for tid in range(team):
            if pools[tid].buf != NULL:
                _acb_vec_clear(pools[tid].buf, pools[tid].cap)
        free(pools)
        free(leg_all)
        free(v_all)
        free(d_all)
        free(last_use)


cdef inline acb_srcptr _eng_value(EngData *e, int64_t req, int64_t point) noexcept nogil:
    cdef int64_t g
    if e.position[req] < 0:
        return e.stat + req * e.length
    g = e.req_perm[req]
    return e.dyns[g] + (point * e.ndyns[g] + e.position[req]) * e.length


cdef void _eng_static(EngData *e, int64_t threads) except *:
    cdef int64_t r, g, j, n, i
    cdef int64_t *start = _eng_ints(e.nevaluator)
    cdef int64_t *order = _eng_ints(e.nreq)
    cdef int64_t *roots = _eng_ints(e.nreq)
    cdef int64_t *bindings = _eng_ints(count_product(e.nreq, e.nfree))
    cdef int64_t *position = _eng_ints(e.nreq)
    cdef int64_t *places = _eng_ints(e.nreq)
    cdef int64_t width = count_sum(count_product(e.nreq, e.length), 1), size = 0
    cdef acb_ptr stat = acb_vec_alloc(width), values = NULL
    cdef Topology *topology = NULL
    cdef double started = omp_get_wtime()
    try:
        if e.nreq:
            topology = evaluator_topology(e.evaluators[0], e.nreq, e.req_root)
        for r in range(e.nreq):
            start[e.req_perm[r] + 1] += 1
        for g in range(e.nevaluator):
            start[g + 1] += start[g]
        for r in range(e.nreq):
            g = e.req_perm[r]
            order[start[g]] = r
            start[g] += 1
        for g in range(e.nevaluator - 1, -1, -1):
            start[g + 1] = start[g]
        start[0] = 0
        for g in range(e.nevaluator):
            n = start[g + 1] - start[g]
            if not n:
                continue
            for j in range(n):
                r = order[start[g] + j]
                roots[j] = e.req_root[r]
                memcpy(bindings + j * e.nfree, e.req_binding + r * e.nfree, e.nfree * sizeof(int64_t))
            size = count_sum(count_product(n, e.length), 1)
            values = acb_vec_alloc(size)
            e.plans[g] = evaluator_plan(e.evaluators[g], n, roots, bindings, values, threads, topology)
            e.ndyns[g] = evaluator_plan_dynamic(e.plans[g], position)
            for i in range(n):
                r = order[start[g] + i]
                places[r] = position[i]
                if position[i] < 0:
                    _acb_vec_swap(stat + r * e.length, values + i * e.length, e.length)
            _acb_vec_clear(values, size)
            values = NULL
        for g in range(e.nevaluator):
            e.ndyn += e.ndyns[g]
        e.position = places
        e.stat = stat
        places = NULL
        stat = NULL
        e.seconds_static = omp_get_wtime() - started
    except:
        for g in range(e.nevaluator):
            if e.plans[g] != NULL:
                evaluator_release(e.plans[g])
                e.plans[g] = NULL
                e.ndyns[g] = 0
        raise
    finally:
        if values != NULL:
            _acb_vec_clear(values, size)
        if stat != NULL:
            _acb_vec_clear(stat, width)
        if topology != NULL:
            evaluator_topology_free(topology)
        free(start)
        free(order)
        free(roots)
        free(bindings)
        free(position)
        free(places)


cdef inline int64_t _eng_static_factor(EngData *e, FlatMap4 *weights, int64_t req, int64_t factor) noexcept nogil:
    cdef int64_t i
    if factor < 0 or e.position[req] >= 0:
        return factor
    i = weights.get(req, factor, 0, 0)
    if i < 0:
        i = weights.count
        weights.put(req, factor, 0, 0, i)
    return -2 - i


cdef struct EngSourceSpan:
    EngApp *terms
    int64_t count


cdef int64_t _eng_mark_source_couplings(EngData *e, EngSourceSpan span) noexcept nogil:
    cdef FlatMap4 slots
    cdef EngApp *app
    cdef int64_t i, first, sums = 0
    if span.count < 2:
        return 0
    slots.init(16)
    for i in range(span.count):
        app = span.terms + i
        if e.position[app.request] >= 0:
            continue
        first = slots.get(app.out_slot, app.node, app.in_slot, 0)
        if first < 0:
            slots.put(app.out_slot, app.node, app.in_slot, 0, i)
        else:
            app.out_slot = ~first
            if span.terms[first].node >= 0:
                span.terms[first].node = ~span.terms[first].node
                sums += 1
    return sums


cdef void _eng_sum_source_couplings(EngData *e, EngSourceSpan span, int64_t first_sum) noexcept nogil:
    cdef EngApp *app
    cdef acb_ptr weight
    cdef acb_srcptr value, angular
    cdef int64_t i, l, index, factor
    for i in range(span.count):
        app = span.terms + i
        factor = app.factor
        if app.out_slot < 0:
            index = -2 - span.terms[~app.out_slot].factor
        elif app.node < 0:
            index = first_sum
            first_sum += 1
            app.node = ~app.node
            app.factor = -2 - index
        else:
            continue
        weight = e.source_weights + index * e.length
        value = e.stat + app.request * e.length
        if factor < 0:
            _acb_vec_add(weight, weight, value, e.length, e.prec)
        else:
            angular = _eng_factor_at(e, factor)
            for l in range(e.length):
                acb_addmul(weight + l, value + l, angular, e.prec)


cdef int64_t _eng_pack_source_couplings(EngApp *out, EngSourceSpan span) noexcept nogil:
    cdef int64_t i, kept = 0
    for i in range(span.count):
        if span.terms[i].out_slot >= 0:
            out[kept] = span.terms[i]
            kept += 1
    return kept


cdef void _eng_prepare_source_weights(EngData *e, int64_t threads) noexcept nogil:
    cdef FlatMap4 weights
    cdef Key4 key
    cdef int64_t n = count_sum(e.nsource, e.nalpha)
    cdef EngSourceSpan *spans = <EngSourceSpan *>xmalloc_array(n, sizeof(EngSourceSpan))
    cdef int64_t *sum_start = _eng_ints(n)
    cdef EngNode *node
    cdef EngApp *app
    cdef int64_t i, j, alpha, at, cap
    e.applications = <EngApp *>xrealloc_array(e.applications, max(e.source_apps, 1), sizeof(EngApp))
    e.actions = <EngApp *>xrealloc_array(e.actions, max(e.naction, 1), sizeof(EngApp))
    for i in range(e.nsource):
        node = e.nodes + i
        spans[i] = EngSourceSpan(e.applications + node.applications_start,
                                 node.applications_end - node.applications_start)
    for alpha in range(e.nalpha):
        spans[e.nsource + alpha] = EngSourceSpan(e.actions + e.action_start[alpha],
                                                 e.action_start[alpha + 1] - e.action_start[alpha])
    for i in prange(n, schedule="dynamic", num_threads=<int>threads):
        sum_start[i + 1] = _eng_mark_source_couplings(e, spans[i])

    weights.init(1024)
    for i in range(n):
        for j in range(spans[i].count):
            app = spans[i].terms + j
            if app.out_slot >= 0 and app.node >= 0:
                app.factor = _eng_static_factor(e, &weights, app.request, app.factor)
    sum_start[0] = weights.count
    for i in range(n):
        sum_start[i + 1] = count_sum(sum_start[i], sum_start[i + 1])
    e.source_weight_size = count_sum(count_product(sum_start[n], e.length), 1)
    e.source_weights = acb_vec_alloc(e.source_weight_size)
    cap = weights.capacity()
    for i in prange(cap, schedule="static", num_threads=<int>threads):
        if weights.slot_used(i):
            key = weights.slot_key(i)
            _acb_vec_scalar_mul(e.source_weights + weights.slot_val(i) * e.length,
                                e.stat + key.a * e.length, e.length,
                                _eng_factor_at(e, key.b), e.prec)
    weights.clear()
    for i in prange(n, schedule="dynamic", num_threads=<int>threads):
        if sum_start[i + 1] > sum_start[i]:
            _eng_sum_source_couplings(e, spans[i], sum_start[i])
    free(sum_start)

    at = 0
    for i in range(e.nsource):
        e.nodes[i].applications_start = at
        at += _eng_pack_source_couplings(e.applications + at, spans[i])
        e.nodes[i].applications_end = at
    for i in range(e.nsource, e.nnode):
        e.nodes[i].applications_start = 0
        e.nodes[i].applications_end = 0
    e.source_apps, e.napplication, e.capplication = at, at, max(at, 1)
    e.applications = <EngApp *>xrealloc_array(e.applications, e.capplication, sizeof(EngApp))
    at = 0
    for alpha in range(e.nalpha):
        e.action_start[alpha] = at
        at += _eng_pack_source_couplings(e.actions + at, spans[e.nsource + alpha])
    e.action_start[e.nalpha] = at
    e.naction, e.caction = at, max(at, 1)
    e.actions = <EngApp *>xrealloc_array(e.actions, e.caction, sizeof(EngApp))
    free(spans)


cdef inline acb_srcptr _eng_coefficient(EngData *e, int64_t req, int64_t factor, int64_t point,
                                        slong length, acb_ptr scratch) noexcept nogil:
    cdef acb_srcptr value
    if factor < -1:
        return e.source_weights + (-2 - factor) * e.length
    value = _eng_value(e, req, point)
    if factor == -1:
        return value
    _acb_vec_scalar_mul(scratch, value, length, _eng_factor_at(e, factor), e.prec)
    return scratch


cdef void _eng_release_source(EngData *e, int64_t consumer, acb_ptr *x, slong length) noexcept nogil:
    cdef int64_t cursor = e.source_release[consumer], dead
    while cursor:
        dead = cursor - 1
        _acb_vec_clear(x[dead], count_sum(count_product(e.nodes[dead].nslot, length), 1))
        cursor = e.release_next[dead]


cdef void _eng_source_item(EngData *e, int64_t point, acb_srcptr master, acb_ptr *x,
                           slong length, acb_ptr scratch, acb_ptr rhs_buf) noexcept nogil:
    cdef int64_t i, j, q, slots_len, size
    cdef EngNode *node
    cdef EngApp *app
    cdef EngEntry *entry
    cdef acb_ptr xi, own = scratch + length
    cdef acb_srcptr c
    for i in range(e.nsource):
        node = e.nodes + i
        slots_len = count_product(node.nslot, length)
        size = count_sum(slots_len, 1)
        xi = acb_vec_alloc(size)
        x[i] = xi
        if node.master_row != NULL:
            for q in range(node.nslot):
                _acb_vec_set(xi + q * length, master + node.master_row[q] * length, length)
        else:
            _acb_vec_zero(rhs_buf, slots_len)
            for j in range(node.applications_start, node.applications_end):
                app = e.applications + j
                c = _eng_coefficient(e, app.request, app.factor, point, length, own)
                jet_mul(scratch, c, length, x[app.node] + app.in_slot * length, length, length, e.prec)
                _acb_vec_sub(rhs_buf + app.out_slot * length, rhs_buf + app.out_slot * length, scratch, length, e.prec)
            for j in range(node.entries_start, node.entries_end):
                entry = e.entries + j
                jet_addmul(xi + entry.row * length, _eng_value(e, entry.request, point),
                           rhs_buf + entry.column * length, length, e.prec)
        _eng_release_source(e, i, x, length)


cdef void _eng_apply_rows(EngData *e, int64_t alpha, int64_t point, acb_ptr *x,
                          acb_ptr out, slong length, acb_ptr scratch) noexcept nogil:
    cdef int64_t j
    cdef EngApp *a
    cdef acb_srcptr c
    for j in range(e.action_start[alpha], e.action_start[alpha + 1]):
        a = e.actions + j
        c = _eng_coefficient(e, a.request, a.factor, point, length, scratch)
        jet_addmul(out, c, x[a.node] + a.in_slot * length, length, e.prec)


cdef void _eng_actions_items(EngData *e, int64_t nitems, const int64_t *points, acb_srcptr masters,
                             acb_ptr outputs, slong length, int64_t threads) noexcept nogil:
    cdef acb_ptr *x = <acb_ptr *>xcalloc(count_sum(count_product(e.nsource, nitems), 1), sizeof(acb_ptr))
    cdef int64_t t, unit, width = count_product(e.nmaster, length)
    cdef int64_t scratch_width = count_product(2, length)
    cdef int64_t scratch_count = count_product(scratch_width, threads)
    cdef int64_t rhs_stride = count_sum(count_product(e.max_source_nslot, length), 1)
    cdef int64_t rhs_count = count_product(rhs_stride, threads)
    cdef acb_ptr scratch = acb_vec_alloc(scratch_count)
    cdef acb_ptr rhs_all = acb_vec_alloc(rhs_count)
    for t in prange(nitems, schedule="static", num_threads=<int>threads):
        _eng_source_item(e, points[t], masters + t * width, x + t * e.nsource, length,
                         scratch + threadid() * scratch_width, rhs_all + threadid() * rhs_stride)
    for unit in prange(count_product(nitems, e.nalpha), schedule="dynamic", chunksize=1, num_threads=<int>threads):
        t = unit // e.nalpha
        _eng_apply_rows(e, unit % e.nalpha, points[t], x + t * e.nsource, outputs + unit * length,
                        length, scratch + threadid() * scratch_width)
    for t in range(nitems):
        _eng_release_source(e, e.nsource, x + t * e.nsource, length)
    free(x)
    _acb_vec_clear(rhs_all, rhs_count)
    _acb_vec_clear(scratch, scratch_count)


cdef object _eng_samples(EngData *e, int64_t count, const int64_t *points, acb_srcptr masters, slong length, int64_t threads):
    cdef int64_t width = count_product(e.nalpha, length)
    cdef int64_t size = count_sum(count_product(count, width), 1), b, a
    cdef acb_ptr values = acb_vec_alloc(size)
    try:
        _eng_actions_items(e, count, points, masters, values, length, threads)
        return [[encode_jet(values + b * width + (a + 1) * length - 1, 1)[0]
                 for a in range(e.nalpha)] for b in range(count)]
    finally:
        _acb_vec_clear(values, size)


cdef int _eng_cmp_keys(const int64_t *a, const int64_t *b, int n) noexcept nogil:
    cdef int i
    for i in range(n):
        if a[i] != b[i]:
            return (a[i] > b[i]) - (a[i] < b[i])
    return 0


cdef int _eng_cmp_two(const void *a, const void *b) noexcept nogil:
    return _eng_cmp_keys(<const int64_t *>a, <const int64_t *>b, 2)


cdef int _eng_cmp_four(const void *a, const void *b) noexcept nogil:
    return _eng_cmp_keys(<const int64_t *>a, <const int64_t *>b, 4)


cdef struct EngGraph:
    int64_t nnode, nmaster, csize, isize, maxheight, maxdegree
    slong length, prec
    int64_t *kind
    int64_t *nslot
    int64_t *original
    int64_t *height
    int64_t *degree
    int64_t *cstart
    int64_t *ctarget
    int64_t *cout
    int64_t *cin
    uint8_t *chas
    acb_ptr cval
    int64_t *istart
    int64_t *irow
    int64_t *icol
    acb_ptr ival


cdef int64_t _eng_local(EngNode *n, int64_t slot) noexcept nogil:
    cdef int64_t lo = 0, hi = n.nlocal - 1, mid
    while lo < hi:
        mid = hi - (hi - lo) // 2
        if n.slot_start[mid] <= slot:
            lo = mid
        else:
            hi = mid - 1
    return lo


cdef void _eng_graph_clear(EngGraph *g) noexcept nogil:
    free(g.kind)
    free(g.nslot)
    free(g.original)
    free(g.height)
    free(g.degree)
    free(g.cstart)
    free(g.ctarget)
    free(g.cout)
    free(g.cin)
    free(g.chas)
    if g.cval != NULL:
        _acb_vec_clear(g.cval, g.csize)
    free(g.istart)
    free(g.irow)
    free(g.icol)
    if g.ival != NULL:
        _acb_vec_clear(g.ival, g.isize)


cdef void _eng_graph(EngData *e, EngGraph *g, int64_t *gid) except *:
    cdef int64_t *stack = _eng_ints(e.nnode)
    cdef int64_t *keys = NULL
    cdef uint8_t *needed = <uint8_t *>xcalloc(e.nnode + 1, 1)
    cdef uint8_t *roots = <uint8_t *>xcalloc(e.nnode + 1, 1)
    cdef int64_t top = 0, r, n, j, t, i, rule, trule, k, nc = 0, ni = 0, cap_i = 0, cap_c = 0, maxkeys = 0
    cdef int64_t index, a, li, lo, h, degree, l
    cdef acb_ptr e0, e1, a0 = acb_vec_alloc(e.length)
    cdef acb_srcptr v
    cdef EngNode *node
    cdef EngNode *target
    cdef EngApp *app
    cdef EngEntry *entry
    cdef bint seed
    g.length, g.prec, g.nmaster = e.length, e.prec, e.nmaster
    try:
        for r in range(e.nderow):
            n = e.derow_node[r]
            roots[n] = 1
            if not needed[n]:
                needed[n] = 1
                stack[top] = n
                top += 1
        while top:
            top -= 1
            node = e.nodes + stack[top]
            for j in range(node.applications_start, node.applications_end):
                t = e.applications[j].node
                if not needed[t]:
                    needed[t] = 1
                    stack[top] = t
                    top += 1
        for i in range(e.nnode):
            gid[i] = -1
            if needed[i]:
                gid[i] = g.nnode
                g.nnode += 1
                node = e.nodes + i
                if e.rule_kind[node.rule]:
                    cap_c += node.applications_end - node.applications_start
                    cap_i += node.entries_end - node.entries_start
                    maxkeys = max(maxkeys, node.applications_end - node.applications_start, node.entries_end - node.entries_start)
        g.kind, g.nslot, g.original = _eng_ints(g.nnode), _eng_ints(g.nnode), _eng_ints(g.nnode)
        g.height, g.degree = _eng_ints(g.nnode), _eng_ints(g.nnode)
        g.cstart, g.istart = _eng_ints(g.nnode), _eng_ints(g.nnode)
        g.cout, g.cin, g.ctarget = _eng_ints(cap_c), _eng_ints(cap_c), _eng_ints(cap_c)
        g.irow, g.icol = _eng_ints(cap_i), _eng_ints(cap_i)
        g.chas = <uint8_t *>xcalloc(cap_c + 1, 1)
        g.csize = count_sum(count_product(count_product(2, g.length), cap_c), 1)
        g.isize = count_sum(count_product(g.length, cap_i), 1)
        g.cval, g.ival = acb_vec_alloc(g.csize), acb_vec_alloc(g.isize)
        keys = _eng_ints(count_product(4, maxkeys))
        for i in range(e.nnode):
            n = gid[i]
            if n < 0:
                continue
            node = e.nodes + i
            rule = node.rule
            g.original[n], g.nslot[n] = i, node.nslot
            g.cstart[n], g.istart[n] = nc, ni
            if e.rule_kind[rule] == 0:
                continue
            if e.rule_pole[rule] >= 0:
                g.kind[n] = 1
            elif e.rule_power[rule] == 0 and roots[i]:
                g.kind[n] = 2
            else:
                raise ValueError(f"a DE target reaches a rule of r^{e.rule_power[rule]} in block {e.rule_block[rule]}")
            k = node.applications_end - node.applications_start
            for a in range(k):
                index = node.applications_start + a
                app = e.applications + index
                keys[4 * a], keys[4 * a + 1], keys[4 * a + 2], keys[4 * a + 3] = app.out_slot, gid[app.node], app.in_slot, index
            qsort(keys, k, 4 * sizeof(int64_t), _eng_cmp_four)
            h, degree = 1, 0
            for a in range(k):
                app = e.applications + keys[4 * a + 3]
                t = gid[app.node]
                if t < 0 or t >= n:
                    raise ValueError("the instance graph is not ordered: a target after its rule")
                if nc == g.cstart[n] or g.cout[nc - 1] != app.out_slot or g.ctarget[nc - 1] != t or g.cin[nc - 1] != app.in_slot:
                    g.cout[nc], g.ctarget[nc], g.cin[nc] = app.out_slot, t, app.in_slot
                    nc += 1
                e0 = g.cval + (nc - 1) * 2 * g.length
                e1 = e0 + g.length
                if e.position[app.request] >= 0:
                    target = e.nodes + app.node
                    trule = target.rule
                    seed = (g.kind[n] == 1 and e.rule_block[trule] == e.rule_block[rule]
                            and e.rule_pole[trule] == e.rule_pole[rule] and e.rule_power[trule] == e.rule_power[rule] - 1
                            and app.factor == -1 and e.npoints != 0)
                    if seed:
                        lo, li = _eng_local(node, app.out_slot), _eng_local(target, app.in_slot)
                        seed = lo == li and app.out_slot - node.slot_start[lo] == app.in_slot - target.slot_start[li]
                    if not seed:
                        raise ValueError(f"a coefficient of a DE target depends on k outside its seed diagonal: rule {rule}, request {app.request}")
                    v = _eng_value(e, app.request, 0)
                    acb_add(a0, v, e.points, g.prec)
                    for l in range(1, g.length):
                        acb_set(a0 + l, v + l)
                    _acb_vec_add(e0, e0, a0, g.length, g.prec)
                    acb_sub_ui(e1, e1, 1, g.prec)
                    g.chas[nc - 1] |= 3
                else:
                    v = _eng_coefficient(e, app.request, app.factor, 0, g.length, a0)
                    _acb_vec_add(e0, e0, v, g.length, g.prec)
                    g.chas[nc - 1] |= 1
                h = max(h, g.height[t] + 1)
                degree = max(degree, g.degree[t] + (1 if g.chas[nc - 1] & 2 else 0))
            g.height[n], g.degree[n] = h, degree
            g.maxheight, g.maxdegree = max(g.maxheight, h), max(g.maxdegree, degree)
            if g.kind[n] == 1:
                k = node.entries_end - node.entries_start
                for a in range(k):
                    index = node.entries_start + a
                    keys[2 * a], keys[2 * a + 1] = e.entries[index].row, index
                qsort(keys, k, 2 * sizeof(int64_t), _eng_cmp_two)
                for a in range(k):
                    entry = e.entries + keys[2 * a + 1]
                    if e.position[entry.request] >= 0:
                        raise ValueError("A pivot inverse of a DE target depends on k")
                    g.irow[ni], g.icol[ni] = entry.row, entry.column
                    _acb_vec_set(g.ival + ni * g.length, e.stat + entry.request * g.length, g.length)
                    ni += 1
        g.cstart[g.nnode], g.istart[g.nnode] = nc, ni
        index = count_sum(count_product(count_product(2, g.length), nc), 1)
        for j in range(index, g.csize):
            acb_clear(g.cval + j)
        g.cval = <acb_ptr>flint_realloc(g.cval, array_bytes(index, sizeof(acb_struct)))
        g.csize = index
        index = count_sum(count_product(g.length, ni), 1)
        for j in range(index, g.isize):
            acb_clear(g.ival + j)
        g.ival = <acb_ptr>flint_realloc(g.ival, array_bytes(index, sizeof(acb_struct)))
        g.isize = index
    finally:
        free(needed)
        free(roots)
        free(stack)
        free(keys)
        _acb_vec_clear(a0, e.length)


cdef struct EngExpansion:
    int64_t nrow, n, nval
    int64_t *ptr
    int64_t *col
    int64_t *off
    int64_t *deg
    acb_ptr val


cdef struct EngBuilder:
    EngExpansion x
    int64_t cap, valcap


cdef struct EngAccumulator:
    slong length
    int64_t degree, columns, touched, size
    acb_ptr buf
    int64_t *deg
    int64_t *order


cdef void _eng_exp_clear(EngExpansion *x) noexcept nogil:
    free(x.ptr)
    free(x.col)
    free(x.off)
    free(x.deg)
    if x.val != NULL:
        _acb_vec_clear(x.val, x.nval)
    memset(x, 0, sizeof(EngExpansion))


cdef void _eng_builder(EngBuilder *b, int64_t nrow) noexcept nogil:
    memset(b, 0, sizeof(EngBuilder))
    b.x.ptr = _eng_ints(nrow)


cdef acb_ptr _eng_append_col(EngBuilder *b, int64_t col, int64_t degree, slong length) noexcept nogil:
    cdef int64_t need = count_sum(b.x.nval, count_product(degree + 1, length))
    cdef int64_t j, newcap
    cdef acb_ptr dst
    if b.x.n == b.cap:
        b.cap = count_product(2, b.cap) if b.cap else 64
        b.x.col = <int64_t *>xrealloc_array(b.x.col, b.cap, sizeof(int64_t))
        b.x.off = <int64_t *>xrealloc_array(b.x.off, b.cap, sizeof(int64_t))
        b.x.deg = <int64_t *>xrealloc_array(b.x.deg, b.cap, sizeof(int64_t))
    if need > b.valcap:
        newcap = count_product(2, b.valcap) if b.valcap else 256
        while newcap < need:
            newcap = count_product(2, newcap)
        b.x.val = <acb_ptr>flint_realloc(b.x.val, array_bytes(newcap, sizeof(acb_struct)))
        for j in range(b.valcap, newcap):
            acb_init(b.x.val + j)
        b.valcap = newcap
    j = b.x.n
    b.x.col[j], b.x.off[j], b.x.deg[j] = col, b.x.nval, degree
    dst = b.x.val + b.x.nval
    b.x.nval, b.x.n = need, j + 1
    return dst


cdef EngExpansion _eng_finish(EngBuilder *b) noexcept nogil:
    cdef int64_t j
    for j in range(b.x.nval, b.valcap):
        acb_clear(b.x.val + j)
    if b.x.nval:
        b.x.val = <acb_ptr>flint_realloc(b.x.val, array_bytes(b.x.nval, sizeof(acb_struct)))
    else:
        flint_free(b.x.val)
        b.x.val = NULL
    if b.x.n:
        b.x.col = <int64_t *>xrealloc_array(b.x.col, b.x.n, sizeof(int64_t))
        b.x.off = <int64_t *>xrealloc_array(b.x.off, b.x.n, sizeof(int64_t))
        b.x.deg = <int64_t *>xrealloc_array(b.x.deg, b.x.n, sizeof(int64_t))
    return b.x


cdef void _eng_acc_init(EngAccumulator *s, EngGraph *g) noexcept nogil:
    cdef int64_t i
    s.columns, s.degree, s.length = g.nmaster, g.maxdegree, g.length
    s.size = count_sum(count_product(count_product(s.columns, s.degree + 1), s.length), 1)
    s.buf = acb_vec_alloc(s.size)
    s.deg, s.order = _eng_ints(s.columns), _eng_ints(s.columns)
    for i in range(s.columns):
        s.deg[i] = -1


cdef void _eng_acc_clear(EngAccumulator *s) noexcept nogil:
    _acb_vec_clear(s.buf, s.size)
    free(s.deg)
    free(s.order)


cdef void _eng_acc_add(EngAccumulator *s, int64_t col, uint8_t has, acb_srcptr e0, acb_srcptr e1,
                       acb_srcptr x, int64_t degree, slong prec) noexcept nogil:
    cdef slong length = s.length
    cdef int64_t q
    cdef acb_ptr base = s.buf + col * (s.degree + 1) * length
    if s.deg[col] < 0:
        s.order[s.touched] = col
        s.touched += 1
    s.deg[col] = max(s.deg[col], degree + (1 if has & 2 else 0))
    if x == NULL:
        if has & 1:
            _acb_vec_add(base, base, e0, length, prec)
        if has & 2:
            _acb_vec_add(base + length, base + length, e1, length, prec)
        return
    for q in range(degree + 1):
        if has & 1:
            jet_addmul(base + q * length, e0, x + q * length, length, prec)
        if has & 2:
            jet_addmul(base + (q + 1) * length, e1, x + q * length, length, prec)


cdef void _eng_gather(EngAccumulator *s, EngBuilder *b, bint negate) noexcept nogil:
    cdef int64_t i, col, degree, j
    cdef acb_ptr out, v
    qsort(s.order, s.touched, sizeof(int64_t), int64_row_order)
    for i in range(s.touched):
        col = s.order[i]
        degree = s.deg[col]
        v = s.buf + col * (s.degree + 1) * s.length
        out = _eng_append_col(b, col, degree, s.length)
        for j in range((degree + 1) * s.length):
            acb_swap(out + j, v + j)
            if negate:
                acb_neg(out + j, out + j)
        s.deg[col] = -1
    s.touched = 0
    b.x.nrow += 1
    b.x.ptr[b.x.nrow] = b.x.n


cdef EngExpansion _eng_compose_node(EngData *e, EngGraph *g, int64_t n, EngExpansion *all_x, EngAccumulator *s) noexcept nogil:
    cdef EngBuilder rows
    cdef EngExpansion rhs
    cdef EngExpansion *x
    cdef int64_t c = g.cstart[n], out, target, slot, j, i, k
    cdef acb_srcptr e0, e1
    _eng_builder(&rows, g.nslot[n])
    for out in range(g.nslot[n]):
        while c < g.cstart[n + 1] and g.cout[c] == out:
            target, slot = g.ctarget[c], g.cin[c]
            e0 = g.cval + 2 * g.length * c
            e1 = e0 + g.length
            if g.kind[target] == 0:
                _eng_acc_add(s, e.nodes[g.original[target]].master_row[slot], g.chas[c], e0, e1, NULL, 0, g.prec)
            else:
                x = all_x + target
                for j in range(x.ptr[slot], x.ptr[slot + 1]):
                    _eng_acc_add(s, x.col[j], g.chas[c], e0, e1, x.val + x.off[j], x.deg[j], g.prec)
            c += 1
        _eng_gather(s, &rows, False)
    rhs = _eng_finish(&rows)
    if g.kind[n] == 2:
        return rhs
    _eng_builder(&rows, g.nslot[n])
    i = g.istart[n]
    for out in range(g.nslot[n]):
        while i < g.istart[n + 1] and g.irow[i] == out:
            j = g.icol[i]
            for k in range(rhs.ptr[j], rhs.ptr[j + 1]):
                _eng_acc_add(s, rhs.col[k], 1, g.ival + g.length * i, NULL, rhs.val + rhs.off[k], rhs.deg[k], g.prec)
            i += 1
        _eng_gather(s, &rows, True)
    _eng_exp_clear(&rhs)
    return _eng_finish(&rows)


cdef EngExpansion *_eng_compose(EngData *e, EngGraph *g, int64_t threads) noexcept nogil:
    cdef EngExpansion *xs = <EngExpansion *>xcalloc(g.nnode + 1, sizeof(EngExpansion))
    cdef EngAccumulator *acc = <EngAccumulator *>xcalloc(threads, sizeof(EngAccumulator))
    cdef int64_t *order = _eng_ints(g.nnode)
    cdef int64_t *starts = _eng_ints(g.maxheight + 2)
    cdef int64_t *last = _eng_ints(g.nnode)
    cdef int64_t *dead = _eng_ints(g.maxheight + 1)
    cdef int64_t *next_dead = _eng_ints(g.nnode)
    cdef int64_t i, n, j, t, h
    for n in range(g.nnode):
        starts[g.height[n] + 2] += 1
        for j in range(g.cstart[n], g.cstart[n + 1]):
            t = g.ctarget[j]
            last[t] = max(last[t], g.height[n])
    for h in range(g.maxheight + 1):
        starts[h + 2] += starts[h + 1]
    for n in range(g.nnode):
        h = g.height[n]
        order[starts[h + 1]] = n
        starts[h + 1] += 1
        if g.kind[n] == 1:
            next_dead[n] = dead[last[n]]
            dead[last[n]] = n + 1
    for t in range(threads):
        _eng_acc_init(acc + t, g)
    for h in range(1, g.maxheight + 1):
        for i in prange(starts[h], starts[h + 1], schedule="dynamic", chunksize=1, num_threads=<int>threads):
            n = order[i]
            xs[n] = _eng_compose_node(e, g, n, xs, acc + threadid())
        j = dead[h]
        while j:
            n = j - 1
            _eng_exp_clear(xs + n)
            j = next_dead[n]
    for t in range(threads):
        _eng_acc_clear(acc + t)
    free(acc)
    free(order)
    free(starts)
    free(last)
    free(dead)
    free(next_dead)
    return xs


cdef inline void _eng_round_mid(acb_ptr dst, acb_srcptr src, slong prec) noexcept nogil:
    acb_set_round(dst, src, prec)
    acb_get_mid(dst, dst)


cdef inline int64_t _eng_mag_log2(const mag_t m) noexcept nogil:
    cdef arf_t a
    cdef fmpz_t man, exp
    cdef int64_t bits
    if mag_is_zero(m):
        return -1000000000
    if mag_is_inf(m):
        return 1000000000
    arf_init(a)
    fmpz_init(man)
    fmpz_init(exp)
    arf_set_mag(a, m)
    arf_get_fmpz_2exp(man, exp, a)
    bits = (fmpz_get_si(exp) if fmpz_fits_si(exp) else 0) + <int64_t>fmpz_bits(man) - 1
    arf_clear(a)
    fmpz_clear(man)
    fmpz_clear(exp)
    return bits


cdef void _eng_factor_accuracy(EngData *e, double *vval_digits, double *sw_digits) noexcept nogil:
    cdef mag_t g_scale, r_mid, r_rad, val, rad
    cdef acb_t mid_val
    cdef int64_t r, j, lo, hi, level, g_bits, rad_bits, min_bits = 1000000000, acc_bits
    cdef bint nonfinite = False
    mag_init(g_scale)
    mag_init(r_mid)
    mag_init(r_rad)
    mag_init(val)
    mag_init(rad)
    acb_init(mid_val)
    for j in range(e.nvterm):
        if not acb_is_finite(e.vval + j):
            nonfinite = True
            break
        acb_get_mid(mid_val, e.vval + j)
        acb_get_mag(val, mid_val)
        mag_max(g_scale, g_scale, val)
    if nonfinite:
        vval_digits[0] = 0.0
    elif mag_is_zero(g_scale):
        vval_digits[0] = <double>e.prec * 0.3010299956639812
    else:
        g_bits = _eng_mag_log2(g_scale)
        for r in range(e.nvrow):
            for level in range(2):
                lo = e.vptr[r] if level == 0 else e.vsplit[r]
                hi = e.vsplit[r] if level == 0 else e.vptr[r + 1]
                if lo >= hi:
                    continue
                mag_zero(r_mid)
                mag_zero(r_rad)
                for j in range(lo, hi):
                    acb_get_mid(mid_val, e.vval + j)
                    acb_get_mag(val, mid_val)
                    mag_hypot(rad, arb_radref(acb_realref(e.vval + j)), arb_radref(acb_imagref(e.vval + j)))
                    mag_max(r_mid, r_mid, val)
                    mag_max(r_rad, r_rad, rad)
                if mag_is_zero(r_rad):
                    continue
                rad_bits = _eng_mag_log2(r_rad)
                acc_bits = (_eng_mag_log2(r_mid) if mag_cmp(r_mid, r_rad) > 0 else g_bits) - rad_bits
                if acc_bits < min_bits:
                    min_bits = acc_bits
        if min_bits == 1000000000:
            vval_digits[0] = <double>e.prec * 0.3010299956639812
        else:
            vval_digits[0] = <double>min_bits * 0.3010299956639812
    nonfinite = False
    mag_zero(g_scale)
    mag_zero(r_rad)
    if e.source_weights != NULL:
        for j in range(e.source_weight_size):
            if not acb_is_finite(e.source_weights + j):
                nonfinite = True
                break
            acb_get_mid(mid_val, e.source_weights + j)
            acb_get_mag(val, mid_val)
            mag_hypot(rad, arb_radref(acb_realref(e.source_weights + j)), arb_radref(acb_imagref(e.source_weights + j)))
            mag_max(g_scale, g_scale, val)
            mag_max(r_rad, r_rad, rad)
    if nonfinite:
        sw_digits[0] = 0.0
    elif mag_is_zero(r_rad) or mag_is_zero(g_scale):
        sw_digits[0] = <double>e.prec * 0.3010299956639812
    else:
        sw_digits[0] = <double>(_eng_mag_log2(g_scale) - _eng_mag_log2(r_rad)) * 0.3010299956639812
    acb_clear(mid_val)
    mag_clear(g_scale)
    mag_clear(r_mid)
    mag_clear(r_rad)
    mag_clear(val)
    mag_clear(rad)


cdef mag_struct *_eng_mags(int64_t n) noexcept nogil:
    cdef int64_t j
    cdef mag_struct *v = <mag_struct *>xmalloc_array(n + 1, sizeof(mag_struct))
    for j in range(n):
        mag_init(v + j)
    return v


cdef void _eng_free_mags(mag_struct *v, int64_t n) noexcept nogil:
    cdef int64_t j
    if v != NULL:
        for j in range(n):
            mag_clear(v + j)
        free(v)


cdef void _eng_free_factors(EngData *e) noexcept nogil:
    free(e.inst_block)
    free(e.inst_start)
    free(e.vrow_master)
    free(e.vptr)
    free(e.vsplit)
    free(e.vcol)
    free(e.vpow)
    if e.vval != NULL:
        _acb_vec_clear(e.vval, e.nvterm + 1)
    e.inst_block = NULL
    e.inst_start = NULL
    e.vrow_master = NULL
    e.vptr = NULL
    e.vsplit = NULL
    e.vcol = NULL
    e.vpow = NULL
    e.vval = NULL
    e.ninst, e.nvrow, e.nvterm, e.pV = 0, 0, 0, 0


cdef void _eng_build_factors(EngData *e, int64_t threads) except *:
    cdef EngGraph g
    cdef FlatMap4 index
    cdef EngNode *node
    cdef EngExpansion *xs = NULL
    cdef EngExpansion *v
    cdef acb_srcptr value
    cdef int64_t *gid = _eng_ints(e.nnode)
    cdef int64_t *inode = _eng_ints(e.nderow)
    cdef int64_t *combo = _eng_ints(e.nderow)
    cdef int64_t *row_inst = _eng_ints(e.nderow)
    cdef int64_t *row_k = _eng_ints(e.nderow)
    cdef int64_t r, n, b, i, channels, channel, state, slot, j, p, l, at, count
    memset(&g, 0, sizeof(EngGraph))
    index.init(1024)
    try:
        if e.length > 2:
            raise ValueError("The factored transport supports at most two jet levels")
        _eng_graph(e, &g, gid)
        xs = _eng_compose(e, &g, max(threads, 1))
        e.inst_block = _eng_ints(e.nderow)
        for r in range(e.nderow):
            n = e.derow_node[r]
            node = e.nodes + n
            b = e.rule_block[node.rule]
            if b < 0 or b >= e.nblock or e.pattern_nu[b] == NULL or e.pattern_count[b] != node.nlocal or node.nslot % node.nlocal:
                raise ValueError(f"block {b}: no patterns, or states with different channel counts")
            channels = node.nslot // node.nlocal
            channel = e.derow_slot[r] % channels
            i = index.get(n, channel, 0, 0)
            if i < 0:
                i = e.ninst
                e.ninst += 1
                inode[i], combo[i], e.inst_block[i] = n, channel, b
                index.put(n, channel, 0, 0, i)
            row_inst[r], row_k[r] = i, e.derow_slot[r] // channels
        e.inst_start = _eng_ints(e.ninst)
        for i in range(e.ninst):
            b = e.inst_block[i]
            e.inst_start[i + 1] = count_sum(e.inst_start[i], e.pattern_count[b])
        e.nvrow = e.inst_start[e.ninst]
        e.vptr, e.vsplit = _eng_ints(e.nvrow), _eng_ints(e.nvrow)
        for i in range(e.ninst):
            node = e.nodes + inode[i]
            v = xs + gid[inode[i]]
            channels = node.nslot // node.nlocal
            for state in range(node.nlocal):
                slot = state * channels + combo[i]
                count = 0
                for j in range(v.ptr[slot], v.ptr[slot + 1]):
                    for p in range(v.deg[j] + 1):
                        for l in range(e.length):
                            if not acb_is_zero(v.val + v.off[j] + p * e.length + l):
                                count += 1
                r = e.inst_start[i] + state
                e.vptr[r + 1] = count_sum(e.vptr[r], count)
        e.nvterm = e.vptr[e.nvrow]
        e.vcol, e.vpow = _eng_ints(e.nvterm), _eng_ints(e.nvterm)
        e.vval = acb_vec_alloc(e.nvterm + 1)
        for i in range(e.ninst):
            node = e.nodes + inode[i]
            v = xs + gid[inode[i]]
            channels = node.nslot // node.nlocal
            for state in range(node.nlocal):
                slot = state * channels + combo[i]
                r = e.inst_start[i] + state
                at = e.vptr[r]
                for l in range(e.length):
                    if l == 1:
                        e.vsplit[r] = at
                    for j in range(v.ptr[slot], v.ptr[slot + 1]):
                        for p in range(v.deg[j] + 1):
                            value = v.val + v.off[j] + p * e.length + l
                            if not acb_is_zero(value):
                                e.vcol[at], e.vpow[at] = v.col[j], p
                                acb_set(e.vval + at, value)
                                e.pV = max(e.pV, p)
                                at += 1
                if e.length == 1:
                    e.vsplit[r] = at
        e.vrow_master = _eng_ints(e.nmaster)
        for i in range(e.nmaster):
            r = e.master_derow[i]
            e.vrow_master[i] = e.inst_start[row_inst[r]] + row_k[r]
    except:
        _eng_free_factors(e)
        raise
    finally:
        if xs != NULL:
            for i in range(g.nnode):
                _eng_exp_clear(xs + i)
            free(xs)
        _eng_graph_clear(&g)
        free(gid)
        free(inode)
        free(combo)
        free(row_inst)
        free(row_k)


cdef struct EngResolvent:
    int64_t n
    acb_ptr rows
    acb_ptr weights
    acb_ptr poles
    acb_ptr column
    acb_ptr circle_columns
    int64_t circle_size


cdef struct EngTaylor:
    int64_t count, nv, columns, order_cap, min_order, forcing_degree, zsize, nblocks, nz, npiece, gwidth, team, mstride, nvterm
    slong tprec
    int64_t *blocks
    EngResolvent *rc
    int64_t *pmax
    int64_t *zlist
    int64_t *vidx
    int64_t *piece_start
    int64_t *piece_row
    int64_t *piece_order
    acb_ptr vval
    acb_ptr shift
    acb_ptr powers[2]
    acb_ptr partial
    acb_ptr u
    acb_ptr a
    acb_ptr gather
    mag_struct *acc
    mag_struct *term_max
    mag_struct *limits
    mag_struct *state_norms
    mag_struct *last_term
    mag_t max_rel_err
    int64_t *small_terms


cdef void _eng_resolvent_rows(EngResolvent *out, acb_srcptr column, int64_t n, slong prec) noexcept nogil:
    cdef int64_t k, j, mask
    cdef acb_ptr entry
    cdef acb_srcptr g
    for k in range(n):
        for j in range(n):
            g = column + ((n - 1) ^ k ^ j)
            entry = out.rows + k * n + j
            mask = k & ~j
            if mask:
                acb_mul(entry, g, out.weights + mask, prec)
            else:
                acb_set(entry, g)
            acb_get_mid(entry, entry)


cdef int _eng_resolvent(EngData *e, int64_t b, EngResolvent *out, acb_srcptr center,
                        int64_t circle_slot, bint second_turn, slong prec) noexcept nogil:
    cdef int64_t n = out.n, i, j, k, start, width, bit, remaining
    cdef acb_ptr column = out.circle_columns + circle_slot * n if circle_slot >= 0 else out.column
    cdef acb_t diagonal
    if not second_turn:
        acb_init(diagonal)
        for k in range(n - 1, -1, -1):
            acb_sub(diagonal, out.poles + k, center, prec)
            acb_inv(diagonal, diagonal, prec)
            if not acb_is_finite(diagonal):
                acb_clear(diagonal)
                return 0
            remaining = (n - 1) ^ k
            if remaining:
                bit = remaining & -remaining
                acb_set(column + k, column + (k | bit))
                remaining ^= bit
                while remaining:
                    bit = remaining & -remaining
                    acb_add(column + k, column + k, column + (k | bit), prec)
                    remaining ^= bit
                acb_mul(column + k, column + k, diagonal, prec)
                acb_neg(column + k, column + k)
            else:
                acb_set(column + k, diagonal)
        acb_clear(diagonal)
        width = 1
        for i in range(e.pattern_bits[b]):
            start = 0
            while start < n:
                for j in range(start, start + width):
                    acb_addmul(column + j + width, column + j, e.pattern_nu[b] + i, prec)
                start += 2 * width
            width *= 2
    _eng_resolvent_rows(out, column, n, prec)
    return 1


cdef int _eng_center(EngData *e, EngTaylor *t, acb_srcptr center,
                     int64_t circle_slot, bint second_turn) noexcept nogil:
    cdef int64_t i, b
    cdef int failed = 0
    for i in prange(t.nblocks, schedule="dynamic", chunksize=1, num_threads=<int>t.team):
        b = t.blocks[i]
        failed += 1 - _eng_resolvent(e, b, t.rc + b, center, circle_slot, second_turn, t.tprec)
    return failed


cdef int64_t _eng_forcing(EngData *e, acb_ptr polynomial, acb_srcptr residue, int64_t threads) noexcept nogil:
    cdef int64_t r, j, c, p, stride = e.pV + 2
    for r in prange(e.nvrow, schedule="dynamic", chunksize=8, num_threads=<int>threads):
        for j in range(e.vsplit[r], e.vptr[r + 1]):
            c, p = e.vcol[j], e.vpow[j]
            acb_addmul(polynomial + r * stride + p, e.vval + j, residue + 2 * c, e.prec)
            acb_addmul(polynomial + r * stride + p + 1, e.vval + j, residue + 2 * c + 1, e.prec)
    for p in range(stride - 1, -1, -1):
        for r in range(e.nvrow):
            if not acb_is_zero(polynomial + r * stride + p):
                return p
    return -1


cdef void _eng_shift_poly(acb_ptr dest, acb_srcptr poly, int64_t count, int64_t top, acb_srcptr center, slong prec) noexcept nogil:
    cdef acb_ptr buffer = acb_vec_alloc(top + 1)
    cdef int64_t i, n, k
    for i in range(count):
        _acb_vec_set(buffer, poly + i * (top + 1), top + 1)
        for n in range(top):
            for k in range(top - 1, n - 1, -1):
                acb_addmul(buffer + k, buffer + k + 1, center, prec)
        for n in range(top + 1):
            acb_set(dest + n * count + i, buffer + n)
    _acb_vec_clear(buffer, top + 1)


cdef void _eng_taylor_init(EngData *e, EngTaylor *t, int64_t columns, int64_t order_cap,
                           slong tprec, int64_t threads) noexcept nogil:
    cdef int64_t r, j, i, b, k, size, work, longest = 0, rows, remaining, bit, phase
    cdef int64_t *items
    cdef uint8_t *used = <uint8_t *>xcalloc(e.nblock + 1, 1)
    t.count, t.nv, t.columns, t.nvterm, t.tprec = e.nmaster, e.nvrow, columns, e.nvterm, tprec
    t.min_order = max(6, t.forcing_degree + 1)
    t.zsize = count_product(e.pV + 1, t.count)
    t.pmax, t.zlist = _eng_ints(t.count), _eng_ints(t.count)
    t.vidx = _eng_ints(e.nvterm)
    t.vval = acb_vec_alloc(e.nvterm + 1)
    t.shift = acb_vec_alloc(t.count + 1)
    for i in range(t.count):
        _eng_round_mid(t.shift + i, e.shift + i, tprec)
    t.piece_start = _eng_ints(t.nv)
    for r in range(t.nv):
        rows = e.vsplit[r] - e.vptr[r]
        longest = max(longest, rows)
        t.piece_start[r] = t.npiece
        t.npiece = count_sum(t.npiece, 1 + (rows - 1) // 512 if rows else 1)
        for j in range(e.vptr[r], e.vsplit[r]):
            i = e.vcol[j]
            t.pmax[i] = max(t.pmax[i], e.vpow[j])
            t.vidx[j] = e.vpow[j] * t.count + i
            _eng_round_mid(t.vval + j, e.vval + j, tprec)
    t.piece_start[t.nv] = t.npiece
    t.piece_row, t.piece_order = _eng_ints(t.npiece), _eng_ints(t.npiece)
    items = _eng_ints(count_product(t.npiece, 2))
    for r in range(t.nv):
        for k in range(t.piece_start[r], t.piece_start[r + 1]):
            remaining = e.vsplit[r] - e.vptr[r] - (k - t.piece_start[r]) * 512
            t.piece_row[k] = r
            items[2 * k], items[2 * k + 1] = -min(remaining, 512), k
    qsort(items, t.npiece, 2 * sizeof(int64_t), _eng_cmp_two)
    for k in range(t.npiece):
        t.piece_order[k] = items[2 * k + 1]
    free(items)
    for i in range(t.count):
        if t.pmax[i]:
            t.zlist[t.nz] = i
            t.nz += 1
            t.min_order = max(t.min_order, t.pmax[i] + 1)
    t.order_cap = max(order_cap, t.min_order)
    t.blocks = _eng_ints(e.nblock)
    t.rc = <EngResolvent *>xcalloc(e.nblock + 1, sizeof(EngResolvent))
    work = count_sum(e.nvterm, t.zsize)
    for i in range(e.ninst):
        b = e.inst_block[i]
        k = e.pattern_count[b]
        size = count_product(k, k)
        work = count_sum(work, size)
        if not used[b]:
            used[b] = 1
            t.blocks[t.nblocks] = b
            t.nblocks += 1
            t.rc[b].n = k
            t.rc[b].rows = acb_vec_alloc(size + 1)
            t.rc[b].circle_size = count_product(e.npoints - 1, k)
            t.rc[b].circle_columns = acb_vec_alloc(t.rc[b].circle_size + 1)
            t.rc[b].weights = acb_vec_alloc(k)
            t.rc[b].poles = acb_vec_alloc(k)
            t.rc[b].column = acb_vec_alloc(k)
            acb_one(t.rc[b].weights)
            bit = 1
            for r in range(e.pattern_bits[b]):
                for j in range(bit):
                    acb_sub(t.rc[b].poles + bit + j, t.rc[b].poles + j, e.pattern_nu[b] + r, e.prec)
                    acb_add(t.rc[b].poles + j, t.rc[b].poles + j, e.pattern_nu[b] + r, e.prec)
                acb_sqr(t.rc[b].weights + bit, e.pattern_nu[b] + r, e.prec)
                for j in range(1, bit):
                    acb_mul(t.rc[b].weights + bit + j, t.rc[b].weights + bit, t.rc[b].weights + j, e.prec)
                bit *= 2
            for j in range(k):
                _eng_round_mid(t.rc[b].poles + j, t.rc[b].poles + j, tprec)
                _eng_round_mid(t.rc[b].weights + j, t.rc[b].weights + j, tprec)
    free(used)
    if t.nblocks > 1:
        items = _eng_ints(count_product(t.nblocks, 2))
        for i in range(t.nblocks):
            b = t.blocks[i]
            items[2 * i], items[2 * i + 1] = -e.pattern_count[b], b
        qsort(items, t.nblocks, 2 * sizeof(int64_t), _eng_cmp_two)
        for i in range(t.nblocks):
            t.blocks[i] = items[2 * i + 1]
        free(items)
    t.team = min(threads, 1 + work // 1000)
    t.gwidth = min(longest, 512) + 1
    t.mstride = round_up_64(columns, sizeof(mag_struct))
    t.gather = <acb_ptr>flint_malloc(array_bytes(count_product(t.team, t.gwidth) + 1, sizeof(acb_struct)))
    t.acc = _eng_mags(count_product(t.team, 4))
    t.term_max = _eng_mags(count_product(t.team, t.mstride))
    t.limits = _eng_mags(columns)
    t.state_norms = _eng_mags(columns)
    t.last_term = _eng_mags(columns)
    mag_init(t.max_rel_err)
    t.small_terms = _eng_ints(columns)
    for phase in range(2):
        t.powers[phase] = acb_vec_alloc(count_product(columns, t.zsize) + 1)
    t.partial = acb_vec_alloc(count_product(columns, t.npiece) + 1)
    t.u = acb_vec_alloc(count_product(columns, t.nv) + 1)
    t.a = acb_vec_alloc(count_product(columns, t.nv) + 1)


cdef void _eng_taylor_free(EngTaylor *t) noexcept nogil:
    cdef int64_t i, b, phase, n
    for i in range(t.nblocks):
        b = t.blocks[i]
        n = t.rc[b].n
        _acb_vec_clear(t.rc[b].circle_columns, t.rc[b].circle_size + 1)
        _acb_vec_clear(t.rc[b].weights, n)
        _acb_vec_clear(t.rc[b].poles, n)
        _acb_vec_clear(t.rc[b].column, n)
        _acb_vec_clear(t.rc[b].rows, count_product(n, n) + 1)
    free(t.rc)
    free(t.blocks)
    free(t.pmax)
    free(t.zlist)
    free(t.vidx)
    free(t.piece_start)
    free(t.piece_row)
    free(t.piece_order)
    if t.vval != NULL:
        _acb_vec_clear(t.vval, t.nvterm + 1)
    if t.shift != NULL:
        _acb_vec_clear(t.shift, t.count + 1)
    flint_free(t.gather)
    _eng_free_mags(t.acc, t.team * 4)
    _eng_free_mags(t.term_max, t.team * t.mstride)
    _eng_free_mags(t.limits, t.columns)
    _eng_free_mags(t.state_norms, t.columns)
    _eng_free_mags(t.last_term, t.columns)
    mag_clear(t.max_rel_err)
    free(t.small_terms)
    for phase in range(2):
        _acb_vec_clear(t.powers[phase], t.columns * t.zsize + 1)
    _acb_vec_clear(t.partial, t.columns * t.npiece + 1)
    _acb_vec_clear(t.u, t.columns * t.nv + 1)
    _acb_vec_clear(t.a, t.columns * t.nv + 1)


cdef inline void _eng_power(EngTaylor *t, int64_t i, int64_t n, acb_ptr cur, acb_srcptr prev,
                            acb_srcptr center, slong prec) noexcept nogil:
    cdef int64_t p, idx
    for p in range(1, t.pmax[i] + 1):
        idx = p * t.count + i
        acb_mul(cur + idx, cur + idx - t.count, center, prec)
        if n:
            acb_add(cur + idx, cur + idx, prev + idx - t.count, prec)


cdef void _eng_dot_piece_cols(EngData *e, EngTaylor *t, int64_t columns, int64_t piece,
                              int64_t worker, acb_srcptr cur_powers) noexcept nogil:
    cdef int64_t r = t.piece_row[piece], first = e.vptr[r] + (piece - t.piece_start[r]) * 512
    cdef int64_t length = min(512, e.vsplit[r] - first)
    cdef int64_t col, j, op_off, g = worker * t.gwidth
    if not length:
        for col in range(columns):
            acb_zero(t.partial + col * t.npiece + piece)
        return
    for col in range(columns):
        op_off = col * t.zsize
        for j in range(length):
            t.gather[g + j] = cur_powers[op_off + t.vidx[first + j]]
        acb_dot(t.partial + col * t.npiece + piece, NULL, 0,
                t.vval + first, 1, t.gather + g, 1, length, t.tprec)


cdef void _eng_instance_dot_cols(EngData *e, EngTaylor *t, int64_t columns, int64_t inst) noexcept nogil:
    cdef int64_t b = e.inst_block[inst], size = e.pattern_count[b], first = e.inst_start[inst], col, k, arg_off
    cdef acb_srcptr rows = t.rc[b].rows
    for col in range(columns):
        arg_off = col * t.nv + first
        for k in range(size):
            acb_dot(t.u + arg_off + k, NULL, 0, rows + k * size, 1, t.a + arg_off, 1, size, t.tprec)


cdef extern from *:
    """
    #include <stdint.h>
    #include <flint/acb.h>
    #ifdef _OPENMP
    #include <omp.h>
    #endif

    typedef void (*_rwz_power_fn)(void *, int64_t, int64_t, acb_ptr, acb_srcptr, acb_srcptr, slong);
    typedef void (*_rwz_piece_fn)(void *, void *, int64_t, int64_t, int64_t, acb_srcptr);
    typedef void (*_rwz_inst_fn)(void *, void *, int64_t, int64_t);

    static int64_t _rwz_taylor_segment_omp(
        void *e_void, void *t_void, int64_t team, slong prec,
        int64_t columns, int64_t overlaps, int64_t order_cap, int64_t min_order, int64_t forcing_degree,
        int64_t nz, const int64_t *zlist, int64_t count, int64_t zsize,
        int64_t npiece, const int64_t *piece_start, const int64_t *piece_order,
        int64_t nv, int64_t ninst, const int64_t *vrow_master, int64_t mstride,
        acb_ptr states, acb_ptr powers0, acb_ptr powers1, acb_ptr u, acb_ptr partial, acb_ptr a_vec,
        acb_srcptr forcing, acb_srcptr center, acb_srcptr delta, acb_srcptr shift,
        mag_struct *acc_all, mag_struct *term_max, const mag_struct *limits,
        mag_struct *last_term, int64_t *small_terms,
        _rwz_power_fn fn_power, _rwz_piece_fn fn_piece, _rwz_inst_fn fn_inst
    ) {
        const int64_t size = columns * count;
        int64_t final_order = order_cap;
        int monitor = 0, ready = 0, stop = 0;
        acb_t delta_power;
        mag_t power_size, term;
        acb_init(delta_power);
        acb_one(delta_power);
        mag_init(power_size);
        mag_init(term);

        #pragma omp parallel num_threads((int)team)
        {
            int64_t tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            #endif
            for (int64_t n = 0; n < order_cap; ++n) {
                acb_ptr cur_powers = (n & 1) ? powers1 : powers0;
                acb_ptr prev_powers = (n & 1) ? powers0 : powers1;

                #pragma omp single
                {
                    acb_mul(delta_power, delta_power, delta, prec);
                    monitor = (n + 1 >= min_order - 2) || (n + 1 == order_cap);
                    if (monitor) {
                        acb_get_mag(power_size, delta_power);
                        for (int64_t m = 0; m < team * mstride; ++m) {
                            mag_zero(term_max + m);
                        }
                    }
                    ready = (n >= min_order);
                }

                #pragma omp for schedule(dynamic, 64)
                for (int64_t i = 0; i < nz; ++i) {
                    for (int64_t col = 0; col < columns; ++col) {
                        fn_power(t_void, zlist[i], n, cur_powers + col * zsize, prev_powers + col * zsize, center, prec);
                    }
                }

                #pragma omp for schedule(dynamic, 1)
                for (int64_t j = 0; j < npiece; ++j) {
                    fn_piece(e_void, t_void, columns, piece_order[j], tid, cur_powers);
                }

                #pragma omp for schedule(static)
                for (int64_t r = 0; r < nv; ++r) {
                    for (int64_t col = 0; col < columns; ++col) {
                        int64_t r_off = col * nv + r;
                        acb_add(a_vec + r_off, u + r_off, partial + col * npiece + piece_start[r], prec);
                        for (int64_t k = piece_start[r] + 1; k < piece_start[r + 1]; ++k) {
                            acb_add(a_vec + r_off, a_vec + r_off, partial + col * npiece + k, prec);
                        }
                        if ((col % overlaps) && forcing != NULL && n <= forcing_degree) {
                            acb_add(a_vec + r_off, a_vec + r_off, forcing + n * nv + r, prec);
                        }
                    }
                }

                #pragma omp for schedule(dynamic, 1)
                for (int64_t i = 0; i < ninst; ++i) {
                    fn_inst(e_void, t_void, columns, i);
                }

                #pragma omp for schedule(static)
                for (int64_t i = 0; i < count; ++i) {
                    mag_struct *acc = acc_all + tid * 4;
                    mag_struct *tmax = term_max + tid * mstride;
                    for (int64_t col = 0; col < columns; ++col) {
                        int64_t dst = col * zsize + i;
                        acb_mul(prev_powers + dst, cur_powers + dst, shift + i, prec);
                        acb_add(prev_powers + dst, prev_powers + dst, u + col * nv + vrow_master[i], prec);
                        acb_div_ui(prev_powers + dst, prev_powers + dst, (ulong)(n + 1), prec);
                        if (monitor) {
                            acb_get_mag(acc, prev_powers + dst);
                            mag_max(tmax + col, tmax + col, acc);
                        }
                    }
                }

                #pragma omp single
                {
                    for (int64_t col = 0; col < columns; ++col) {
                        if (monitor) {
                            mag_zero(term);
                            for (int64_t w = 0; w < team; ++w) {
                                mag_max(term, term, term_max + w * mstride + col);
                            }
                            mag_mul(term, term, power_size);
                            mag_set(last_term + col, term);
                            if (mag_cmp(term, limits + col) > 0) {
                                small_terms[col] = 0;
                            } else if (!mag_is_zero(term)) {
                                small_terms[col] += 1;
                            }
                        }
                        ready = ready && (small_terms[col] >= 4);
                    }
                    if (ready) {
                        final_order = n;
                        stop = 1;
                    }
                }

                if (stop) {
                    break;
                }

                #pragma omp for schedule(static)
                for (int64_t i = 0; i < size; ++i) {
                    int64_t col = i / count;
                    int64_t idx = i % count;
                    acb_addmul(states + i, prev_powers + col * zsize + idx, delta_power, prec);
                }
            }

            #pragma omp for schedule(static)
            for (int64_t i = 0; i < size; ++i) {
                acb_get_mid(states + i, states + i);
            }
        }

        mag_clear(term);
        mag_clear(power_size);
        acb_clear(delta_power);
        return final_order;
    }
    """
    ctypedef void (*_rwz_power_fn)(void *, int64_t, int64_t, acb_ptr, acb_srcptr, acb_srcptr, slong) noexcept nogil
    ctypedef void (*_rwz_piece_fn)(void *, void *, int64_t, int64_t, int64_t, acb_srcptr) noexcept nogil
    ctypedef void (*_rwz_inst_fn)(void *, void *, int64_t, int64_t) noexcept nogil
    int64_t _rwz_taylor_segment_omp(
        void *e_void, void *t_void, int64_t team, slong prec,
        int64_t columns, int64_t overlaps, int64_t order_cap, int64_t min_order, int64_t forcing_degree,
        int64_t nz, const int64_t *zlist, int64_t count, int64_t zsize,
        int64_t npiece, const int64_t *piece_start, const int64_t *piece_order,
        int64_t nv, int64_t ninst, const int64_t *vrow_master, int64_t mstride,
        acb_ptr states, acb_ptr powers0, acb_ptr powers1, acb_ptr u, acb_ptr partial, acb_ptr a_vec,
        acb_srcptr forcing, acb_srcptr center, acb_srcptr delta, acb_srcptr shift,
        mag_struct *acc_all, mag_struct *term_max, const mag_struct *limits,
        mag_struct *last_term, int64_t *small_terms,
        _rwz_power_fn fn_power, _rwz_piece_fn fn_piece, _rwz_inst_fn fn_inst,
    ) noexcept nogil


cdef void _cb_power(void *t_void, int64_t z_idx, int64_t n,
                    acb_ptr cur, acb_srcptr prev, acb_srcptr center, slong prec) noexcept nogil:
    _eng_power(<EngTaylor *>t_void, z_idx, n, cur, prev, center, prec)


cdef void _cb_piece(void *e_void, void *t_void, int64_t columns, int64_t piece,
                    int64_t worker, acb_srcptr cur_powers) noexcept nogil:
    _eng_dot_piece_cols(<EngData *>e_void, <EngTaylor *>t_void, columns, piece, worker, cur_powers)


cdef void _cb_inst(void *e_void, void *t_void, int64_t columns, int64_t inst) noexcept nogil:
    _eng_instance_dot_cols(<EngData *>e_void, <EngTaylor *>t_void, columns, inst)


cdef int64_t _eng_step(EngData *e, EngTaylor *t, acb_ptr states, int64_t columns, int64_t overlaps,
                       acb_srcptr forcing, acb_srcptr center, acb_srcptr delta, const mag_struct *tolerances) noexcept nogil:
    cdef int64_t i, column, order
    cdef acb_ptr state
    cdef mag_t term, ratio
    mag_init(term)
    mag_init(ratio)
    _acb_vec_zero(t.u, columns * t.nv)
    for column in range(columns):
        state = states + column * t.count
        _acb_vec_set(t.powers[0] + column * t.zsize, state, t.count)
        mag_zero(t.state_norms + column)
        mag_zero(t.last_term + column)
        for i in range(t.count):
            acb_get_mag_lower(term, state + i)
            mag_max(t.state_norms + column, t.state_norms + column, term)
        mag_mul_lower(t.limits + column, t.state_norms + column, tolerances + column // overlaps)
        t.small_terms[column] = 4 if ((column % overlaps == 0 or t.forcing_degree < 0)
                                      and _acb_vec_is_zero(state, t.count)) else 0
    order = _rwz_taylor_segment_omp(
        <void *>e, <void *>t, t.team, t.tprec,
        columns, overlaps, t.order_cap, t.min_order, t.forcing_degree,
        t.nz, t.zlist, t.count, t.zsize,
        t.npiece, t.piece_start, t.piece_order,
        t.nv, e.ninst, e.vrow_master, t.mstride,
        states, t.powers[0], t.powers[1], t.u, t.partial, t.a,
        forcing, center, delta, t.shift,
        t.acc, t.term_max, t.limits, t.last_term, t.small_terms,
        _cb_power, _cb_piece, _cb_inst,
    )
    for column in range(columns):
        if not mag_is_zero(t.state_norms + column) and not mag_is_zero(t.last_term + column):
            mag_div(ratio, t.last_term + column, t.state_norms + column)
            mag_max(t.max_rel_err, t.max_rel_err, ratio)
    mag_clear(term)
    mag_clear(ratio)
    return order


cdef int64_t _eng_segment(EngData *e, EngTaylor *t, acb_ptr states, int64_t columns, int64_t overlaps,
                          acb_srcptr center, acb_srcptr target, acb_srcptr polynomial, acb_ptr shifted,
                          const mag_struct *tolerances, int64_t circle_slot, bint second_turn) except -1:
    cdef int64_t order
    cdef acb_t delta
    if _eng_center(e, t, center, circle_slot, second_turn):
        raise ArithmeticError("The working precision does not resolve C0_b - k at this Taylor centre")
    if t.forcing_degree >= 0:
        _eng_shift_poly(shifted, polynomial, t.nv, e.pV + 1, center, t.tprec)
    acb_init(delta)
    acb_sub(delta, target, center, t.tprec)
    order = _eng_step(e, t, states, columns, overlaps, shifted, center, delta, tolerances)
    acb_clear(delta)
    return order


cdef object _eng_transport(EngData *e, list seeds, object residues, list approaches, list turn_weights,
                           int64_t order_cap, object mode_tolerance, int64_t threads, slong tprec):
    cdef int64_t count = e.nmaster, overlaps = len(seeds), lips = len(approaches), n = e.npoints
    cdef int64_t i, j, s, lip, col, idx, used_order, filled = 0, longest = 0
    cdef int64_t columns = count_product(lips, overlaps), ysize = count_product(count, columns)
    cdef int64_t first_size = count_sum(count_product(n, ysize), 1)
    cdef int64_t batch = min(threads, n), jet_size = 0, polynomial_size = 0
    cdef int64_t *indices = NULL
    cdef acb_ptr states = NULL, path_points = NULL, tpoints = NULL, first_turn = NULL, residue = NULL, jet = NULL
    cdef acb_ptr polynomial = NULL, shifted = NULL, state, first, buffer, sample
    cdef acb_srcptr point
    cdef acb_t tolerance, segment_tolerance, weight, difference
    cdef arb_t err_arb
    cdef mag_struct *tolerances = NULL
    cdef EngTaylor t
    cdef bint initialized = False
    cdef list path, result, seed, segment_orders
    if not n or not lips or overlaps not in (1, 2) or (overlaps == 2) != (residues is not None):
        raise ValueError("transport needs an evaluated circle, a lip approach, and the ordinary or both overlaps")
    if len(turn_weights) != n:
        raise ValueError("transport needs one first-turn logarithm weight per circle point")
    if overlaps > e.length:
        raise ValueError("the opposite overlap needs the first derivative in the regulator")
    for path in approaches:
        longest = max(longest, <int64_t>len(path))
    memset(&t, 0, sizeof(EngTaylor))
    t.forcing_degree = -1
    acb_init(tolerance)
    acb_init(segment_tolerance)
    acb_init(weight)
    acb_init(difference)
    arb_init(err_arb)
    try:
        decode_acb(tolerance, mode_tolerance)
        tolerances = _eng_mags(lips)
        for lip in range(lips):
            acb_div_ui(segment_tolerance, tolerance, len(approaches[lip]) + 2 * n - 1, tprec)
            acb_get_mag_lower(tolerances + lip, segment_tolerance)
        states = acb_vec_alloc(ysize + 1)
        path_points = acb_vec_alloc(longest + 1)
        tpoints = acb_vec_alloc(n + 1)
        for j in range(n):
            _eng_round_mid(tpoints + j, e.points + j, tprec)
        indices = _eng_ints(batch)
        for col in range(overlaps):
            seed = seeds[col]
            if len(seed) != count:
                raise ValueError("a Watson seed needs one value per master")
            for i in range(count):
                decode_acb(states + col * count + i, seed[i])
                _eng_round_mid(states + col * count + i, states + col * count + i, tprec)
        for lip in range(1, lips):
            _acb_vec_set(states + lip * overlaps * count, states, overlaps * count)
        if residues is not None:
            if len(residues) != count:
                raise ValueError("the affine regulator residue needs one pair per master")
            jet_size = count_sum(count_product(count_product(batch, count), 2), 1)
            residue, jet = acb_vec_alloc(2 * count + 1), acb_vec_alloc(jet_size)
            for i in range(count):
                decode_acb(residue + 2 * i, residues[i][0])
                decode_acb(residue + 2 * i + 1, residues[i][1])
            polynomial_size = count_product(e.pV + 2, e.nvrow)
            polynomial, shifted = acb_vec_alloc(polynomial_size + 1), acb_vec_alloc(polynomial_size + 1)
            t.forcing_degree = _eng_forcing(e, polynomial, residue, threads)
            for i in range(polynomial_size):
                _eng_round_mid(polynomial + i, polynomial + i, tprec)
        _eng_taylor_init(e, &t, columns, order_cap, tprec, threads)
        initialized = True
        segment_orders = [[] for lip in range(lips)]
        for lip in range(lips):
            path = approaches[lip]
            decode_points(path, path_points)
            for j in range(len(path)):
                _eng_round_mid(path_points + j, path_points + j, tprec)
            for s in range(len(path)):
                point = path_points + s + 1 if s + 1 < len(path) else tpoints
                used_order = _eng_segment(e, &t, states + lip * overlaps * count, overlaps, overlaps,
                                          path_points + s, point, polynomial, shifted, tolerances + lip, -1, False)
                segment_orders[lip].append(used_order)

        result = [[[] for col in range(overlaps)] for lip in range(lips)]
        first_turn = acb_vec_alloc(first_size)
        for s in range(2 * n):
            idx = s % n
            point = tpoints + idx
            if s < n:
                for col in range(columns):
                    _acb_vec_set(first_turn + (col * n + idx) * count, states + col * count, count)
            else:
                decode_acb(weight, turn_weights[idx])
                _eng_round_mid(weight, weight, tprec)
                for col in range(columns):
                    first = first_turn + (col * n + idx) * count
                    state = states + col * count
                    for i in range(count):
                        acb_sub(difference, first + i, state + i, tprec)
                        acb_addmul(first + i, weight, difference, tprec)
                indices[filled] = idx
                if residue != NULL:
                    sample = jet + filled * 2 * count
                    for i in range(count):
                        acb_set(sample + 2 * i, residue + 2 * i)
                        acb_addmul(sample + 2 * i, residue + 2 * i + 1, e.points + idx, e.prec)
                filled += 1
                if filled == batch or idx + 1 == n:
                    for lip in range(lips):
                        for col in range(overlaps):
                            buffer = first_turn + ((lip * overlaps + col) * n + idx + 1 - filled) * count
                            if col == 1:
                                for i in range(filled * count):
                                    acb_swap(jet + 2 * i + 1, buffer + i)
                                buffer = jet
                            result[lip][col].extend(_eng_samples(e, filled, indices, buffer, col + 1, threads))
                    filled = 0
            if s + 1 < 2 * n:
                used_order = _eng_segment(e, &t, states, columns, overlaps, point, tpoints + (idx + 1) % n,
                                          polynomial, shifted, tolerances, idx if idx + 1 < n else -1, s >= n)
                for lip in range(lips):
                    segment_orders[lip].append(used_order)
        arb_zero(err_arb)
        arf_set_mag(arb_midref(err_arb), t.max_rel_err)
        return result, segment_orders, t.order_cap, encode_arb(err_arb)
    finally:
        arb_clear(err_arb)
        _eng_free_mags(tolerances, lips)
        acb_clear(difference)
        acb_clear(weight)
        acb_clear(segment_tolerance)
        acb_clear(tolerance)
        if initialized:
            _eng_taylor_free(&t)
        if states != NULL:
            _acb_vec_clear(states, ysize + 1)
        if path_points != NULL:
            _acb_vec_clear(path_points, longest + 1)
        if tpoints != NULL:
            _acb_vec_clear(tpoints, n + 1)
        if first_turn != NULL:
            _acb_vec_clear(first_turn, first_size)
        if residue != NULL:
            _acb_vec_clear(residue, 2 * count + 1)
            _acb_vec_clear(jet, jet_size)
        if polynomial != NULL:
            _acb_vec_clear(polynomial, polynomial_size + 1)
            _acb_vec_clear(shifted, polynomial_size + 1)
        free(indices)


cdef class Engine:
    cdef EngData native
    cdef TableSet _pin
    cdef object _evaluator_owners
    cdef FlatMap4 _master_map, _smaster_map, _node_map, _request_map

    def __cinit__(self, list evaluators not None, dict tables not None,
                  list angular not None, list masters not None, list master_shifts not None,
                  int64_t nalpha, int64_t mode_space, list patterns not None, int64_t threads=1):
        cdef EngData *e = &self.native
        cdef int64_t g, i, b, slots, nwords, nstart, pos
        cdef const int64_t *wire
        cdef list nus
        cdef object item
        memset(e, 0, sizeof(EngData))
        names_init(&e.names)
        self._pin = TableSet()
        self._evaluator_owners = tuple(evaluators)
        e.master_map = &self._master_map
        e.smaster_map = &self._smaster_map
        e.node_map = &self._node_map
        e.request_map = &self._request_map
        e.nevaluator = len(evaluators)
        if e.nevaluator < 1:
            raise ValueError("an evaluator per permutation, the identity first")
        e.evaluators = <EvaluatorData **>xcalloc(e.nevaluator, sizeof(EvaluatorData *))
        for g in range(e.nevaluator):
            item = evaluators[g]
            if g and item is None:
                continue
            if not isinstance(item, Evaluator):
                raise TypeError("evaluators: an Evaluator per permutation (None for one that no row carries)")
            e.evaluators[g] = &(<Evaluator>item).data
        e.plans = <Plan **>xcalloc(e.nevaluator, sizeof(Plan *))
        e.dyns = <acb_ptr *>xcalloc(e.nevaluator, sizeof(acb_ptr))
        e.ndyns = _eng_ints(e.nevaluator)
        e.length = e.evaluators[0].len
        e.prec = e.evaluators[0].prec
        e.nfree = e.evaluators[0].nfree
        e.domsize = e.evaluators[0].domsize
        e.nalpha = nalpha
        e.mode_space = mode_space
        e.field_free = self._pin.i64(tables, b"field_free", NULL)
        e.field_start = self._pin.i64(tables, b"field_start", NULL)
        e.ncomp = self._pin.i64(tables, b"ncomp", NULL)
        e.space = self._pin.i64(tables, b"space", NULL)
        e.state_fields = self._pin.i64(tables, b"state_fields", NULL)
        e.state_start = self._pin.i64(tables, b"state_start", &nstart)
        e.block_start = self._pin.i64(tables, b"block_start", NULL)
        e.rule_kind = self._pin.i64(tables, b"rule_kind", NULL)
        e.rule_block = self._pin.i64(tables, b"rule_block", NULL)
        e.rule_pole = self._pin.i64(tables, b"rule_pole", NULL)
        e.rule_inverse = self._pin.i64(tables, b"rule_inverse", NULL)
        e.term_start = self._pin.i64(tables, b"term_start", NULL)
        e.term_target = self._pin.i64(tables, b"term_target", NULL)
        e.term_row = self._pin.i64(tables, b"term_row", NULL)
        e.term_column = self._pin.i64(tables, b"term_column", NULL)
        e.term_monomial = self._pin.i64(tables, b"term_monomial", NULL)
        e.term_root = self._pin.i64(tables, b"term_root", NULL)
        e.term_perm = self._pin.i64(tables, b"term_perm", NULL)
        e.entry_start = self._pin.i64(tables, b"entry_start", NULL)
        e.entry_row = self._pin.i64(tables, b"entry_row", NULL)
        e.entry_column = self._pin.i64(tables, b"entry_column", NULL)
        e.entry_root = self._pin.i64(tables, b"entry_root", NULL)
        e.entry_perm = self._pin.i64(tables, b"entry_perm", NULL)
        e.action_rule = self._pin.i64(tables, b"action_rule", &e.naction_rows)
        e.action_local = self._pin.i64(tables, b"action_local", NULL)
        e.action_monomial = self._pin.i64(tables, b"action_monomial", NULL)
        e.action_root = self._pin.i64(tables, b"action_root", NULL)
        e.rule_power = self._pin.i64(tables, b"rule_power", NULL)
        e.r0_rule = self._pin.i64(tables, b"r0_rule", &e.nblock)
        e.smaster_block = self._pin.i64(tables, b"smaster_block", &e.nsmaster)
        e.smaster_pole = self._pin.i64(tables, b"smaster_pole", NULL)
        e.smaster_local = self._pin.i64(tables, b"smaster_local", NULL)
        e.monomial_leaf = self._pin.i64(tables, b"monomial_leaf", NULL)
        e.angular_instance = self._pin.i64(tables, b"angular_instance", NULL)
        e.sparse_start = self._pin.i64(tables, b"sparse_start", NULL)
        e.sparse_count = self._pin.i64(tables, b"sparse_count", NULL)
        e.binding_index = self._pin.i64(tables, b"binding_index", NULL)
        e.instance_block = self._pin.i64(tables, b"instance_block", NULL)
        e.block_leg = self._pin.i64(tables, b"block_leg", NULL)
        e.block_value = self._pin.i64(tables, b"block_value", NULL)
        e.leg_space = self._pin.i64(tables, b"leg_space", NULL)
        e.leg_variance = self._pin.i64(tables, b"leg_variance", NULL)
        e.leg_dim = self._pin.i64(tables, b"leg_dim", NULL)
        for i in range(nstart - 1):
            e.maxitems = max(e.maxitems, e.state_start[i + 1] - e.state_start[i])
        slots = word_count(e.nfree)
        wire = self._pin.i64(tables, b"block_mask", &nwords)
        e.block_mask = names_from_rows(&e.names, wire, nwords // slots, slots)
        wire = self._pin.i64(tables, b"monomial_mask", &nwords)
        e.monomial_mask = names_from_rows(&e.names, wire, nwords // slots, slots)

        e.nangular_values = 0
        for item in angular:
            e.nangular_values = count_sum(e.nangular_values, (<_BallView>item).count if isinstance(item, _BallView) else 1)
        e.angular_values = acb_vec_alloc(count_sum(e.nangular_values, 1))
        pos = 0
        for item in angular:
            if isinstance(item, _BallView):
                (<_BallView>item).copy(e.angular_values + pos)
                pos += (<_BallView>item).count
            else:
                decode_acb(e.angular_values + pos, item)
                pos += 1

        if len(patterns) != e.nblock:
            raise ValueError("patterns: one entry per block")
        e.pattern_bits = _eng_ints(e.nblock)
        e.pattern_count = _eng_ints(e.nblock)
        e.pattern_nu = <acb_ptr *>xcalloc(count_sum(e.nblock, 1), sizeof(acb_ptr))
        for b in range(e.nblock):
            if patterns[b] is None:
                continue
            nus = patterns[b]
            e.pattern_bits[b] = len(nus)
            e.pattern_nu[b] = acb_vec_alloc(e.pattern_bits[b])
            e.pattern_count[b] = 1
            for i in range(e.pattern_bits[b]):
                decode_acb(e.pattern_nu[b] + i, nus[i])
                e.pattern_count[b] = count_product(e.pattern_count[b], 2)

        e.threads = max(<int64_t>1, threads)
        _eng_build_instances(e, masters, master_shifts, e.threads)

    def __dealloc__(self):
        cdef EngData *e = &self.native
        cdef int64_t i, b, g
        for g in range(e.nevaluator):
            if e.plans != NULL and e.plans[g] != NULL:
                evaluator_release(e.plans[g])
            if e.dyns != NULL and e.dyns[g] != NULL:
                _acb_vec_clear(e.dyns[g], count_sum(count_product(count_product(e.npoints, e.ndyns[g]), e.length), 1))
        free(e.plans)
        free(e.dyns)
        free(e.ndyns)
        free(e.evaluators)
        free(e.block_mask)
        free(e.monomial_mask)
        names_clear(&e.names)
        for i in range(e.nnode):
            free(e.nodes[i].slot_start)
            free(e.nodes[i].master_row)
        free(e.nodes)
        free(e.source_release)
        free(e.release_next)
        free(e.applications)
        free(e.entries)
        free(e.actions)
        free(e.action_start)
        free(e.derow_node)
        free(e.derow_slot)
        free(e.master_derow)
        for b in range(e.nblock):
            if e.pattern_nu != NULL and e.pattern_nu[b] != NULL:
                _acb_vec_clear(e.pattern_nu[b], e.pattern_bits[b])
        free(e.pattern_bits)
        free(e.pattern_count)
        free(e.pattern_nu)
        if e.points != NULL:
            _acb_vec_clear(e.points, count_sum(e.npoints, 1))
        for i in range(e.nfactor):
            acb_clear(e.factors + i)
        free(e.factors)
        if e.angular_values != NULL:
            _acb_vec_clear(e.angular_values, count_sum(e.nangular_values, 1))
        if e.stat != NULL:
            _acb_vec_clear(e.stat, count_sum(count_product(e.nreq, e.length), 1))
        if e.source_weights != NULL:
            _acb_vec_clear(e.source_weights, e.source_weight_size)
        if e.shift != NULL:
            _acb_vec_clear(e.shift, e.nmaster + 1)
        free(e.position)
        free(e.req_root)
        free(e.req_binding)
        free(e.req_perm)
        free(e.master_smaster)
        free(e.master_combo)
        free(e.master_digits)
        _eng_free_factors(e)

    def evaluate(self, list points not None, int64_t threads):
        cdef EngData *e = &self.native
        cdef int64_t g, n = len(points)
        cdef double started
        cdef acb_ptr centres
        if threads < 1:
            raise ValueError("threads must be positive")
        if e.stat == NULL:
            started = omp_get_wtime()
            _eng_static(e, threads)
            e.seconds_static = omp_get_wtime() - started
        started = omp_get_wtime()
        centres = acb_vec_alloc(count_sum(n, 1))
        try:
            decode_points(points, centres)
        except:
            _acb_vec_clear(centres, count_sum(n, 1))
            raise
        for g in range(e.nevaluator):
            if e.dyns[g] != NULL:
                _acb_vec_clear(e.dyns[g], count_sum(count_product(count_product(e.npoints, e.ndyns[g]), e.length), 1))
                e.dyns[g] = NULL
        if e.points != NULL:
            _acb_vec_clear(e.points, count_sum(e.npoints, 1))
        e.points = centres
        e.npoints = n
        e.threads = threads
        for g in range(e.nevaluator):
            if e.plans[g] != NULL:
                evaluator_points(e.evaluators[g], e.plans[g], n, centres, threads, &e.dyns[g])
        e.seconds_points = omp_get_wtime() - started
        return {
            "requests": e.nreq, "dynamic": e.ndyn, "nodes": e.nnode,
            "applications": e.napplication, "entries": e.nentry, "actions": e.naction,
            "de_rows": e.nderow, "factors": e.nfactor,
            "action_instances_seconds": e.seconds_actions, "de_row_instances_seconds": e.seconds_rows,
            "static_values_seconds": e.seconds_static, "point_values_seconds": e.seconds_points,
        }

    def prepare_factors(self, int64_t threads):
        cdef double vval_digits = 0.0, sw_digits = 0.0
        if self.native.stat == NULL:
            raise RuntimeError("evaluate the contour coefficients first")
        if threads < 1:
            raise ValueError("threads must be positive")
        if self.native.vptr == NULL:
            _eng_build_factors(&self.native, threads)
        if self.native.source_weights == NULL:
            _eng_prepare_source_weights(&self.native, threads)
        _eng_factor_accuracy(&self.native, &vval_digits, &sw_digits)
        return vval_digits, sw_digits

    def transport_actions(self, list seeds not None, residues, list approaches not None, list turn_weights not None,
                          int64_t order_cap, mode_tolerance, int64_t threads, int64_t transport_bits=0):
        cdef slong tprec
        if self.native.stat == NULL:
            raise RuntimeError("evaluate the contour coefficients first")
        if threads < 1 or order_cap < 1:
            raise ValueError("threads and order must be positive")
        if self.native.vptr == NULL:
            _eng_build_factors(&self.native, threads)
        if self.native.source_weights == NULL:
            _eng_prepare_source_weights(&self.native, threads)
        tprec = transport_bits if (transport_bits > 0 and transport_bits < self.native.prec) else self.native.prec
        return _eng_transport(&self.native, seeds, residues, approaches, turn_weights, order_cap, mode_tolerance, threads, tprec)



cdef struct EngImageInputs:
    int64_t permutations, nblock, nstate, nmono, nrule, nterm, nentry, ninverse, nrow
    const int64_t *block
    const int64_t *state
    const int64_t *offset
    const int64_t *monstart
    const int64_t *monvar
    const int64_t *rule
    const int64_t *term
    const int64_t *entry
    const int64_t *inverse_block
    const int64_t *rows


cdef inline int64_t _eng_image_local(const EngImageInputs *a, int64_t perm, int64_t block, int64_t local) noexcept nogil:
    return a.state[perm * a.nstate + a.offset[block] + local] - a.offset[a.block[perm * a.nblock + block]]


cdef inline int64_t _eng_image_pair(FlatMap4 *pairs, vector[int64_t] *order, int64_t item, int64_t perm) noexcept nogil:
    cdef int64_t value = pairs.get(item, perm, 0, 0)
    if value < 0:
        value = <int64_t>(order.size() // 2)
        order.push_back(item)
        order.push_back(perm)
        pairs.put(item, perm, 0, 0, value)
    return value


cdef inline int64_t _eng_rule_image(const EngImageInputs *a, FlatMap4 *rules, vector[int64_t] *order,
                                    int64_t rule, int64_t s) noexcept nogil:
    cdef const int64_t *src = a.rule + 5 * rule
    cdef int64_t b_img = a.block[s * a.nblock + src[1]]
    cdef int64_t row = rules.get(src[0], b_img, src[2], src[3])
    if row < 0:
        row = <int64_t>(order.size() // 2)
        order.push_back(rule)
        order.push_back(s)
        rules.put(src[0], b_img, src[2], src[3], row)
    return row


cdef inline int64_t _eng_product(FlatMap4 *products, object compose, int64_t s, int64_t t) except -1:
    cdef int64_t u
    if not s or not t:
        return s + t
    u = products.get(s, t, 0, 0)
    if u < 0:
        u = compose(s, t)
        products.put(s, t, 0, 0, u)
    return u


cdef int64_t *_eng_rows_start(const int64_t *rows, int64_t nrow, int64_t width, int64_t groups) noexcept nogil:
    cdef int64_t *start = _eng_ints(groups)
    cdef int64_t i
    for i in range(nrow):
        start[rows[width * i] + 1] += 1
    for i in range(groups):
        start[i + 1] += start[i]
    return start


ctypedef fused ImageIndex:
    int32_t
    int64_t


def image_rules(dict tables not None, int64_t naction, int64_t permutations, compose,
                const ImageIndex[:, ::1] variable):
    cdef TableSet pin = TableSet()
    cdef EngImageInputs a
    cdef FlatMap4 rule_map, inverse_map, images, products
    cdef SpanPool mon_pool
    cdef vector[int64_t] order, inverse_order, out_rules, out_terms, out_entries, out_rows
    cdef vector[int64_t] mon_canonical, new_starts, new_vars
    cdef int64_t nb, ns, nmstart, nr, nt, ne, nrows
    cdef int64_t *term_start = NULL
    cdef int64_t *entry_start = NULL
    cdef int64_t *scratch = NULL
    cdef int64_t *reached = NULL
    cdef int64_t *rstart = NULL
    cdef int64_t *stack = NULL
    cdef int64_t i, j, r, b, s, p, t, perm, target, target_block, m, largest = 0
    cdef int64_t ordinal = 0, id_span, found, count, nterms_out, roots_cnt, top
    cdef const int64_t *src
    cdef dict result = {}

    a.block = pin.i64(tables, b"block", &nb)
    a.state = pin.i64(tables, b"state", &ns)
    a.offset = pin.i64(tables, b"offset", NULL)
    a.monstart = pin.i64(tables, b"monomial_start", &nmstart)
    a.monvar = pin.i64(tables, b"monomial_variable", NULL)
    a.rule = pin.i64(tables, b"rules", &nr)
    a.term = pin.i64(tables, b"terms", &nt)
    a.entry = pin.i64(tables, b"entries", &ne)
    a.inverse_block = pin.i64(tables, b"inverse_block", &a.ninverse)
    a.rows = pin.i64(tables, b"rows", &nrows)
    a.permutations = permutations
    a.nblock, a.nstate = nb // a.permutations, ns // a.permutations
    a.nmono = nmstart - 1
    a.nrule, a.nterm, a.nentry, a.nrow = nr // 5, nt // 7, ne // 4, nrows // 5

    rule_map.init(1024)
    inverse_map.init(1024)
    images.init(1024)
    products.init(1024)
    term_start = _eng_rows_start(a.term, a.nterm, 7, a.nrule)
    entry_start = _eng_rows_start(a.entry, a.nentry, 4, a.ninverse)
    try:
        for m in range(a.nmono):
            p = a.monstart[m + 1] - a.monstart[m]
            largest = max(largest, p)
            id_span = mon_pool.intern(a.monvar + a.monstart[m], p)
            if id_span == <int64_t>mon_canonical.size():
                mon_canonical.push_back(m)
        new_starts.push_back(a.monstart[a.nmono])
        scratch = _eng_ints(largest)

        for i in range(a.nrow):
            src = a.rows + 5 * i
            out_rows.push_back(_eng_rule_image(&a, &rule_map, &order, src[0], src[1]))
            out_rows.push_back(src[2])
            out_rows.push_back(src[3])
            out_rows.push_back(src[4])
            out_rows.push_back(0)

        while ordinal < <int64_t>(order.size() // 2):
            r, s = order[<size_t>(2 * ordinal)], order[<size_t>(2 * ordinal + 1)]
            src = a.rule + 5 * r
            b, p = src[1], src[2]
            out_rules.push_back(src[0])
            out_rules.push_back(a.block[s * a.nblock + b])
            out_rules.push_back(p)
            out_rules.push_back(src[3])
            out_rules.push_back(_eng_image_pair(&inverse_map, &inverse_order, src[4], s) if src[0] else -1)
            for t in range(term_start[r], term_start[r + 1]):
                src = a.term + 7 * t
                target, perm = src[1], src[2]
                target_block = a.block[perm * a.nblock + a.rule[5 * target + 1]]
                m = src[5]
                if s == 0:
                    found = m
                else:
                    found = images.get(m, s, 0, 0)
                    if found < 0:
                        p = a.monstart[m + 1] - a.monstart[m]
                        for j in range(p):
                            scratch[j] = variable[s, a.monvar[a.monstart[m] + j]]
                        qsort(scratch, p, sizeof(int64_t), int64_row_order)
                        id_span = mon_pool.intern(scratch, p)
                        if id_span < <int64_t>mon_canonical.size():
                            found = mon_canonical[<size_t>id_span]
                        else:
                            found = a.nmono + <int64_t>new_starts.size() - 1
                            mon_canonical.push_back(found)
                            for j in range(p):
                                new_vars.push_back(scratch[j])
                            new_starts.push_back(a.monstart[a.nmono] + <int64_t>new_vars.size())
                        images.put(m, s, 0, 0, found)
                out_terms.push_back(ordinal)
                out_terms.push_back(_eng_rule_image(&a, &rule_map, &order, target, _eng_product(&products, compose, s, perm)))
                out_terms.push_back(_eng_image_local(&a, s, b, src[3]))
                out_terms.push_back(_eng_image_local(&a, s, target_block, src[4]))
                out_terms.push_back(found)
                out_terms.push_back(src[6])
                out_terms.push_back(s)
            ordinal += 1

        for ordinal in range(<int64_t>(inverse_order.size() // 2)):
            i, s = inverse_order[<size_t>(2 * ordinal)], inverse_order[<size_t>(2 * ordinal + 1)]
            b = a.inverse_block[i]
            for j in range(entry_start[i], entry_start[i + 1]):
                src = a.entry + 4 * j
                out_entries.push_back(ordinal)
                out_entries.push_back(_eng_image_local(&a, s, b, src[1]))
                out_entries.push_back(_eng_image_local(&a, s, b, src[2]))
                out_entries.push_back(src[3])
                out_entries.push_back(s)

        count = <int64_t>(out_rules.size() // 5)
        nterms_out = <int64_t>(out_terms.size() // 7)
        roots_cnt = max(<int64_t>0, min(naction, <int64_t>(out_rows.size() // 5)))
        rstart = _eng_rows_start(out_terms.data(), nterms_out, 7, count)
        stack = _eng_ints(count_sum(roots_cnt, nterms_out))
        reached = _eng_ints(count)
        top = roots_cnt
        for i in range(roots_cnt):
            stack[i] = out_rows[<size_t>(5 * i)]
        while top:
            top -= 1
            r = stack[top]
            if reached[r]:
                continue
            reached[r] = 1
            for i in range(rstart[r], rstart[r + 1]):
                target = out_terms[<size_t>(7 * i + 1)]
                if not reached[target]:
                    stack[top] = target
                    top += 1

        put_int64(result, b"rules", out_rules.data(), <int64_t>out_rules.size())
        put_int64(result, b"terms", out_terms.data(), <int64_t>out_terms.size())
        put_int64(result, b"entries", out_entries.data(), <int64_t>out_entries.size())
        put_int64(result, b"rows", out_rows.data(), <int64_t>out_rows.size())
        put_int64(result, b"reached", reached, count)
        put_int64(result, b"monomial_start", new_starts.data(), <int64_t>new_starts.size())
        put_int64(result, b"monomial_variable", new_vars.data(), <int64_t>new_vars.size())
        return result
    finally:
        free(stack)
        free(rstart)
        free(reached)
        free(scratch)
        free(term_start)
        free(entry_start)
