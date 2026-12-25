# distutils: language = c++
from cpython.buffer cimport Py_buffer
from libc.stdint cimport int64_t, uint8_t, uint32_t, uint64_t
from openmp cimport omp_lock_t

from numeric.flint_api cimport acb_ptr, acb_srcptr, arb_ptr, slong
from numeric._common cimport BindingRows, NamePool, Names

ctypedef struct EvaluatorData:
    int64_t n
    const uint8_t *op
    const uint64_t *a
    const uint64_t *b
    slong prec
    slong len
    int64_t nconst
    arb_ptr constant
    int64_t nvar
    int *varkind
    int64_t *varfree
    acb_ptr varvalue
    int64_t nfree
    int64_t *domsize
    int64_t *domstart
    int64_t *domell
    NamePool names


cdef class Evaluator:
    cdef EvaluatorData data
    cdef Py_buffer views[3]
    cdef int nviews


ctypedef struct KernelLevels:
    uint32_t n
    int64_t *start


ctypedef struct Topology:
    int64_t count
    int64_t nblock
    uint64_t *index
    uint64_t *operand
    uint64_t *rank
    uint64_t *bits
    KernelLevels *levels
    int64_t *order


ctypedef struct KernelState:
    int64_t count
    const Topology *topology
    Topology *owned_topology
    uint64_t *index
    uint64_t *operand
    Names *dep
    uint8_t *flag
    slong *length
    BindingRows *rows
    acb_ptr *value
    uint64_t *last_static
    uint64_t *last_dynamic


ctypedef struct KernelDynamicLevels:
    int64_t n
    int64_t width
    int64_t *start
    int64_t *order
    int64_t *release_start
    int64_t *release


ctypedef struct Plan:
    KernelState s
    int64_t nreq
    int64_t ndyn
    int64_t nslot
    uint64_t *number
    uint64_t *slot
    int64_t *instance
    int64_t *position
    int64_t *dynamic
    KernelDynamicLevels *levels
    omp_lock_t levels_lock
    bint lock_init


ctypedef void (*AcceptBinding)(void *, int64_t) noexcept nogil
ctypedef void (*SelectBindings)(void *, int64_t, Names, AcceptBinding, void *) noexcept nogil

cdef void jet_mul(acb_ptr out, acb_srcptr x, slong lx, acb_srcptr y, slong ly, slong length, slong prec) noexcept nogil
cdef void jet_addmul(acb_ptr out, acb_srcptr x, acb_srcptr y, slong length, slong prec) noexcept nogil

cdef Topology *evaluator_topology(EvaluatorData *ev, int64_t nroot, const int64_t *roots) except NULL
cdef void evaluator_topology_free(Topology *t) noexcept nogil

cdef Plan *evaluator_plan(EvaluatorData *ev, int64_t nreq, const int64_t *roots, const int64_t *bindings,
                          acb_ptr stat, int64_t threads, const Topology *topology) except NULL
cdef void evaluator_points(EvaluatorData *ev, Plan *plan, int64_t npoints, acb_srcptr points,
                           int64_t threads, acb_ptr *dyn) noexcept nogil
cdef int64_t evaluator_plan_dynamic(const Plan *plan, int64_t *position) noexcept nogil
cdef void evaluator_release(Plan *plan) noexcept nogil

cdef int evaluator_static_selected(EvaluatorData *ev, int64_t nroot, const int64_t *roots, Names *dep,
                                   BindingRows *kept, acb_ptr *values, int64_t threads,
                                   const Topology *topology, SelectBindings select, void *angular) except 0
