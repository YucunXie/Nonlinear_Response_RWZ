# distutils: language = c++
# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, auto_pickle=False
import numpy as np

from cpython.buffer cimport PyBUF_C_CONTIGUOUS, PyObject_GetBuffer, Py_buffer
from cpython.bytes cimport PyBytes_FromStringAndSize
from libc.limits cimport LONG_MAX, LONG_MIN
from libc.stddef cimport size_t
from libc.stdint cimport int64_t, uint8_t, uint64_t, uintptr_t
from libc.stdlib cimport free
from libc.string cimport memcmp, memcpy, memset
from openmp cimport omp_destroy_lock, omp_init_lock, omp_set_lock, omp_unset_lock

from numeric.flint_api cimport *
from numeric._common cimport *

cdef extern from * nogil:
    """
    #include <Python.h>

    static inline PyObject *rwz_pylong_from_le_bytes(const unsigned char *buf, size_t len) {
    #if PY_VERSION_HEX >= 0x030D0000
        return PyLong_FromNativeBytes(buf, len, Py_ASNATIVEBYTES_LITTLE_ENDIAN | Py_ASNATIVEBYTES_UNSIGNED_BUFFER);
    #else
        return _PyLong_FromByteArray(buf, len, 1, 0);
    #endif
    }

    static inline int rwz_pylong_to_le_bytes(PyObject *obj, unsigned char *buf, size_t len) {
    #if PY_VERSION_HEX >= 0x030D0000
        Py_ssize_t res = PyLong_AsNativeBytes(obj, buf, static_cast<Py_ssize_t>(len),
                                              Py_ASNATIVEBYTES_LITTLE_ENDIAN | Py_ASNATIVEBYTES_UNSIGNED_BUFFER);
        return res < 0 ? -1 : 0;
    #else
        return _PyLong_AsByteArray(reinterpret_cast<PyLongObject *>(obj), buf, len, 1, 0);
    #endif
    }
    """
    object rwz_pylong_from_le_bytes(const unsigned char *, size_t)
    int rwz_pylong_to_le_bytes(object, unsigned char *, size_t)


cdef acb_ptr acb_vec_alloc(int64_t count) noexcept nogil:
    array_bytes(<size_t>count, sizeof(acb_struct))
    return _acb_vec_init(count)


cdef int int64_row_order(const void *a, const void *b) noexcept nogil:
    cdef int64_t x = (<const int64_t *>a)[0], y = (<const int64_t *>b)[0]
    return (x > y) - (x < y)


cdef int64_t binding_index(const BindingRows *rows, int64_t rank) noexcept nogil:
    return rows.index[rank] if rows.index != NULL else rank


cdef int64_t binding_lower_bound(const BindingRows *rows, int64_t index) noexcept nogil:
    cdef int64_t lo = 0, hi = rows.count, middle
    while lo < hi:
        middle = lo + (hi - lo) // 2
        if rows.index[middle] < index:
            lo = middle + 1
        else:
            hi = middle
    return lo


cdef int64_t binding_rank(const BindingRows *rows, int64_t index) noexcept nogil:
    cdef int64_t at
    if rows.index == NULL:
        return index if index < rows.count else -1
    at = binding_lower_bound(rows, index)
    return at if at < rows.count and rows.index[at] == index else -1


cdef int64_t word_count(int64_t n) noexcept nogil:
    return 1 + (n - 1) // 64 if n > 0 else 1


cdef inline NameWords *_span(Names mask) noexcept nogil:
    return <NameWords *>(mask & ~<uintptr_t>1)


cdef inline uint64_t *_words(NameWords *span) noexcept nogil:
    return <uint64_t *>(span + 1)


cdef void names_init(NamePool *pool) noexcept nogil:
    memset(pool, 0, sizeof(NamePool))
    omp_init_lock(&pool.lock)
    pool.lock_init = True


cdef void names_clear(NamePool *pool) noexcept nogil:
    cdef size_t i
    for i in range(pool.capacity):
        free(pool.table[i])
    free(pool.table)
    if pool.lock_init:
        omp_destroy_lock(&pool.lock)
    memset(pool, 0, sizeof(NamePool))


cdef size_t name_width(Names mask) noexcept nogil:
    return _span(mask).n if mask & 1 else 1


cdef uint64_t name_word(Names mask, size_t i) noexcept nogil:
    cdef NameWords *span
    if not (mask & 1):
        return 0 if i else mask >> 1
    span = _span(mask)
    return _words(span)[i] if i < span.n else 0


cdef int has_name(Names mask, int64_t i) noexcept nogil:
    return <int>((name_word(mask, i // 64) >> (i % 64)) & 1)


cdef Names intern_words(NamePool *pool, const uint64_t *words, size_t n) noexcept nogil:
    cdef uint64_t h = <uint64_t>0x9e3779b97f4a7c15
    cdef size_t i, p, cap
    cdef NameWords **table
    cdef NameWords *span
    while n > 1 and not words[n - 1]:
        n -= 1
    if not n or (n == 1 and words[0] <= (<uintptr_t>-1) // 2):
        return <Names>(words[0] << 1) if n else 0
    for i in range(n):
        h ^= words[i]
        h *= <uint64_t>0xbf58476d1ce4e5b9
        h ^= h >> 31
    omp_set_lock(&pool.lock)
    if not pool.capacity or pool.count >= pool.capacity // 2:
        cap = count_product(pool.capacity, 2) if pool.capacity else 32
        table = <NameWords **>xcalloc(cap, sizeof(NameWords *))
        for i in range(pool.capacity):
            span = pool.table[i]
            if span != NULL:
                p = span.hash & (cap - 1)
                while table[p] != NULL:
                    p = (p + 1) & (cap - 1)
                table[p] = span
        free(pool.table)
        pool.table = table
        pool.capacity = cap
    p = h & (pool.capacity - 1)
    span = pool.table[p]
    while span != NULL and (span.hash != h or span.n != n or memcmp(_words(span), words, array_bytes(n, sizeof(uint64_t)))):
        p = (p + 1) & (pool.capacity - 1)
        span = pool.table[p]
    if span == NULL:
        span = <NameWords *>xmalloc(count_sum(sizeof(NameWords), array_bytes(n, sizeof(uint64_t))))
        span.n = n
        span.hash = h
        memcpy(_words(span), words, array_bytes(n, sizeof(uint64_t)))
        pool.table[p] = span
        pool.count += 1
    omp_unset_lock(&pool.lock)
    return <uintptr_t>span | 1


cdef Names name_bit(NamePool *pool, int64_t f) noexcept nogil:
    cdef size_t n
    cdef uint64_t *words
    cdef Names result
    if f < 0:
        return 0
    if f < <int64_t>(8 * sizeof(Names) - 1):
        return <Names>2 << f
    n = <size_t>(f // 64 + 1)
    words = <uint64_t *>xcalloc(n, sizeof(uint64_t))
    words[n - 1] = <uint64_t>1 << (f % 64)
    result = intern_words(pool, words, n)
    free(words)
    return result


cdef Names _combine_names(NamePool *pool, Names a, Names b, int op) noexcept nogil:
    cdef size_t n, i
    cdef uint64_t x, y
    cdef uint64_t *words
    cdef Names result
    if not ((a | b) & 1):
        return (a | b) if op == 0 else ((a & b) if op == 1 else (a & ~b))
    if a == b:
        return 0 if op == 2 else a
    n = name_width(a)
    if op == 0 and name_width(b) > n:
        n = name_width(b)
    words = <uint64_t *>xmalloc_array(n, sizeof(uint64_t))
    for i in range(n):
        x = name_word(a, i)
        y = name_word(b, i)
        words[i] = (x | y) if op == 0 else ((x & y) if op == 1 else (x & ~y))
    result = intern_words(pool, words, n)
    free(words)
    return result


cdef Names names_union(NamePool *pool, Names a, Names b) noexcept nogil:
    return _combine_names(pool, a, b, 0)


cdef Names names_intersection(NamePool *pool, Names a, Names b) noexcept nogil:
    return _combine_names(pool, a, b, 1)


cdef Names names_difference(NamePool *pool, Names a, Names b) noexcept nogil:
    return _combine_names(pool, a, b, 2)


cdef Names *names_from_rows(NamePool *pool, const int64_t *data, int64_t n, int64_t width) noexcept nogil:
    cdef Names *sets = <Names *>xcalloc(n + 1, sizeof(Names))
    cdef int64_t i
    for i in range(n):
        sets[i] = intern_words(pool, <const uint64_t *>data + i * width, width)
    return sets


cdef int64_t mask_size(const int64_t *domsize, Names mask) noexcept nogil:
    cdef int64_t m = 1, f
    cdef size_t w
    cdef uint64_t bits
    for w in range(name_width(mask)):
        bits = name_word(mask, w)
        while bits:
            f = 64 * w + rwz_ctz(bits)
            m = count_product(m, domsize[f])
            bits &= bits - 1
    return m


cdef int64_t mask_offset(const int64_t *domsize, Names mask, const int64_t *digits) noexcept nogil:
    cdef int64_t index = 0, stride = 1, f
    cdef size_t w
    cdef uint64_t bits
    for w in range(name_width(mask)):
        bits = name_word(mask, w)
        while bits:
            f = 64 * w + rwz_ctz(bits)
            index = count_sum(index, count_product(digits[f], stride))
            stride = count_product(stride, domsize[f])
            bits &= bits - 1
    return index


cdef void mask_digits(const int64_t *domsize, Names mask, int64_t index, int64_t *digits) noexcept nogil:
    cdef int64_t f
    cdef size_t w
    cdef uint64_t bits
    for w in range(name_width(mask)):
        bits = name_word(mask, w)
        while bits:
            f = 64 * w + rwz_ctz(bits)
            digits[f] = index % domsize[f]
            index //= domsize[f]
            bits &= bits - 1


cdef void angular_integer(fmpz_t value, int64_t ell) noexcept nogil:
    fmpz_set_si(value, ell)
    fmpz_mul_ui(value, value, <ulong>ell + 1)
    fmpz_sub_ui(value, value, 2)


cdef object pylong_of_fmpz(const fmpz_t z):
    cdef fmpz_t magnitude
    cdef slong n, i
    cdef size_t j, size
    cdef ulong stack_limbs[16]
    cdef unsigned char stack_raw[128]
    cdef ulong *limbs
    cdef unsigned char *raw
    if fmpz_fits_si(z):
        return fmpz_get_si(z)
    n = fmpz_size(z)
    size = array_bytes(<size_t>n, sizeof(ulong))
    if n <= 16:
        limbs = &stack_limbs[0]
    else:
        limbs = <ulong *>xmalloc(size)
    if size <= 128:
        raw = &stack_raw[0]
    else:
        raw = <unsigned char *>xmalloc(size)
    fmpz_init(magnitude)
    try:
        fmpz_abs(magnitude, z)
        fmpz_get_ui_array(limbs, n, magnitude)
        for i in range(n):
            for j in range(sizeof(ulong)):
                raw[<size_t>i * sizeof(ulong) + j] = <unsigned char>(limbs[i] >> (8 * j))
        value = rwz_pylong_from_le_bytes(raw, size)
        return -value if fmpz_sgn(z) < 0 else value
    finally:
        fmpz_clear(magnitude)
        if limbs != &stack_limbs[0]:
            free(limbs)
        if raw != &stack_raw[0]:
            free(raw)


cdef int fmpz_of_pylong(fmpz_t z, object value) except 0:
    cdef size_t n, i, j, bits, size
    cdef ulong stack_limbs[16]
    cdef unsigned char stack_raw[128]
    cdef ulong *limbs
    cdef unsigned char *raw
    if not isinstance(value, int):
        raise TypeError("expected an integer")
    if LONG_MIN <= value <= LONG_MAX:
        fmpz_set_si(z, <slong>value)
        return 1
    magnitude = abs(value)
    bits = magnitude.bit_length()
    n = 1 + (bits - 1) // (sizeof(ulong) * 8)
    size = array_bytes(n, sizeof(ulong))
    if n <= 16:
        limbs = &stack_limbs[0]
    else:
        limbs = <ulong *>xmalloc(size)
    if size <= 128:
        raw = &stack_raw[0]
    else:
        raw = <unsigned char *>xmalloc(size)
    try:
        memset(raw, 0, size)
        if rwz_pylong_to_le_bytes(magnitude, raw, size) < 0:
            return 0
        for i in range(n):
            limbs[i] = 0
            for j in range(sizeof(ulong)):
                limbs[i] |= <ulong>raw[i * sizeof(ulong) + j] << (8 * j)
        fmpz_set_ui_array(z, limbs, <slong>n)
        if value < 0:
            fmpz_neg(z, z)
        return 1
    finally:
        if limbs != &stack_limbs[0]:
            free(limbs)
        if raw != &stack_raw[0]:
            free(raw)


cdef object encode_arb(arb_srcptr x):
    cdef fmpz_t man, exp, rman, rexp
    cdef arf_t radius
    if not arb_is_finite(x):
        raise ArithmeticError("nonfinite arithmetic in a coefficient")
    fmpz_init(man)
    fmpz_init(exp)
    fmpz_init(rman)
    fmpz_init(rexp)
    arf_init(radius)
    try:
        arf_get_fmpz_2exp(man, exp, arb_midref(x))
        arf_set_mag(radius, arb_radref(x))
        arf_get_fmpz_2exp(rman, rexp, radius)
        return pylong_of_fmpz(man), pylong_of_fmpz(exp), pylong_of_fmpz(rman), pylong_of_fmpz(rexp)
    finally:
        arf_clear(radius)
        fmpz_clear(man)
        fmpz_clear(exp)
        fmpz_clear(rman)
        fmpz_clear(rexp)


cdef object encode_jet(acb_srcptr jet, slong length):
    cdef slong j
    return [(encode_arb(acb_realref(jet + j)), encode_arb(acb_imagref(jet + j))) for j in range(length)]


cdef int decode_arb(arb_t x, object value) except 0:
    cdef fmpz v[4]
    cdef int j
    if not isinstance(value, tuple) or len(value) != 4:
        raise TypeError("a real ball is a (man, exp, rman, rexp) tuple")
    for j in range(4):
        fmpz_init(v + j)
    try:
        for j in range(4):
            fmpz_of_pylong(v + j, value[j])
        arb_set_fmpz_2exp(x, v, v + 1)
        if value[2].bit_length() <= MAG_BITS:
            mag_set_fmpz_2exp_fmpz_lower(arb_radref(x), v + 2, v + 3)
        else:
            mag_set_fmpz_2exp_fmpz(arb_radref(x), v + 2, v + 3)
    finally:
        for j in range(4):
            fmpz_clear(v + j)
    return 1


cdef int decode_acb(acb_t x, object pair) except 0:
    if not isinstance(pair, tuple) or len(pair) != 2:
        raise ValueError("a complex ball is a (re, im) pair")
    decode_arb(acb_realref(x), pair[0])
    decode_arb(acb_imagref(x), pair[1])
    return 1


cdef int decode_points(object points, acb_ptr k) except 0:
    cdef Py_ssize_t j
    for j in range(len(points)):
        decode_acb(k + j, points[j])
    return 1


cdef int put_int64(object table, const char *name, const int64_t *data, int64_t count) except 0:
    table[name.decode("ascii")] = PyBytes_FromStringAndSize(<const char *>data, count_product(count, sizeof(int64_t)))
    return 1


cdef class _BallView:
    def __dealloc__(self):
        free(self.dims)

    cdef void copy(self, acb_ptr out) noexcept nogil:
        cdef int64_t i, j, k, src
        if self.rank == 0:
            if self.count == 1:
                acb_set(out, self.owner.values + self.start)
            return
        for i in range(self.count):
            k = i
            src = self.start
            for j in range(self.rank - 1, -1, -1):
                src += (k % self.dims[j]) * self.strides[j]
                k //= self.dims[j]
            acb_set(out + i, self.owner.values + src)


cdef class NativeBalls:
    def __len__(self):
        return self.count

    def __getitem__(self, index):
        cdef int64_t i
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self.count))]
        i = index
        if i < 0:
            i += self.count
        if not 0 <= i < self.count:
            raise IndexError(index)
        return encode_arb(acb_realref(self.values + i)), encode_arb(acb_imagref(self.values + i))

    def __dealloc__(self):
        if self.values != NULL:
            _acb_vec_clear(self.values, self.count)

    cpdef bint is_zero_slice(self, int64_t start, int64_t length):
        if length <= 0:
            return True
        if start < 0 or length > self.count - start:
            raise IndexError("slice outside NativeBalls")
        return bool(_acb_vec_is_zero(self.values + start, length))

    def view(self, int64_t start, tuple shape, tuple axes):
        cdef _BallView v = _BallView.__new__(_BallView)
        cdef int64_t rank = len(shape), j, n = 1, axis
        if sorted(axes) != list(range(rank)):
            raise ValueError("tensor axes must be a permutation")
        v.dims = <int64_t *>xmalloc_array(count_product(2, rank) + 1, sizeof(int64_t))
        v.strides = v.dims + rank
        for j in range(rank - 1, -1, -1):
            axis = axes.index(j)
            v.dims[axis] = shape[j]
            if v.dims[axis] < 0:
                raise ValueError("negative tensor dimension")
            v.strides[axis] = n
            n = count_product(n, v.dims[axis])
        if start < 0 or start > self.count or n > self.count - start:
            raise IndexError("tensor outside its NativeBalls vector")
        v.owner, v.start, v.count, v.rank = self, start, n, rank
        return v


cdef NativeBalls take_balls(acb_ptr *values, int64_t count):
    cdef NativeBalls owner = NativeBalls.__new__(NativeBalls)
    owner.values, owner.count = values[0], count
    values[0] = NULL
    return owner


cdef int64_t _EMPTY_I64 = 0
cdef uint8_t _EMPTY_U8 = 0


cdef class TableSet:
    def __dealloc__(self):
        self.views.release_all()

    cdef Py_buffer *pin_buffer(self, object obj, int flags) except NULL:
        cdef Py_buffer *view = self.views.push_empty()
        try:
            PyObject_GetBuffer(obj, view, flags)
        except:
            self.views.pop_back()
            raise
        return view

    cdef void unpin_last(self, bint release) noexcept:
        if release:
            self.views.pop_and_release()
        else:
            self.views.pop_back()

    cdef const int64_t *i64(self, object tables, const char *name, int64_t *count=NULL) except NULL:
        cdef str key = name.decode("ascii")
        cdef object raw = tables[key]
        cdef Py_buffer *view
        if isinstance(raw, (bytes, bytearray, memoryview)):
            view = self.pin_buffer(raw, PyBUF_C_CONTIGUOUS)
            if view.len % sizeof(int64_t):
                self.unpin_last(True)
                raise TypeError(f"table {key} byte length is not a multiple of 8")
            if view.len == 0:
                if count != NULL:
                    count[0] = 0
                return &_EMPTY_I64
            if (<uintptr_t>view.buf) % sizeof(int64_t) != 0:
                self.unpin_last(True)
                raw = np.frombuffer(raw, dtype=np.int64).copy()
                view = self.pin_buffer(raw, PyBUF_C_CONTIGUOUS)
            if count != NULL:
                count[0] = view.len // sizeof(int64_t)
            return <const int64_t *>view.buf
        if (not isinstance(raw, np.ndarray) or not raw.flags.c_contiguous or not raw.flags.aligned
                or raw.itemsize != 8 or raw.dtype.kind not in ("i", "u") or not raw.dtype.isnative):
            raw = np.ascontiguousarray(raw, dtype=np.int64)
        view = self.pin_buffer(raw, PyBUF_C_CONTIGUOUS)
        if count != NULL:
            count[0] = view.len // sizeof(int64_t)
        return <const int64_t *>view.buf if view.len else &_EMPTY_I64

    cdef const uint8_t *u8(self, object tables, const char *name, int64_t *count=NULL) except NULL:
        cdef str key = name.decode("ascii")
        cdef object raw = tables[key]
        cdef Py_buffer *view
        if not isinstance(raw, (bytes, bytearray)):
            raw = np.ascontiguousarray(raw, dtype=np.uint8)
        view = self.pin_buffer(raw, PyBUF_C_CONTIGUOUS)
        if count != NULL:
            count[0] = view.len
        return <const uint8_t *>view.buf if view.len else &_EMPTY_U8
