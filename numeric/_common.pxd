# distutils: language = c++
from cpython.buffer cimport Py_buffer
from libc.stddef cimport size_t
from libc.stdint cimport int64_t, uint8_t, uint32_t, uint64_t, uintptr_t
from openmp cimport omp_lock_t

from numeric.flint_api cimport acb_ptr, acb_srcptr, acb_t, arb_ptr, arb_srcptr, arb_t, fmpz_t, slong

cdef extern from * nogil:
    """
    #include <atomic>
    #include <cstdio>
    #include <cstdlib>
    #include <cstring>
    #include <deque>
    #include <limits>
    #include <mutex>
    #include <string>
    #include <vector>

    static inline int rwz_popcount(uint64_t x) noexcept {
        return __builtin_popcountll(x);
    }
    static inline int rwz_ctz(uint64_t x) noexcept {
        return __builtin_ctzll(x);
    }
    static inline uint64_t rwz_atomic_or(uint64_t *dst, uint64_t mask) noexcept {
        return __atomic_fetch_or(dst, mask, __ATOMIC_SEQ_CST);
    }
    static inline int64_t rwz_atomic_add(int64_t *dst, int64_t val) noexcept {
        return __atomic_fetch_add(dst, val, __ATOMIC_RELAXED);
    }
    static inline int64_t round_up_64(int64_t count, size_t elem_size) noexcept {
        int64_t per_line = 64 / static_cast<int64_t>(elem_size);
        int64_t n = count > 0 ? count : 1;
        if (per_line <= 1) return n;
        return ((n + per_line - 1) / per_line) * per_line;
    }

    [[noreturn]] static inline void rwz_abort(const char *msg) noexcept {
        std::fprintf(stderr, "rwz fatal error: %s\\n", msg);
        std::abort();
    }

    static inline int64_t count_product(int64_t a, int64_t b) noexcept {
        if (a < 0 || b < 0 || (a > 0 && b > std::numeric_limits<int64_t>::max() / a)) {
            rwz_abort("array exceeds the FLINT index range");
        }
        return a * b;
    }

    static inline int64_t count_sum(int64_t a, int64_t b) noexcept {
        if (b > 0 && a > std::numeric_limits<int64_t>::max() - b) {
            rwz_abort("array exceeds the FLINT index range");
        }
        return a + b;
    }

    static inline size_t array_bytes(size_t count, size_t size) noexcept {
        if (count && size > std::numeric_limits<size_t>::max() / count) {
            rwz_abort("array exceeds addressable storage");
        }
        return count * size;
    }

    static inline void *xmalloc(size_t size) noexcept {
        void *p = std::malloc(size ? size : 1);
        if (!p) rwz_abort("numerical kernel out of memory");
        return p;
    }

    static inline void *xcalloc(size_t count, size_t size) noexcept {
        array_bytes(count, size);
        void *p = std::calloc(count ? count : 1, size ? size : 1);
        if (!p) rwz_abort("numerical kernel out of memory");
        return p;
    }

    static inline void *xrealloc(void *ptr, size_t size) noexcept {
        void *p = std::realloc(ptr, size ? size : 1);
        if (!p) rwz_abort("numerical kernel out of memory");
        return p;
    }

    static inline void *xmalloc_array(size_t count, size_t size) noexcept {
        return xmalloc(array_bytes(count, size));
    }

    static inline void *xrealloc_array(void *ptr, size_t count, size_t size) noexcept {
        return xrealloc(ptr, array_bytes(count, size));
    }

    struct Key4 {
        int64_t a, b, c, d;
        bool operator==(const Key4 &o) const noexcept {
            return a == o.a && b == o.b && c == o.c && d == o.d;
        }
    };

    struct FlatSlot4 {
        Key4 key;
        int64_t val;
        uint8_t used;
    };

    class FlatMap4 {
    public:
        std::vector<FlatSlot4> slots;
        int64_t count = 0;

        FlatMap4() = default;

        static inline uint64_t hash_key(const Key4 &k) noexcept {
            uint64_t h = (static_cast<uint64_t>(k.a) * 0x9E3779B97F4A7C15ULL)
                       ^ ((static_cast<uint64_t>(k.b) + 0x632BE59BD9B4E019ULL) * 0xC2B2AE3D27D4EB4FULL);
            h ^= static_cast<uint64_t>(k.c) * 0x165667B19E3779F9ULL;
            h ^= static_cast<uint64_t>(k.d) * 0x27D4EB2F165667C5ULL;
            h ^= h >> 31;
            h *= 0xBF58476D1CE4E5B9ULL;
            return h ^ (h >> 29);
        }

        void init(int64_t cap = 64) noexcept {
            int64_t c = 16;
            while (c < cap) c *= 2;
            slots.assign(static_cast<size_t>(c), FlatSlot4{{0, 0, 0, 0}, 0, 0});
            count = 0;
        }

        void reset() noexcept {
            if (count && !slots.empty()) {
                std::memset(slots.data(), 0, slots.size() * sizeof(FlatSlot4));
                count = 0;
            }
        }

        void clear() noexcept {
            std::vector<FlatSlot4>().swap(slots);
            count = 0;
        }

        int64_t capacity() const noexcept { return static_cast<int64_t>(slots.size()); }
        bool slot_used(int64_t i) const noexcept { return slots[static_cast<size_t>(i)].used != 0; }
        Key4 slot_key(int64_t i) const noexcept { return slots[static_cast<size_t>(i)].key; }
        int64_t slot_val(int64_t i) const noexcept { return slots[static_cast<size_t>(i)].val; }

        int64_t get(int64_t a, int64_t b = 0, int64_t c = 0, int64_t d = 0) const noexcept {
            if (slots.empty() || !count) return -1;
            Key4 k{a, b, c, d};
            uint64_t mask = slots.size() - 1;
            uint64_t pos = hash_key(k) & mask;
            while (slots[pos].used) {
                if (slots[pos].key == k) return slots[pos].val;
                pos = (pos + 1) & mask;
            }
            return -1;
        }

        void put(int64_t a, int64_t b, int64_t c, int64_t d, int64_t val) noexcept {
            if (slots.empty()) init(64);
            if (2 * (count + 1) > static_cast<int64_t>(slots.size())) {
                size_t new_cap = slots.size() * 2;
                std::vector<FlatSlot4> grown(new_cap, FlatSlot4{{0, 0, 0, 0}, 0, 0});
                uint64_t nmask = new_cap - 1;
                for (const auto &s : slots) {
                    if (s.used) {
                        uint64_t p = hash_key(s.key) & nmask;
                        while (grown[p].used) p = (p + 1) & nmask;
                        grown[p] = s;
                    }
                }
                slots.swap(grown);
            }
            Key4 k{a, b, c, d};
            uint64_t mask = slots.size() - 1;
            uint64_t pos = hash_key(k) & mask;
            while (slots[pos].used && !(slots[pos].key == k)) {
                pos = (pos + 1) & mask;
            }
            if (!slots[pos].used) {
                slots[pos].used = 1;
                slots[pos].key = k;
                count += 1;
            }
            slots[pos].val = val;
        }
    };

    class SpanPool {
    public:
        std::vector<int64_t> data;
        std::vector<int64_t> starts;
        std::vector<int64_t> lengths;
        std::vector<int64_t> table;

        SpanPool() = default;

        static inline uint64_t hash_span(const int64_t *p, int64_t n) noexcept {
            uint64_t h = 1469598103934665603ULL ^ static_cast<uint64_t>(n);
            for (int64_t i = 0; i < n; ++i) {
                h ^= static_cast<uint64_t>(p[i]);
                h *= 1099511628211ULL;
                h ^= h >> 29;
            }
            return h;
        }

        int64_t count() const noexcept { return static_cast<int64_t>(starts.size()); }
        const int64_t *ptr(int64_t id) const noexcept { return data.data() + starts[static_cast<size_t>(id)]; }

        int64_t intern(const int64_t *p, int64_t n) noexcept {
            if (2 * (starts.size() + 1) > table.size()) {
                size_t cap = table.empty() ? 1024 : table.size() * 2;
                table.assign(cap, -1);
                uint64_t mask = cap - 1;
                for (size_t j = 0; j < starts.size(); ++j) {
                    uint64_t h = hash_span(data.data() + starts[j], lengths[j]) & mask;
                    while (table[h] >= 0) h = (h + 1) & mask;
                    table[h] = static_cast<int64_t>(j);
                }
            }
            uint64_t mask = table.size() - 1;
            uint64_t h = hash_span(p, n) & mask;
            while (table[h] >= 0) {
                int64_t id = table[h];
                if (lengths[static_cast<size_t>(id)] == n &&
                    (n == 0 || std::memcmp(data.data() + starts[static_cast<size_t>(id)], p, static_cast<size_t>(n) * sizeof(int64_t)) == 0)) {
                    return id;
                }
                h = (h + 1) & mask;
            }
            int64_t id = static_cast<int64_t>(starts.size());
            starts.push_back(static_cast<int64_t>(data.size()));
            lengths.push_back(n);
            if (n > 0) data.insert(data.end(), p, p + n);
            table[h] = id;
            return id;
        }
    };

    class ThreadError {
    public:
        std::atomic<bool> flag{false};
        std::mutex mtx;
        std::string msg;

        bool failed() const noexcept {
            return flag.load(std::memory_order_acquire);
        }

        void set(const char *fmt, long a = 0, long b = 0, long c = 0, long d = 0) noexcept {
            if (failed()) return;
            std::lock_guard<std::mutex> g(mtx);
            if (!flag.load(std::memory_order_relaxed)) {
                char buf[512];
                std::snprintf(buf, sizeof(buf), fmt, a, b, c, d);
                msg.assign(buf);
                flag.store(true, std::memory_order_release);
            }
        }

        void set_WithStr(const char *what, long a, long b, long c, const char *end_name) noexcept {
            if (failed()) return;
            std::lock_guard<std::mutex> g(mtx);
            if (!flag.load(std::memory_order_relaxed)) {
                char buf[512];
                std::snprintf(buf, sizeof(buf), "%s read at power %ld outside its range %ld..%ld (%s)",
                              what, a, b, c, end_name);
                msg.assign(buf);
                flag.store(true, std::memory_order_release);
            }
        }

        const char *c_str() const noexcept {
            return msg.c_str();
        }
    };

    class BufferList {
    public:
        std::deque<Py_buffer> views;

        Py_buffer *push_empty() noexcept {
            views.emplace_back();
            return &views.back();
        }
        void pop_back() noexcept {
            views.pop_back();
        }
        void pop_and_release() noexcept {
            PyBuffer_Release(&views.back());
            views.pop_back();
        }
        void release_all() noexcept {
            for (auto &v : views) {
                PyBuffer_Release(&v);
            }
            views.clear();
        }
    };
    """
    int rwz_popcount(uint64_t) noexcept
    int rwz_ctz(uint64_t) noexcept
    uint64_t rwz_atomic_or(uint64_t *, uint64_t) noexcept
    int64_t rwz_atomic_add(int64_t *, int64_t) noexcept
    int64_t round_up_64(int64_t, size_t) noexcept
    int64_t count_product(int64_t, int64_t) noexcept
    int64_t count_sum(int64_t, int64_t) noexcept
    size_t array_bytes(size_t, size_t) noexcept
    void *xmalloc(size_t) noexcept
    void *xcalloc(size_t, size_t) noexcept
    void *xrealloc(void *, size_t) noexcept
    void *xmalloc_array(size_t, size_t) noexcept
    void *xrealloc_array(void *, size_t, size_t) noexcept

    cdef cppclass Key4:
        int64_t a, b, c, d

    cdef cppclass FlatMap4:
        int64_t count
        FlatMap4() noexcept
        void init(int64_t) noexcept
        void reset() noexcept
        void clear() noexcept
        int64_t capacity() noexcept
        bint slot_used(int64_t) noexcept
        Key4 slot_key(int64_t) noexcept
        int64_t slot_val(int64_t) noexcept
        int64_t get(int64_t, int64_t, int64_t, int64_t) noexcept
        void put(int64_t, int64_t, int64_t, int64_t, int64_t) noexcept

    cdef cppclass SpanPool:
        SpanPool() noexcept
        int64_t count() noexcept
        const int64_t *ptr(int64_t) noexcept
        int64_t intern(const int64_t *, int64_t) noexcept

    cdef cppclass ThreadError:
        bint failed() noexcept
        void set(const char *, long, long, long, long) noexcept
        void set_WithStr(const char *, long, long, long, const char *) noexcept
        const char *c_str() noexcept

    cdef cppclass BufferList:
        Py_buffer *push_empty() noexcept
        void pop_back() noexcept
        void pop_and_release() noexcept
        void release_all() noexcept


ctypedef uintptr_t Names

ctypedef struct NameWords:
    size_t n
    uint64_t hash

ctypedef struct NamePool:
    NameWords **table
    size_t capacity
    size_t count
    omp_lock_t lock
    bint lock_init

ctypedef struct BindingRows:
    int64_t count
    int64_t *index


cdef class _BallView:
    cdef public NativeBalls owner
    cdef int64_t start, count, rank
    cdef int64_t *dims
    cdef int64_t *strides
    cdef void copy(self, acb_ptr out) noexcept nogil


cdef class NativeBalls:
    cdef acb_ptr values
    cdef int64_t count
    cpdef bint is_zero_slice(self, int64_t start, int64_t length)


cdef NativeBalls take_balls(acb_ptr *values, int64_t count)


cdef class TableSet:
    cdef BufferList views
    cdef Py_buffer *pin_buffer(self, object obj, int flags) except NULL
    cdef void unpin_last(self, bint release) noexcept
    cdef const int64_t *i64(self, object tables, const char *name, int64_t *count=*) except NULL
    cdef const uint8_t *u8(self, object tables, const char *name, int64_t *count=*) except NULL


cdef acb_ptr acb_vec_alloc(int64_t count) noexcept nogil
cdef int64_t word_count(int64_t n) noexcept nogil
cdef int64_t binding_index(const BindingRows *rows, int64_t rank) noexcept nogil
cdef int64_t binding_rank(const BindingRows *rows, int64_t index) noexcept nogil
cdef int int64_row_order(const void *a, const void *b) noexcept nogil

cdef void names_init(NamePool *pool) noexcept nogil
cdef void names_clear(NamePool *pool) noexcept nogil
cdef size_t name_width(Names mask) noexcept nogil
cdef uint64_t name_word(Names mask, size_t i) noexcept nogil
cdef int has_name(Names mask, int64_t i) noexcept nogil
cdef Names intern_words(NamePool *pool, const uint64_t *words, size_t n) noexcept nogil
cdef Names name_bit(NamePool *pool, int64_t f) noexcept nogil
cdef Names names_union(NamePool *pool, Names a, Names b) noexcept nogil
cdef Names names_intersection(NamePool *pool, Names a, Names b) noexcept nogil
cdef Names names_difference(NamePool *pool, Names a, Names b) noexcept nogil
cdef Names *names_from_rows(NamePool *pool, const int64_t *data, int64_t n, int64_t width) noexcept nogil

cdef int64_t mask_size(const int64_t *domsize, Names mask) noexcept nogil
cdef int64_t mask_offset(const int64_t *domsize, Names mask, const int64_t *digits) noexcept nogil
cdef void mask_digits(const int64_t *domsize, Names mask, int64_t index, int64_t *digits) noexcept nogil
cdef void angular_integer(fmpz_t value, int64_t ell) noexcept nogil

cdef object pylong_of_fmpz(const fmpz_t z)
cdef object encode_arb(arb_srcptr x)
cdef object encode_jet(acb_srcptr jet, slong length)
cdef int decode_acb(acb_t x, object pair) except 0
cdef int decode_points(object points, acb_ptr k) except 0
cdef int put_int64(object table, const char *name, const int64_t *data, int64_t count) except 0
