from libc.stddef cimport size_t

cdef extern from *:
    """
    #include <flint/flint.h>
    #if __FLINT_RELEASE != 30600
    #error "RWZ numerical extensions require FLINT 3.6.0 (__FLINT_RELEASE == 30600)"
    #endif
    """

cdef extern from "flint/flint.h" nogil:
    ctypedef signed long slong
    ctypedef unsigned long ulong
    void *flint_malloc(size_t)
    void *flint_realloc(void *, size_t)
    void flint_free(void *)

cdef extern from "flint/fmpz.h" nogil:
    ctypedef slong fmpz
    ctypedef fmpz fmpz_t[1]
    void fmpz_init(fmpz_t)
    void fmpz_clear(fmpz_t)
    void fmpz_abs(fmpz_t, const fmpz_t)
    void fmpz_neg(fmpz_t, const fmpz_t)
    int fmpz_fits_si(const fmpz_t)
    slong fmpz_get_si(const fmpz_t)
    int fmpz_sgn(const fmpz_t)
    slong fmpz_size(const fmpz_t)
    size_t fmpz_bits(const fmpz_t)
    void fmpz_get_ui_array(ulong *, slong, const fmpz_t)
    void fmpz_set_ui_array(fmpz_t, const ulong *, slong)
    void fmpz_set_si(fmpz_t, slong)
    void fmpz_set_ui(fmpz_t, ulong)
    int fmpz_set_str(fmpz_t, const char *, int)
    void fmpz_mul_ui(fmpz_t, const fmpz_t, ulong)
    void fmpz_sub_ui(fmpz_t, const fmpz_t, ulong)
    void fmpz_add(fmpz_t, const fmpz_t, const fmpz_t)
    void fmpz_add_ui(fmpz_t, const fmpz_t, ulong)
    void fmpz_addmul_ui(fmpz_t, const fmpz_t, ulong)
    void fmpz_bin_uiui(fmpz_t, ulong, ulong)

cdef extern from "flint/fmpq.h" nogil:
    ctypedef struct fmpq:
        pass
    ctypedef fmpq fmpq_t[1]
    void fmpq_init(fmpq_t)
    void fmpq_clear(fmpq_t)
    void fmpq_zero(fmpq_t)
    void fmpq_one(fmpq_t)
    int fmpq_is_zero(const fmpq_t)
    void fmpq_pow_si(fmpq_t, const fmpq_t, slong)
    void fmpq_mul_fmpz(fmpq_t, const fmpq_t, const fmpz_t)
    void fmpq_sub(fmpq_t, const fmpq_t, const fmpq_t)
    void fmpq_neg(fmpq_t, const fmpq_t)

cdef extern from "flint/mag.h" nogil:
    ctypedef struct mag_struct:
        pass
    ctypedef mag_struct mag_t[1]
    int MAG_BITS
    void mag_set_fmpz_2exp_fmpz(mag_t, const fmpz_t, const fmpz_t)
    void mag_set_fmpz_2exp_fmpz_lower(mag_t, const fmpz_t, const fmpz_t)
    void mag_init(mag_t)
    void mag_clear(mag_t)
    void mag_zero(mag_t)
    void mag_hypot(mag_t, const mag_t, const mag_t)
    int mag_cmp(const mag_struct *, const mag_struct *)
    int mag_is_zero(const mag_struct *)
    void mag_max(mag_struct *, const mag_struct *, const mag_struct *)
    void mag_mul(mag_struct *, const mag_struct *, const mag_struct *)
    void mag_mul_lower(mag_struct *, const mag_struct *, const mag_struct *)
    void mag_div(mag_struct *, const mag_struct *, const mag_struct *)
    int mag_is_inf(const mag_struct *)

cdef extern from "flint/arf.h" nogil:
    ctypedef struct arf_struct:
        pass
    ctypedef arf_struct arf_t[1]
    void arf_init(arf_t)
    void arf_clear(arf_t)
    void arf_get_fmpz_2exp(fmpz_t, fmpz_t, const arf_t)
    void arf_set_mag(arf_t, const mag_t)

cdef extern from "flint/arb.h" nogil:
    ctypedef struct arb_struct:
        pass
    ctypedef arb_struct arb_t[1]
    ctypedef arb_struct *arb_ptr
    ctypedef const arb_struct *arb_srcptr
    arb_ptr _arb_vec_init(slong)
    void _arb_vec_clear(arb_ptr, slong)
    arf_struct *arb_midref(arb_srcptr)
    mag_struct *arb_radref(arb_srcptr)
    int arb_is_finite(arb_srcptr)
    void arb_init(arb_t)
    void arb_clear(arb_t)
    void arb_zero(arb_t)
    void arb_set(arb_t, const arb_t)
    void arb_set_fmpz(arb_t, const fmpz_t)
    void arb_set_fmpz_2exp(arb_t, const fmpz_t, const fmpz_t)
    void arb_fmpz_div_fmpz(arb_t, const fmpz_t, const fmpz_t, slong)
    void arb_mul_2exp_si(arb_t, const arb_t, slong)

cdef extern from "flint/acb.h" nogil:
    ctypedef struct acb_struct:
        pass
    ctypedef acb_struct acb_t[1]
    ctypedef acb_struct *acb_ptr
    ctypedef const acb_struct *acb_srcptr
    acb_ptr _acb_vec_init(slong)
    void _acb_vec_clear(acb_ptr, slong)
    void _acb_vec_set(acb_ptr, acb_srcptr, slong)
    void _acb_vec_swap(acb_ptr, acb_ptr, slong)
    int _acb_vec_is_zero(acb_srcptr, slong)
    void _acb_vec_zero(acb_ptr, slong)
    void _acb_vec_add(acb_ptr, acb_srcptr, acb_srcptr, slong, slong)
    void _acb_vec_sub(acb_ptr, acb_srcptr, acb_srcptr, slong, slong)
    void _acb_vec_scalar_mul(acb_ptr, acb_srcptr, slong, acb_srcptr, slong)
    void _acb_vec_scalar_addmul(acb_ptr, acb_srcptr, slong, acb_srcptr, slong)
    void _acb_vec_scalar_submul(acb_ptr, acb_srcptr, slong, acb_srcptr, slong)
    arb_ptr acb_realref(const acb_t)
    arb_ptr acb_imagref(const acb_t)
    void acb_init(acb_t)
    void acb_clear(acb_t)
    void acb_zero(acb_t)
    void acb_one(acb_t)
    int acb_is_zero(const acb_t)
    void acb_set(acb_t, const acb_t)
    void acb_set_round(acb_t, const acb_t, slong)
    void acb_get_mid(acb_t, const acb_t)
    void acb_swap(acb_t, acb_t)
    void acb_set_si(acb_t, slong)
    void acb_set_fmpz(acb_t, const fmpz_t)
    void acb_set_fmpq(acb_t, const fmpq_t, slong)
    void acb_neg(acb_t, const acb_t)
    void acb_add(acb_t, const acb_t, const acb_t, slong)
    void acb_sub(acb_t, const acb_t, const acb_t, slong)
    void acb_mul(acb_t, const acb_t, const acb_t, slong)
    void acb_div(acb_t, const acb_t, const acb_t, slong)
    void acb_addmul(acb_t, const acb_t, const acb_t, slong)
    void acb_sqr(acb_t, const acb_t, slong)
    void acb_inv(acb_t, const acb_t, slong)
    void acb_mul_si(acb_t, const acb_t, slong, slong)
    void acb_div_ui(acb_t, const acb_t, ulong, slong)
    void acb_add_ui(acb_t, const acb_t, ulong, slong)
    void acb_sub_ui(acb_t, const acb_t, ulong, slong)
    void acb_mul_2exp_si(acb_t, const acb_t, slong)
    void acb_get_mag(mag_t, const acb_t)
    void acb_get_mag_lower(mag_struct *, acb_srcptr)
    int acb_is_finite(acb_srcptr)
    void acb_dot(acb_t, const acb_t, int, acb_srcptr, slong, acb_srcptr, slong, slong, slong)
