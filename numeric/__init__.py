from operator import index as integer_index

MARGIN = 3
DEFAULT_THREADS = 4


def exact_integer(value, label):
    if isinstance(value, bool):
        raise ValueError(f"{label} must be an exact integer")
    try:
        return integer_index(value)
    except TypeError:
        raise ValueError(f"{label} must be an exact integer") from None


def thread_count(threads):
    if threads is None:
        return DEFAULT_THREADS
    threads = exact_integer(threads, "threads")
    if not 1 <= threads <= 64:
        raise ValueError("threads must be between 1 and 64")
    return threads


def require_scattering_frequency(nu_real, nu_imag, label="Scattering parent"):
    if nu_real != 0 or nu_imag == 0:
        raise ValueError(f"{label} needs a nonzero real omega (iw.real = 0 and iw.imag != 0)")
