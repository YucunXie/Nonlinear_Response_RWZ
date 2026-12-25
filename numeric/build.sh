#!/bin/bash
set -euo pipefail

NUM_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
REPO_DIR=$(dirname "$NUM_DIR")

PY=${PY:-python3}
CXX=${CXX:-c++}

INCLUDE=$("$PY" -c 'import sysconfig; print(sysconfig.get_path("include"))')
NP_INCLUDE=$("$PY" -c 'import numpy as np; print(np.get_include())')
SUFFIX=$("$PY" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')

INC_FLAGS=(-I"$INCLUDE" -I"$NP_INCLUDE" -I"$REPO_DIR")
LIB_DIRS=()

add_prefix() {
    local prefix=$1
    [[ -z "$prefix" || ! -d "$prefix" ]] && return 0
    prefix=$(cd "$prefix" && pwd -P)
    [[ -d "$prefix/include" ]] && INC_FLAGS+=(-I"$prefix/include")
    [[ -d "$prefix/lib" ]] && LIB_DIRS+=("$prefix/lib")
    [[ -d "$prefix/lib64" ]] && LIB_DIRS+=("$prefix/lib64")
    return 0
}

add_prefix "${FLINT:-}"
add_prefix "${MPFR:-}"
add_prefix "${GMP:-}"

EXTRA_LIST=()
if [[ -n "${EXTRA_LIBDIRS:-}" ]]; then
    IFS=: read -ra EXTRA_LIST <<< "$EXTRA_LIBDIRS"
fi
for dir in ${EXTRA_LIST[@]+"${EXTRA_LIST[@]}"}; do
    [[ -n "$dir" ]] && LIB_DIRS+=("$dir")
done

SHARED=(-shared)
OMP_CFLAGS=(-fopenmp)
OMP_LDFLAGS=(-fopenmp)
if [[ $(uname -s) == Darwin ]]; then
    SHARED=(-bundle -undefined dynamic_lookup)
    if "$CXX" --version 2>&1 | grep -qi clang; then
        add_prefix "${LIBOMP:-}"
        OMP_CFLAGS=(-Xpreprocessor -fopenmp)
        OMP_LDFLAGS=(-lomp)
    fi
fi

RPATH_FLAGS=()
for dir in ${LIB_DIRS[@]+"${LIB_DIRS[@]}"}; do
    [[ -d "$dir" ]] && dir=$(cd "$dir" && pwd -P)
    RPATH_FLAGS+=(-L"$dir" -Wl,-rpath,"$dir")
done
if [[ ${#RPATH_FLAGS[@]} -gt 0 && $(uname -s) != Darwin ]]; then
    RPATH_FLAGS+=(-Wl,--disable-new-dtags)
fi

EXTRA_FLAGS=()
USER_CPPFLAGS=()
USER_CXXFLAGS=()
USER_LDFLAGS=()
[[ -n "${EXTRA_CFLAGS:-}" ]] && read -ra EXTRA_FLAGS <<< "$EXTRA_CFLAGS"
[[ -n "${CPPFLAGS:-}" ]] && read -ra USER_CPPFLAGS <<< "$CPPFLAGS"
[[ -n "${CXXFLAGS:-}" ]] && read -ra USER_CXXFLAGS <<< "$CXXFLAGS"
[[ -n "${LDFLAGS:-}" ]] && read -ra USER_LDFLAGS <<< "$LDFLAGS"

CACHE_DIR="$NUM_DIR/.build_cache"
mkdir -p "$CACHE_DIR"

compile_ext() {
    local mod=$1
    local pkg_mod="numeric.$mod"
    local src="$NUM_DIR/$mod.pyx"
    local target="$NUM_DIR/$mod$SUFFIX"
    local stamp="$CACHE_DIR/$pkg_mod.sha256"
    local digest
    digest=$("$PY" - "$src" "$NUM_DIR/flint_api.pxd" "$NUM_DIR/_common.pxd" "$NUM_DIR/_evaluator.pxd" \
        "$CXX" "$SUFFIX" "${INC_FLAGS[*]}" "${OMP_CFLAGS[*]}" "${OMP_LDFLAGS[*]}" "${RPATH_FLAGS[*]}" \
        "${EXTRA_CFLAGS:-}" "${CPPFLAGS:-}" "${CXXFLAGS:-}" "${LDFLAGS:-}" <<'PY'
import hashlib, sys
from pathlib import Path
import Cython
h = hashlib.sha256()
for path in sys.argv[1:5]:
    h.update(Path(path).read_bytes())
for arg in (*sys.argv[5:], sys.version, Cython.__version__):
    h.update(arg.encode())
    h.update(b"\0")
print(h.hexdigest())
PY
)
    if [[ -f "$target" && -f "$stamp" && "$(<"$stamp")" == "$digest" ]]; then
        return 0
    fi
    local cpp_file="$CACHE_DIR/$pkg_mod.cpp"
    local tmp_so="$NUM_DIR/.tmp.$mod.$$$SUFFIX"
    "$PY" -m cython -3 --cplus --working "$REPO_DIR" --module-name "$pkg_mod" -o "$cpp_file" "$src"
    "$CXX" -O3 -std=c++17 -fPIC -Wall -Wextra -Wno-unused-parameter -Wno-unreachable-code \
        "${INC_FLAGS[@]}" "${OMP_CFLAGS[@]}" \
        ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"} ${USER_CPPFLAGS[@]+"${USER_CPPFLAGS[@]}"} ${USER_CXXFLAGS[@]+"${USER_CXXFLAGS[@]}"} \
        "${SHARED[@]}" "$cpp_file" -o "$tmp_so" \
        ${RPATH_FLAGS[@]+"${RPATH_FLAGS[@]}"} "${OMP_LDFLAGS[@]}" -lflint -lmpfr -lgmp ${USER_LDFLAGS[@]+"${USER_LDFLAGS[@]}"}
    chmod +rx "$tmp_so"
    mv -f "$tmp_so" "$target"
    printf '%s\n' "$digest" > "$stamp"
}

pids=()
for mod in _common _evaluator _completion _classes _engine; do
    compile_ext "$mod" &
    pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=$?
done
exit "$status"
