"""The compiled sparse Cholesky solver of the PolytopeSampler, loaded through ctypes.

The sampler of :func:`~raven_toolbox.analysis.crhmc.sample_crhmc` needs one numerical
kernel that is not available in numpy or scipy: the factorisation of ``A diag(w) A'`` in
double precision with a double-double fallback for the lanes whose accuracy estimate
is above a threshold. The kernel is compiled from the C++ source of the PolytopeSampler
solver (the same source as the MATLAB mex files) into shared libraries with a plain C
interface (``polytope_solver_c.h``). This module finds and loads the libraries
(:func:`load_library`) and wraps a factorisation in :class:`Solver`, whose methods follow
the ``MexSolver`` class of the MATLAB package.

Library files
-------------
A bundle holds ``libpolytopesolver{0,1,4}`` (AVX2 and FMA) and ``libpolytopesolver{0,1,4}SSE``
(any x86 processor), with the extension of the platform. The number is the SIMD length of
the file: 0 is a single system, 4 factorises four systems (lanes) that share the sparsity
pattern at once. The file is chosen by the processor: the SSE file is loaded first, its detection
function decides whether the AVX2 file can run, and the AVX2 file is loaded only then. On Apple
silicon the bundle has the plain files only.

Two builds exist. ``serial`` is available on every platform; ``openmp`` runs the double-double
lanes in parallel threads and exists for Linux on x86_64. Both give the same numbers bit by bit.

Where the files come from, in this order:

1. the folder in the environment variable :data:`ENV_SOLVER_DIR`. It holds the bundle ZIP files
   (``polytopesolver-<version>-<platform>.zip`` and ``polytopesolver-openmp-<version>-<platform>.zip``),
   or the unpacked files in the sub-folders ``serial`` and ``openmp``;
2. the bundles ``polytopesolver`` and ``polytopesolver-openmp`` of the binary registry (the
   toolbox-assets manifest), downloaded into the cache of :mod:`raven_toolbox.binaries`
   unless ``RAVEN_PYTHON_AUTOFETCH`` switches downloads off.
"""
from __future__ import annotations

import atexit
import ctypes
import os
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

from raven_toolbox import binaries

__all__ = [
    "ENV_SOLVER_DIR",
    "Library",
    "PolytopeSolverError",
    "Solver",
    "SolverNotAvailable",
    "load_library",
]

#: Environment variable with a folder that replaces the download of the solver files.
ENV_SOLVER_DIR = "RAVEN_PYTHON_POLYTOPESOLVER"

#: Version of the C interface (``polytope_solver_abi_version``) that this module speaks.
ABI_VERSION = 1

_BUNDLES = {"serial": "polytopesolver", "openmp": "polytopesolver-openmp"}
_I64 = ctypes.c_int64
_P_I64 = ctypes.POINTER(ctypes.c_int64)
_P_DBL = ctypes.POINTER(ctypes.c_double)
_ERR_LEN = 512
# functions that return an error code but take no message buffer
_NO_MESSAGE = ("dims", "get_decompose_count", "set_threads", "get_threads")

CPU_FEATURES = (
    "SSE", "SSE2", "SSE3", "SSE41", "SSE42", "AVX", "AVX2", "FMA", "AVX512F", "OS_AVX", "OS_AVX512",
)


class PolytopeSolverError(RuntimeError):
    """An error reported by the solver library (``code`` is the error code of the C interface)."""

    def __init__(self, code: int, message: str):
        super().__init__(f"{message} (code {code})")
        self.code = code
        self.message = message


class SolverNotAvailable(RuntimeError):
    """The solver files for this platform are missing or cannot be loaded."""


# libgomp is not fork-safe: a process forked after the parent has loaded an OpenMP build would hang in its first
# parallel region. A forked child therefore loads the serial build (see ``load_library``).
_openmp_loaded = False
_in_forked_child = False


def _after_fork_in_child() -> None:
    global _in_forked_child
    if _openmp_loaded:
        _in_forked_child = True


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


def _extension() -> str:
    if sys.platform.startswith("linux"):
        return "so"
    return {"darwin": "dylib", "win32": "dll"}.get(sys.platform, "so")


def library_name(lanes: int, sse: bool = False) -> str:
    """File name of the library with the given SIMD length (0, 1 or 4)."""
    return f"libpolytopesolver{lanes}{'SSE' if sse else ''}.{_extension()}"


class Library:
    """One loaded library file (one SIMD length and one instruction set)."""

    def __init__(self, path: str | os.PathLike):
        path = os.path.abspath(path)
        if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(os.path.dirname(path))
        self.path = path
        self.dll = ctypes.CDLL(path)
        d = self.dll
        # the interface version is checked first: a file that is not a solver library, or an older one, has not
        # got the functions that are bound below
        try:
            d.polytope_solver_abi_version.restype = ctypes.c_int
        except AttributeError as exc:
            raise SolverNotAvailable(f"{path} is not a PolytopeSolver library (no polytope_solver_abi_version)") from exc
        version = d.polytope_solver_abi_version()
        if version != ABI_VERSION:
            raise SolverNotAvailable(f"{path} has interface version {version}, expected {ABI_VERSION}")
        try:
            self._bind(d)
        except AttributeError as exc:
            raise SolverNotAvailable(f"{path} is older than the interface of this package: {exc}") from exc
        simd, lanes, omp = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        d.polytope_solver_info(ctypes.byref(simd), ctypes.byref(lanes), ctypes.byref(omp))
        self.simd_length, self.lanes, self.has_openmp = simd.value, lanes.value, bool(omp.value)
        if self.has_openmp:
            global _openmp_loaded
            _openmp_loaded = True

    def _bind(self, d) -> None:
        d.polytope_cpu_features.restype = ctypes.c_uint32
        d.polytope_cpu_supports_avx2.restype = ctypes.c_int
        d.polytope_solver_info.argtypes = [ctypes.POINTER(ctypes.c_int)] * 3
        err: list[Any] = [ctypes.c_char_p, ctypes.c_size_t]
        d.polytope_solver_new.argtypes = [
            _I64, _I64, _P_I64, _P_I64, _P_DBL, ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p), *err,
        ]
        d.polytope_solver_delete.argtypes = [ctypes.c_void_p]
        d.polytope_solver_delete.restype = None
        d.polytope_solver_dims.argtypes = [ctypes.c_void_p, _P_I64, _P_I64]
        d.polytope_solver_set_accuracy_target.argtypes = [ctypes.c_void_p, ctypes.c_double, *err]
        d.polytope_solver_decompose.argtypes = [ctypes.c_void_p, _P_DBL, _P_DBL, *err]
        d.polytope_solver_solve.argtypes = [ctypes.c_void_p, _P_DBL, _P_DBL, *err]
        d.polytope_solver_leverage_score_complement.argtypes = [ctypes.c_void_p, _I64, _P_DBL, *err]
        d.polytope_solver_logdet.argtypes = [ctypes.c_void_p, _P_DBL, *err]
        d.polytope_solver_diag_l.argtypes = [ctypes.c_void_p, _P_DBL, *err]
        d.polytope_solver_l_nnz.argtypes = [ctypes.c_void_p, _P_I64, *err]
        d.polytope_solver_get_l.argtypes = [ctypes.c_void_p, _I64, _P_I64, _P_I64, _P_DBL, *err]
        d.polytope_solver_get_decompose_count.argtypes = [ctypes.c_void_p, _P_I64]
        d.polytope_solver_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_int]
        d.polytope_solver_get_threads.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        self.has_order = hasattr(d, "polytope_order")
        if self.has_order:
            d.polytope_order.argtypes = [_I64, _P_I64, _P_I64, ctypes.c_int, _P_I64, _P_I64, *err]

    def cpu_features(self) -> dict[str, bool]:
        """Features of the processor and the operating system, as the library detects them."""
        bits = self.dll.polytope_cpu_features()
        return {name: bool(bits & (1 << i)) for i, name in enumerate(CPU_FEATURES)}

    def supports_avx2(self) -> bool:
        """Whether the AVX2 files can run on this processor and operating system."""
        return bool(self.dll.polytope_cpu_supports_avx2())

    def solver(self, a, seed: int = 0) -> Solver:
        return Solver(self, a, seed)

    def order(self, h, method: str, metis_options: dict[int, int] | None = None) -> np.ndarray:
        """Fill-reducing order of the symmetric sparse matrix ``h`` (``polytope_order`` of the library).

        Parameters
        ----------
        h : scipy.sparse matrix
            Square matrix; only the pattern is used and it is made symmetric.
        method : {"amd", "metis"}
            Approximate minimum degree (SuiteSparse AMD with its default controls, as MATLAB's ``amd``) or
            nested dissection (METIS_NodeND, the counterpart of MATLAB's ``dissect``).
        metis_options : dict, optional
            METIS options by index (``METIS_OPTION_*``); the others keep the METIS defaults.

        Returns
        -------
        ndarray of int
            The k-th pivot is vertex ``perm[k]`` (zero-based).

        Raises
        ------
        SolverNotAvailable
            If the library files are older than the ordering functions.
        """
        if not self.has_order:
            raise SolverNotAvailable(f"{self.path} has no ordering functions (polytope_order); use a newer bundle")
        code = {"amd": 0, "metis": 1}[method]
        a = sp.csc_matrix(h)
        if a.shape[0] != a.shape[1]:
            raise ValueError(f"the matrix to order must be square, not {a.shape[0]} by {a.shape[1]}")
        a.sort_indices()
        n = a.shape[0]
        col_ptr = np.ascontiguousarray(a.indptr, dtype=np.int64)
        row_idx = np.ascontiguousarray(a.indices, dtype=np.int64)
        perm = np.zeros(n, dtype=np.int64)
        opts = None
        if metis_options:
            arr = np.full(40, -1, dtype=np.int64)
            for k, v in metis_options.items():
                arr[k] = v
            opts = arr.ctypes.data_as(_P_I64)
        err = ctypes.create_string_buffer(512)
        rc = self.dll.polytope_order(n, col_ptr.ctypes.data_as(_P_I64), row_idx.ctypes.data_as(_P_I64), code, opts,
                                     perm.ctypes.data_as(_P_I64), err, 512)
        if rc != 0:
            raise PolytopeSolverError(rc, err.value.decode(errors="replace"))
        return perm


# --------------------------------------------------------------------------- #
# Finding the files
# --------------------------------------------------------------------------- #
_unpacked: dict[tuple[str, int, int], Path] = {}
_temp_dirs: list[str] = []


def _cleanup_temp_dirs() -> None:
    for d in _temp_dirs:
        shutil.rmtree(d, ignore_errors=True)


atexit.register(_cleanup_temp_dirs)


def _version_key(version: str) -> list:
    """Sort key that orders ``1.9`` before ``1.10`` (digit runs compare as numbers)."""
    return [(0, int(t), "") if t.isdigit() else (1, 0, t) for t in re.findall(r"\d+|[^\d]+", version)]


def _has_files(folder: Path) -> bool:
    return any((folder / library_name(k, sse)).is_file() for k in (0, 4) for sse in (False, True))


def _from_environment(build: str, folder: str) -> Path:
    """The folder with the files of ``build`` below the folder of the environment variable."""
    root = Path(folder)
    if not root.is_dir():
        raise SolverNotAvailable(f"{ENV_SOLVER_DIR} ({folder}) is not a folder")
    unpacked = root / build
    if unpacked.is_dir():
        if _has_files(unpacked):
            return unpacked
        raise SolverNotAvailable(f"the folder {unpacked} has no solver files")
    prefix = "polytopesolver-openmp-" if build == "openmp" else "polytopesolver-"
    key = binaries.platform_key()
    archives = sorted(
        (p for p in root.glob(f"{prefix}*-{key}.zip") if build == "openmp" or not p.name.startswith("polytopesolver-openmp-")),
        key=lambda p: _version_key(p.name[len(prefix): -len(f"-{key}.zip")]),
    )
    if not archives:
        raise SolverNotAvailable(
            f"{ENV_SOLVER_DIR} ({folder}) has no folder '{build}' and no file {prefix}<version>-{key}.zip"
        )
    archive = archives[-1]
    stat = archive.stat()
    cache_key = (str(archive), stat.st_size, int(stat.st_mtime_ns))
    target = _unpacked.get(cache_key)
    if target is not None and _has_files(target):
        return target
    target = Path(tempfile.mkdtemp(prefix="polytopesolver-"))
    _temp_dirs.append(str(target))
    try:
        with zipfile.ZipFile(archive) as zf:
            binaries._safe_extract_zip(zf, target)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise SolverNotAvailable(f"cannot unpack {archive}: {exc}") from exc
    if not _has_files(target):
        raise SolverNotAvailable(f"{archive} holds no solver files")
    _unpacked[cache_key] = target
    return target


def solver_folder(build: str) -> Path:
    """Folder with the library files of ``build`` (``"serial"`` or ``"openmp"``).

    Raises
    ------
    SolverNotAvailable
        With the reason, if there are no files of this build for this platform.
    """
    if build not in _BUNDLES:
        raise ValueError("build must be 'serial' or 'openmp'")
    if build == "openmp" and binaries.platform_key() != "linux-x86_64":
        raise SolverNotAvailable("the OpenMP build exists only for Linux on x86_64")
    folder = os.environ.get(ENV_SOLVER_DIR, "").strip()
    if folder:
        return _from_environment(build, folder)
    if not binaries.autofetch_enabled():
        raise SolverNotAvailable(
            f"downloads are switched off (RAVEN_PYTHON_AUTOFETCH); set {ENV_SOLVER_DIR} to a folder with the solver files"
        )
    try:
        return binaries.ensure_bundle(_BUNDLES[build])
    except (FileNotFoundError, ValueError, OSError, zipfile.BadZipFile) as exc:
        raise SolverNotAvailable(
            f"{exc} Set {ENV_SOLVER_DIR} to a folder with the solver files (see raven_toolbox.analysis._polytope.solver)."
        ) from exc


_libraries: dict[str, Library] = {}


def unpacked_folders() -> dict:
    """The folders that unpacked bundle ZIPs went to; a worker process takes them over (see :func:`adopt_folders`)."""
    return dict(_unpacked)


def adopt_folders(folders: dict) -> None:
    """Use the folders of ``unpacked_folders`` of another process instead of unpacking the ZIP files again."""
    _unpacked.update(folders)


def _open(path: Path) -> Library:
    key = str(path)
    lib = _libraries.get(key)
    if lib is None:
        try:
            lib = Library(path)
        except (OSError, AttributeError) as exc:
            raise SolverNotAvailable(f"the solver library {path} cannot be loaded: {exc}") from exc
        _libraries[key] = lib
    return lib


def _load_from(folder: Path, lanes: int) -> Library:
    sse = folder / library_name(lanes, sse=True)
    plain = folder / library_name(lanes)
    if sse.is_file():
        # the SSE file runs on every x86 processor; its detection function decides on the AVX2 file
        lib = _open(sse)
        if plain.is_file() and lib.supports_avx2():
            return _open(plain)
        return lib
    if plain.is_file():
        return _open(plain)
    raise SolverNotAvailable(f"{folder} has no solver file for SIMD length {lanes}")


def load_library(lanes: int, build: str = "auto") -> Library:
    """Load the library for ``lanes`` (0 for a single system, 4 for four lanes).

    Parameters
    ----------
    lanes : int
        SIMD length of the file: 0 (one system) or 4 (four systems at once).
    build : {"auto", "serial", "openmp"}
        ``"auto"`` takes the OpenMP build where it is available and the serial build otherwise.

    Raises
    ------
    SolverNotAvailable
        If the files are missing or cannot be loaded; the message names the cause.
    ValueError
        For an unknown ``build``.
    """
    if build not in ("auto", "serial", "openmp"):
        raise ValueError("solver_build must be 'auto', 'openmp' or 'serial'")
    if _in_forked_child:
        if build == "openmp":
            raise SolverNotAvailable(
                "the OpenMP build cannot be used in a process that was forked from one that loaded it (libgomp is "
                "not safe after a fork); start the process with the 'spawn' method or use solver_build='serial'"
            )
        build = "serial"
    if build == "auto":
        if binaries.platform_key() == "linux-x86_64":
            try:
                return _load_from(solver_folder("openmp"), lanes)
            except SolverNotAvailable:
                pass
        return _load_from(solver_folder("serial"), lanes)
    return _load_from(solver_folder(build), lanes)


# --------------------------------------------------------------------------- #
# The solver
# --------------------------------------------------------------------------- #
def _dptr(a: np.ndarray):
    return a.ctypes.data_as(_P_DBL)


class Solver:
    """A sparse Cholesky factorisation ``A diag(w) A'`` of one or four lanes.

    The lanes are independent systems with the sparsity pattern of ``A``. Arrays with one value
    per lane have the shape ``(lanes, length)``; for the single-lane library (SIMD length 0) they
    may also be one-dimensional and the results are one-dimensional.

    Parameters
    ----------
    lib : Library
        The loaded library file.
    a : sparse matrix, shape (m, n)
        The constraint matrix.
    seed : int
        Seed of the random sketch of the leverage scores (lane ``l`` uses ``seed + l``).
    """

    def __init__(self, lib: Library, a, seed: int = 0):
        self.lib = lib
        self.handle = ctypes.c_void_p()
        a = sp.csc_matrix(a, dtype=np.float64)
        a.sum_duplicates()
        a.eliminate_zeros()  # the factor of the library gets the pattern of the non-zeros only
        a.sort_indices()
        self.m, self.n = a.shape
        self._p = np.ascontiguousarray(a.indptr, dtype=np.int64)
        self._i = np.ascontiguousarray(a.indices, dtype=np.int64)
        self._x = np.ascontiguousarray(a.data, dtype=np.float64)
        self._flat = lib.simd_length == 0
        self._call(
            "new", _I64(self.m), _I64(self.n), self._p.ctypes.data_as(_P_I64), self._i.ctypes.data_as(_P_I64),
            _dptr(self._x), ctypes.c_uint64(seed), ctypes.byref(self.handle),
        )

    @property
    def lanes(self) -> int:
        return self.lib.lanes

    def _call(self, name: str, *args) -> None:
        func = getattr(self.lib.dll, "polytope_solver_" + name)
        if name in _NO_MESSAGE:
            rc = func(*args)
            if rc != 0:
                raise PolytopeSolverError(rc, name + " failed")
            return
        err = ctypes.create_string_buffer(_ERR_LEN)
        rc = func(*args, err, _ERR_LEN)
        if rc != 0:
            raise PolytopeSolverError(rc, err.value.decode(errors="replace"))

    def _in(self, a, length: int) -> np.ndarray:
        """Input of shape (lanes, length) as the lane-fastest buffer of the library."""
        a = np.asarray(a, dtype=np.float64)
        if a.size != length * self.lanes:
            raise ValueError(f"expected {length * self.lanes} values, got {a.size}")
        return np.ascontiguousarray(a.reshape(self.lanes, length).T)

    def _out(self, buf: np.ndarray):
        """Result buffer (length, lanes) as (lanes, length), or (length,) for the flat library."""
        return buf[:, 0].copy() if self._flat else np.ascontiguousarray(buf.T)

    def close(self) -> None:
        if getattr(self, "handle", None):
            self.lib.dll.polytope_solver_delete(self.handle)
            self.handle = ctypes.c_void_p()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001 - interpreter shutdown
            pass

    def set_accuracy_target(self, target: float) -> None:
        """Accuracy estimate above which a lane is recomputed in double-double precision (0: always)."""
        self._call("set_accuracy_target", self.handle, ctypes.c_double(target))

    def decompose(self, w) -> np.ndarray:
        """Factorise ``A diag(w) A'``; returns the accuracy estimate of the double factor of each lane."""
        w = self._in(w, self.n)
        acc = np.zeros(self.lanes)
        self._call("decompose", self.handle, _dptr(w), _dptr(acc))
        # A lane with weights that are not finite (a point outside the domain) has no accuracy estimate and is
        # rejected by the step. A lane with finite weights and no estimate is a failure of the factorisation.
        failed = ~np.isfinite(acc) & np.all(np.isfinite(w), axis=0)
        if np.any(failed):
            from raven_toolbox.analysis._polytope.polytope import PolytopeNumerical

            raise PolytopeNumerical(
                f"The factorisation of {int(failed.sum())} of {self.lanes} lanes has no finite accuracy estimate "
                "although the weights are finite."
            )
        return acc

    def solve(self, b) -> np.ndarray:
        """``(A diag(w) A')^-1 b`` with the current factor (lanes by m)."""
        b = self._in(b, self.m)
        out = np.zeros((self.m, self.lanes))
        self._call("solve", self.handle, _dptr(b), _dptr(out))
        return self._out(out)

    def leverage_score_complement(self, sketch_size: int = 0) -> np.ndarray:
        """``1 - w .* diag(A' (A diag(w) A')^-1 A)`` (lanes by n); a positive ``sketch_size`` sketches."""
        out = np.zeros((self.n, self.lanes))
        self._call("leverage_score_complement", self.handle, _I64(int(sketch_size)), _dptr(out))
        return self._out(out)

    def logdet(self) -> np.ndarray:
        """``log det (A diag(w) A')`` of each lane."""
        out = np.zeros(self.lanes)
        self._call("logdet", self.handle, _dptr(out))
        return out

    def diag_l(self) -> np.ndarray:
        """Diagonal of the Cholesky factor of each lane (lanes by m)."""
        out = np.zeros((self.m, self.lanes))
        self._call("diag_l", self.handle, _dptr(out))
        return self._out(out)

    def get_l(self, lane: int = 0) -> sp.csc_matrix:
        """The Cholesky factor of one lane."""
        nnz = _I64()
        self._call("l_nnz", self.handle, ctypes.byref(nnz))
        p = np.zeros(self.m + 1, dtype=np.int64)
        i = np.zeros(nnz.value, dtype=np.int64)
        x = np.zeros(nnz.value)
        self._call("get_l", self.handle, _I64(lane), p.ctypes.data_as(_P_I64), i.ctypes.data_as(_P_I64), _dptr(x))
        return sp.csc_matrix((x, i, p), shape=(self.m, self.m))

    def decompose_count(self) -> np.ndarray:
        """Double-double factorisations of each lane, then the number of ``decompose`` calls."""
        out = np.zeros(self.lanes + 1, dtype=np.int64)
        self._call("get_decompose_count", self.handle, out.ctypes.data_as(_P_I64))
        return out

    def set_threads(self, threads: int) -> None:
        """Threads for the double-double lanes (at most the number of lanes; 1 without OpenMP)."""
        self._call("set_threads", self.handle, ctypes.c_int(int(threads)))

    def get_threads(self) -> int:
        t = ctypes.c_int()
        self._call("get_threads", self.handle, ctypes.byref(t))
        return t.value
