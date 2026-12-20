"""Tests for the compiled solver of the PolytopeSampler and its ctypes binding.

The tests that load the library need the solver files. Set ``RAVEN_PYTHON_POLYTOPESOLVER`` to a folder with the
bundle ZIP files or with the unpacked ``serial`` and ``openmp`` folders; without files they are skipped.
``tests/data/polytope_library/reference.mat`` holds inputs and outputs of the MATLAB mex solver (see
``make_reference.m`` in the toolbox-assets repository); the binding is compared with it.
"""
import os
import platform
import shutil
import signal
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import scipy.io
import scipy.sparse as sp

from raven_toolbox import binaries
from raven_toolbox.analysis._polytope import solver as ps
from raven_toolbox.analysis._polytope.linsolver import LinearSolver, batch_pcg

DATA = Path(__file__).parent / "data" / "polytope_library" / "reference.mat"


def _available() -> bool:
    try:
        ps.load_library(0)
        ps.load_library(4)
        return True
    except ps.SolverNotAvailable:
        return False


requires_solver = pytest.mark.skipif(not _available(), reason="no solver files (set RAVEN_PYTHON_POLYTOPESOLVER)")

TOL_DD = 1e-12  # lanes that ran in double-double precision
TOL_DOUBLE = 1e-9  # double lanes with a condition number below 1e6
ILL_LOG10COND = 6


def _relerr(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    scale = np.max(np.abs(b))
    return float(np.max(np.abs(a - b)) / scale) if scale else float(np.max(np.abs(a)))


def _lanes(a, k):
    """MATLAB array of the mex solver (n by 1 for k = 0, k by n otherwise) as (lanes, n)."""
    a = np.asarray(a, dtype=float)
    return a.reshape(1, -1) if k == 0 else a.reshape(k, -1, order="F")


@pytest.fixture(scope="module")
def reference():
    return scipy.io.loadmat(DATA)


@requires_solver
@pytest.mark.parametrize("sse", [False, True])
@pytest.mark.parametrize("k", [0, 1, 4])
@pytest.mark.parametrize("case", [1, 2, 3, 4])
def test_solver_matches_the_mex_solver(reference, k, case, sse):
    """Decompose counts, logdet, solve, leverage scores and diagonal of the factor equal the mex results.

    The tolerances depend on how a lane was computed: lanes in double-double precision run the same
    deterministic code as the mex file (1e-12); lanes in double precision are guaranteed to the accuracy
    target only when they are ill-conditioned (10 times the target).
    """
    folder = ps.solver_folder("serial")
    name = ps.library_name(k, sse=sse)
    if not (folder / name).is_file():
        pytest.skip(f"{name} is not in the bundle")
    lib = ps.Library(folder / name)
    nl = lib.lanes
    pre = f"v{k}_c{case}_"
    a = sp.csc_matrix(reference[pre + "A"])
    target = float(np.ravel(reference[pre + "target"])[0])
    s = lib.solver(a, 123)
    s.set_accuracy_target(target)
    prev = np.zeros(nl + 1, dtype=np.int64)
    for rnd in (1, 2):
        sfx = f"_{rnd}"
        w = _lanes(reference[pre + "w" + sfx], k)
        b = _lanes(reference[pre + "b" + sfx], k)
        acc = s.decompose(w if k else w[0])
        counts = s.decompose_count()
        ref_counts = np.asarray(reference[pre + "counts" + sfx], dtype=float).ravel().astype(np.int64)
        assert np.array_equal(counts, ref_counts)
        is_dd = (counts[:nl] - prev[:nl]) > 0
        prev = ref_counts
        logcond = np.ravel(reference[pre + "log10cond" + sfx])
        tol = [
            TOL_DD if is_dd[i] else (TOL_DOUBLE if logcond[i] < ILL_LOG10COND else max(TOL_DOUBLE, 10 * target))
            for i in range(nl)
        ]
        if rnd == 1 and target > 0:
            # the estimate uses a random sketch: only its side of the target is compared
            ref_acc = np.asarray(reference[pre + "acc" + sfx], dtype=float).ravel()
            assert np.array_equal(acc >= target, ref_acc >= target)
        got = {
            "solve": s.solve(b if k else b[0]).reshape(nl, -1),
            "lsc": s.leverage_score_complement(0).reshape(nl, -1),
            "diag_l": s.diag_l().reshape(nl, -1),
        }
        want = {
            "solve": _lanes(reference[pre + "x" + sfx], k),
            "lsc": _lanes(reference[pre + "lsc" + sfx], k),
            "diag_l": _lanes(reference[pre + "diagL" + sfx], k),
        }
        for q in got:
            for i in range(nl):
                assert _relerr(got[q][i], want[q][i]) <= tol[i], (q, i, rnd)
        ref_logdet = np.asarray(reference[pre + "logdet" + sfx], dtype=float).ravel()
        for i in range(nl):
            assert abs(s.logdet()[i] - ref_logdet[i]) / max(abs(ref_logdet[i]), 1) <= tol[i]
    s.close()


@requires_solver
def test_double_lanes_differ_from_double_double_when_ill_conditioned(reference):
    """Negative control of the comparison: solving the ill-conditioned lanes of case 2 in double precision
    only (no recomputation) gives a different answer than the double-double result."""
    folder = ps.solver_folder("serial")
    # the SSE file has plain lanes; the Apple silicon bundle has only plain lanes, in the file without SSE
    name = ps.library_name(4, sse=True)
    if not (folder / name).is_file():
        name = ps.library_name(4)
    lib = ps.Library(folder / name)
    pre = "v4_c2_"
    a = sp.csc_matrix(reference[pre + "A"])
    w = _lanes(reference[pre + "w_1"], 4)
    b = _lanes(reference[pre + "b_1"], 4)
    sols = []
    for target in (0.0, 1e300):
        s = lib.solver(a, 123)
        s.set_accuracy_target(target)
        s.decompose(w)
        sols.append(s.solve(b))
    assert _relerr(sols[1][1:], sols[0][1:]) > 1e-8


@requires_solver
def test_solver_matches_dense_numpy_for_a_benign_system():
    rng = np.random.default_rng(0)
    a = sp.random(12, 30, density=0.3, random_state=1, format="csc") + sp.hstack([sp.identity(12), sp.csc_matrix((12, 18))])
    a = sp.csc_matrix(a)
    for k in (0, 4):
        s = LinearSolver(a, "doubledouble", k)
        w = rng.uniform(0.5, 2, size=(k, 30) if k else 30)
        s.set_scale(w)
        b = rng.standard_normal((k, 12) if k else 12)
        lanes = [(w, b)] if k == 0 else [(w[i], b[i]) for i in range(k)]
        x = s.solve(b)
        for i, (wi, bi) in enumerate(lanes):
            m = (a.toarray() * wi) @ a.toarray().T
            xi = x if k == 0 else x[i]
            assert np.allclose(xi, np.linalg.solve(m, bi), rtol=1e-10, atol=1e-12)
            lsc = s.leverage_score_complement(0)
            lsc_i = lsc if k == 0 else lsc[i]
            want = 1 - wi * np.einsum("ij,ij->j", a.toarray(), np.linalg.solve(m, a.toarray()))
            assert np.allclose(lsc_i, want, atol=1e-10)
        logdet = s.logdet()
        assert np.isclose(logdet if k == 0 else logdet[0], np.linalg.slogdet((a.toarray() * (w if k == 0 else w[0])) @ a.toarray().T)[1])


@requires_solver
def test_batch_pcg_refines_a_double_solution():
    a = sp.csc_matrix(sp.random(10, 25, density=0.4, random_state=3) + sp.hstack([sp.identity(10), sp.csc_matrix((10, 15))]))
    s = LinearSolver(a, "double", 0)
    w = np.logspace(-3, 3, 25)
    s.set_scale(w)
    b = np.arange(1.0, 11.0)
    x, iterations, flag = batch_pcg(np.zeros(10), b, s, 1e-12, 20)
    assert flag == 0
    assert np.linalg.norm(s.aw_at(x) - b) <= 1e-12 * np.linalg.norm(b)
    assert iterations <= 20


@requires_solver
def test_error_codes_are_raised_as_exceptions():
    lib = ps.load_library(0)
    s = lib.solver(sp.identity(3, format="csc"))
    with pytest.raises(ps.PolytopeSolverError) as exc:
        s.solve(np.ones(3))  # solve before decompose
    assert exc.value.code == 2
    with pytest.raises(ValueError):
        s.decompose(np.ones(5))


@requires_solver
def test_openmp_threads_give_identical_results():
    try:
        lib = ps.load_library(4, "openmp")
    except ps.SolverNotAvailable:
        pytest.skip("no OpenMP build for this platform")
    assert lib.has_openmp
    rng = np.random.default_rng(1)
    a = sp.csc_matrix(sp.random(20, 60, density=0.2, random_state=2) + sp.hstack([sp.identity(20), sp.csc_matrix((20, 40))]))
    w = rng.uniform(0.5, 2, size=(4, 60))
    out = []
    for threads in (1, 4):
        s = lib.solver(a, 5)
        s.set_accuracy_target(0.0)  # every lane in double-double precision, the part that runs in threads
        s.set_threads(threads)
        assert s.get_threads() == threads
        s.decompose(w)
        out.append(s.solve(rng.standard_normal((4, 20)) * 0 + 1))
    assert np.array_equal(out[0], out[1])


@requires_solver
def test_serial_build_has_no_threads():
    lib = ps.load_library(4, "serial")
    assert not lib.has_openmp
    s = LinearSolver(sp.identity(4, format="csc"), "double", 4, threads=3, build="serial")
    assert s.threads == 1


@requires_solver
def test_the_library_file_follows_the_processor():
    lib = ps.load_library(4, "serial")
    features = lib.cpu_features()
    if platform.machine().lower() in ("arm64", "aarch64"):
        # no AVX2 or SSE files on ARM: one file with plain lanes, and the detection reports no x86 features
        assert Path(lib.path).name == ps.library_name(4)
        assert not lib.supports_avx2() and not any(features.values())
    elif ps.library_name(4, sse=True) in {Path(lib.path).name}:
        assert not lib.supports_avx2()
    else:
        assert lib.supports_avx2() and features["AVX2"] and features["FMA"]


@requires_solver
def test_a_missing_accuracy_estimate_for_finite_weights_is_a_numerical_failure(monkeypatch):
    from raven_toolbox.analysis._polytope.polytope import PolytopeNumerical

    lib = ps.load_library(4)
    a = sp.csr_matrix(np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]]))
    solver = ps.Solver(lib, a, 1)
    k = lib.lanes
    w = np.ones((k, 3))
    assert np.all(np.isfinite(solver.decompose(w)))
    real = solver._call

    # weights that are not finite are a rejected lane, not an error. The AVX2 lanes give NaN for such a lane; the
    # plain lanes (SSE files, Apple silicon) clip the pivot of a NaN to the same value as one that is not positive
    # and give a finite estimate (0 for lane 0), so only the AVX2 files are checked for the NaN.
    bad = w.copy()
    bad[0, 0] = np.nan
    acc_bad = solver.decompose(bad)
    assert np.all(np.isfinite(acc_bad[1:]))
    if lib.cpu_features()["AVX2"] and "SSE" not in Path(lib.path).name:
        assert np.isnan(acc_bad[0])
    # finite weights without an estimate raise
    monkeypatch.setattr(solver, "_call", lambda name, *args: (real(name, *args), _force_nan(args) if name == "decompose" else None))
    with pytest.raises(PolytopeNumerical, match="accuracy estimate"):
        solver.decompose(w)


@requires_solver
def test_plain_lanes_do_not_raise_for_weights_that_are_not_finite():
    """The files with plain lanes (SSE on x86, the only file on Apple silicon) give a finite estimate for a lane with
    a NaN weight; the lane is rejected by the step, not by the estimate."""
    folder = ps.solver_folder("serial")
    path = folder / ps.library_name(4, sse=True)
    if not path.is_file():
        pytest.skip("no SSE file in this bundle (the plain lanes are the main file)")
    solver = ps.Solver(ps.Library(path), sp.csr_matrix(np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])), 1)
    w = np.ones((4, 3))
    w[0, 0] = np.nan
    assert np.all(np.isfinite(solver.decompose(w)))


def _force_nan(args):
    import ctypes

    ptr = args[2]
    arr = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_double))
    arr[0] = float("nan")


# --------------------------------------------------------------------------- #
# where the files come from (no library needed)
# --------------------------------------------------------------------------- #
def _fake_bundle(folder: Path, names=("libpolytopesolver0.so", "libpolytopesolver4.so")):
    folder.mkdir(parents=True, exist_ok=True)
    for n in names:
        (folder / n).write_bytes(b"not a library")


def test_environment_folder_with_unpacked_build(tmp_path, monkeypatch):
    monkeypatch.setenv(ps.ENV_SOLVER_DIR, str(tmp_path))
    monkeypatch.setattr(ps, "library_name", lambda lanes, sse=False: f"libpolytopesolver{lanes}{'SSE' if sse else ''}.so")
    _fake_bundle(tmp_path / "serial")
    assert ps.solver_folder("serial") == tmp_path / "serial"


def test_environment_folder_without_files_names_the_cause(tmp_path, monkeypatch):
    monkeypatch.setenv(ps.ENV_SOLVER_DIR, str(tmp_path))
    with pytest.raises(ps.SolverNotAvailable, match="no folder 'serial'"):
        ps.solver_folder("serial")
    (tmp_path / "serial").mkdir()
    with pytest.raises(ps.SolverNotAvailable, match="no solver files"):
        ps.solver_folder("serial")
    monkeypatch.setenv(ps.ENV_SOLVER_DIR, str(tmp_path / "missing"))
    with pytest.raises(ps.SolverNotAvailable, match="is not a folder"):
        ps.solver_folder("serial")


def test_environment_folder_with_zip_is_unpacked(tmp_path, monkeypatch):
    monkeypatch.setenv(ps.ENV_SOLVER_DIR, str(tmp_path))
    monkeypatch.setattr(ps, "library_name", lambda lanes, sse=False: f"libpolytopesolver{lanes}{'SSE' if sse else ''}.so")
    key = binaries.platform_key()
    src = tmp_path / "src"
    _fake_bundle(src)
    with zipfile.ZipFile(tmp_path / f"polytopesolver-v1-{key}.zip", "w") as zf:
        for f in src.iterdir():
            zf.write(f, f.name)
    shutil.rmtree(src)
    folder = ps.solver_folder("serial")
    assert (folder / "libpolytopesolver4.so").is_file()
    assert ps.solver_folder("serial") == folder  # unpacked once
    if key == "linux-x86_64":  # the serial archive is not taken for the OpenMP build
        with pytest.raises(ps.SolverNotAvailable, match="no folder 'openmp'"):
            ps.solver_folder("openmp")


def test_download_is_used_without_environment_variable(monkeypatch, tmp_path):
    monkeypatch.delenv(ps.ENV_SOLVER_DIR, raising=False)
    called = {}

    def fake_bundle(name, **kw):
        called["name"] = name
        return tmp_path

    monkeypatch.setattr(binaries, "ensure_bundle", fake_bundle)
    monkeypatch.delenv("RAVEN_PYTHON_AUTOFETCH", raising=False)
    assert ps.solver_folder("serial") == tmp_path
    assert called["name"] == "polytopesolver"
    if binaries.platform_key() == "linux-x86_64":
        assert ps.solver_folder("openmp") == tmp_path
        assert called["name"] == "polytopesolver-openmp"


def test_missing_bundle_gives_instructions(monkeypatch):
    monkeypatch.delenv(ps.ENV_SOLVER_DIR, raising=False)
    monkeypatch.delenv("RAVEN_PYTHON_MANIFEST", raising=False)
    monkeypatch.setattr(binaries, "_REGISTRY", {})
    with pytest.raises(ps.SolverNotAvailable, match=ps.ENV_SOLVER_DIR):
        ps.solver_folder("serial")


def test_downloads_can_be_switched_off(monkeypatch):
    monkeypatch.delenv(ps.ENV_SOLVER_DIR, raising=False)
    monkeypatch.setenv("RAVEN_PYTHON_AUTOFETCH", "0")
    with pytest.raises(ps.SolverNotAvailable, match="switched off"):
        ps.solver_folder("serial")


def test_unknown_build_is_rejected():
    with pytest.raises(ValueError):
        ps.load_library(4, "gpu")
    with pytest.raises(ValueError):
        ps.solver_folder("gpu")


def test_a_file_that_is_not_a_solver_library_is_refused_with_solver_not_available(tmp_path):
    import ctypes.util

    name = ctypes.util.find_library("m")
    candidates = [Path(name)] if name and Path(name).is_file() else []
    candidates += [Path(p) for p in ("/lib64/libm.so.6", "/usr/lib/x86_64-linux-gnu/libm.so.6", "/usr/lib/libm.dylib")]
    libm = next((p for p in candidates if p.is_file()), None)
    if libm is None:
        pytest.skip("no system library to copy")
    fake = tmp_path / "libfake"
    shutil.copy(libm, fake)
    with pytest.raises(ps.SolverNotAvailable, match="not a PolytopeSolver library"):
        ps.Library(fake)


def test_a_folder_with_only_sse_files_counts_as_a_bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(ps, "library_name", lambda lanes, sse=False: f"libpolytopesolver{lanes}{'SSE' if sse else ''}.so")
    (tmp_path / "libpolytopesolver4SSE.so").write_bytes(b"x")
    assert ps._has_files(tmp_path)


def test_versions_of_bundles_are_compared_as_numbers():
    assert sorted(["1.10", "1.9", "1.2"], key=ps._version_key) == ["1.2", "1.9", "1.10"]
    assert sorted(["v10", "v2", "v1"], key=ps._version_key) == ["v1", "v2", "v10"]


@requires_solver
def test_order_needs_a_square_matrix():
    with pytest.raises(ValueError, match="square"):
        ps.load_library(0).order(sp.csc_matrix(np.ones((3, 5))), "amd")


@requires_solver
def test_a_forked_child_of_a_process_with_openmp_loaded_takes_the_serial_build(monkeypatch):
    lib = ps.load_library(4, "auto")
    if not lib.has_openmp:
        pytest.skip("no OpenMP build")
    monkeypatch.setattr(ps, "_in_forked_child", True)
    assert not ps.load_library(4, "auto").has_openmp
    with pytest.raises(ps.SolverNotAvailable, match="fork"):
        ps.load_library(4, "openmp")


@pytest.mark.skipif(not hasattr(__import__("os"), "fork"), reason="needs fork")
@requires_solver
def test_a_forked_child_runs_the_solver_after_the_parent_used_threads():
    import multiprocessing

    lib = ps.load_library(4, "auto")
    if not lib.has_openmp:
        pytest.skip("no OpenMP build")
    a = sp.random(20, 40, density=0.3, random_state=1, format="csc") + sp.eye(20, 40, format="csc")

    def run():
        s = ps.load_library(4, "auto").solver(a)
        s.set_accuracy_target(0.0)  # double-double lanes in a parallel region
        s.set_threads(4)
        s.decompose(np.ones((4, 40)))
        return s

    run()  # a parallel region of the parent
    ctx = multiprocessing.get_context("fork")
    p = ctx.Process(target=run, daemon=True)
    p.start()
    p.join(60)
    if p.is_alive():
        p.terminate()
        p.join()
        pytest.fail("the forked child hangs in the solver")
    assert p.exitcode == 0


@pytest.mark.skipif(sys.platform == "win32", reason="signals of POSIX")
@requires_solver
def test_ordering_leaves_sigterm_to_the_process():
    """METIS used to replace the handlers of SIGTERM and SIGABRT while it ran, so that a SIGTERM during the
    ordering was swallowed and showed up as an error of METIS."""
    code = (
        "import os, signal, sys, threading\n"
        "import scipy.sparse as sp\n"
        "from raven_toolbox.analysis._polytope import solver\n"
        "lib = solver.load_library(0)\n"
        "n = 600\n"
        "g = sp.diags([1, 1], [1, n], shape=(n * n, n * n))\n"
        "h = (g + g.T + sp.eye(n * n)).tocsc()\n"
        "threading.Timer(0.3, os.kill, (os.getpid(), signal.SIGTERM)).start()\n"
        "try:\n"
        "    lib.order(h, 'metis')\n"
        "except Exception as exc:\n"
        "    print('error', exc, flush=True)\n"
        "print('survived', flush=True)\n"
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300)
    assert "survived" not in res.stdout and "error" not in res.stdout
    assert res.returncode == -signal.SIGTERM
