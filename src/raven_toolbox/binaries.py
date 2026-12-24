"""Locate and provision external command-line binaries (BLAST+, DIAMOND, …).

The module is shared across tools. Resolution order for any executable::

    explicit path arg  →  env var (RAVEN_PYTHON_<TOOL>)  →  shutil.which (PATH)
      →  ensure_binary  (download the version-pinned ZIP from a raven_toolbox release,
                         verify SHA256, cache, return the path)
      →  FileNotFoundError with install guidance

A pre-installed or conda binary takes precedence over the bundled ZIP, which is the
zero-setup fallback. See
https://github.com/CompMetEng/raven-gecko-parity/blob/develop/docs/maintaining_binaries.md
for how the release ZIPs and the registry are produced and updated.
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import platform
import re
import shutil
import time
import uuid
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

# Registry of bundled binaries, hosted as release assets in the toolbox-assets repo.
# Keyed by *bundle*; one bundle can provide several executables (e.g. "blast" ->
# blastp + makeblastdb). Baked snapshot of data/manifest.json's `binaries` block —
# regenerate from the manifest with `python scripts/make_registry_snippet.py sync`
# (never hand-edit). See https://github.com/CompMetEng/raven-gecko-parity/blob/develop/docs/maintaining_binaries.md.
#   bundle -> {version, provides:[exe...], platforms:{"<os>-<arch>": {url, sha256}}}
_REGISTRY: dict = {
    "blast": {
        "version": "2.17.0",
        "provides": ["blastp", "makeblastdb"],
        "platforms": {
            "linux-x86_64": {
                "url": "https://github.com/CompMetEng/toolbox-assets/releases/download/blast-2.17.0/blast-2.17.0-linux-x86_64.zip",
                "sha256": "c887deae9f3ac85bb5a0bbbf9af254d00f3bebf9764304a9582db39e1c843085",
            },
            "macos-arm64": {
                "url": "https://github.com/CompMetEng/toolbox-assets/releases/download/blast-2.17.0/blast-2.17.0-macos-arm64.zip",
                "sha256": "f1ff0b9e718fbb252d240e31e4f85f842f6ef8e99a0e97bf5f66390295c795da",
            },
            "windows-x86_64": {
                "url": "https://github.com/CompMetEng/toolbox-assets/releases/download/blast-2.17.0/blast-2.17.0-windows-x86_64.zip",
                "sha256": "b80d6ee1c1f85b8c18ae009e7d2ee844738d1a17338928570f5113ecd16e8326",
            },
            "macos-x86_64": {
                "url": "https://github.com/CompMetEng/toolbox-assets/releases/download/blast-2.17.0/blast-2.17.0-macos-x86_64.zip",
                "sha256": "30695a6dd5f1408ee177af2653fd0bfb22384514fc09a031a1a57297929ffa6a",
            },
        },
    },
    "diamond": {
        "version": "2.1.17",
        "provides": ["diamond"],
        "platforms": {
            "linux-x86_64": {
                "url": "https://github.com/CompMetEng/toolbox-assets/releases/download/diamond-2.1.17/diamond-2.1.17-linux-x86_64.zip",
                "sha256": "6e432f8b205fb14c355c330cd4d802acb7decaaf17cfbe90573c614b6dc976c8",
            },
            "macos-arm64": {
                "url": "https://github.com/CompMetEng/toolbox-assets/releases/download/diamond-2.1.17/diamond-2.1.17-macos-arm64.zip",
                "sha256": "3f929c151b8d8061391d73510b2011e9c8820fa5e2b6b9ae142c3b4dfccced5d",
            },
            "windows-x86_64": {
                "url": "https://github.com/CompMetEng/toolbox-assets/releases/download/diamond-2.1.17/diamond-2.1.17-windows-x86_64.zip",
                "sha256": "daabab3d6072f4a37e701a5e02944f0fbcf8791ae5daa125fb7b5daed4a9be6d",
            },
            "macos-x86_64": {
                "url": "https://github.com/CompMetEng/toolbox-assets/releases/download/diamond-2.1.17/diamond-2.1.17-macos-x86_64.zip",
                "sha256": "504c0c238614cbd9d238fd8eb4b18ec6bc2bc869f2ee91964d31ee94c53cc79e",
            },
        },
    },
    "hmmer": {
        "version": "3.4.0",
        "provides": ["hmmsearch"],
        "platforms": {
            "windows-x86_64": {
                "url": "https://github.com/CompMetEng/toolbox-assets/releases/download/hmmer-3.3.2/hmmer-3.3.2-windows-x86_64.zip",
                "sha256": "19ce00c5dcdead0cdcb1f89cfafac299521afa79296e9a671baf73a64b7385eb",
            },
            "linux-x86_64": {
                "url": "https://github.com/CompMetEng/toolbox-assets/releases/download/hmmer-3.4.0/hmmer-3.4.0-linux-x86_64.zip",
                "sha256": "d60e6b4bead44cf6d0cbd5711f9bda4a11cf72d7db07545ee0a43160b60b9fac",
            },
            "macos-arm64": {
                "url": "https://github.com/CompMetEng/toolbox-assets/releases/download/hmmer-3.4.0/hmmer-3.4.0-macos-arm64.zip",
                "sha256": "89596237e4a6a325a5f8526983696a1197e6970b1352db81a9817a165cd62f82",
            },
            "macos-x86_64": {
                "url": "https://github.com/CompMetEng/toolbox-assets/releases/download/hmmer-3.4.0/hmmer-3.4.0-macos-x86_64.zip",
                "sha256": "2a93222eca061f106b5bd7aabd9268f6f3c351281b4a60785cb192fc7a6d7b66",
            },
        },
    },
    "polytopesolver": {
        "version": "v1",
        "provides": ["libpolytopesolver0", "libpolytopesolver1", "libpolytopesolver4"],
        "platforms": {
            "linux-x86_64": {
                "url": "https://github.com/CompMetEng/toolbox-assets/releases/download/polytopesolver-v1/polytopesolver-v1-linux-x86_64.zip",
                "sha256": "380d8bd50269a54c076f29f138031532ac49fc6073a2bfbf5e96349fd2f17880",
            },
            "macos-arm64": {
                "url": "https://github.com/CompMetEng/toolbox-assets/releases/download/polytopesolver-v1/polytopesolver-v1-macos-arm64.zip",
                "sha256": "0990d0961d4cd4c55eb970c6b5c7679cb2e3d700d196080d1f76050b0279297a",
            },
            "macos-x86_64": {
                "url": "https://github.com/CompMetEng/toolbox-assets/releases/download/polytopesolver-v1/polytopesolver-v1-macos-x86_64.zip",
                "sha256": "8d6ec624306003fc3bd6899e9bae71f1befbfbf96980808a6072e8b2caddff5a",
            },
            "windows-x86_64": {
                "url": "https://github.com/CompMetEng/toolbox-assets/releases/download/polytopesolver-v1/polytopesolver-v1-windows-x86_64.zip",
                "sha256": "cec5287102de66ff5fdb49a1f9453206ce1f57a37a3444c61838e516a28be8b8",
            },
        },
    },
    "polytopesolver-openmp": {
        "version": "v1",
        "provides": ["libpolytopesolver0", "libpolytopesolver1", "libpolytopesolver4"],
        "platforms": {
            "linux-x86_64": {
                "url": "https://github.com/CompMetEng/toolbox-assets/releases/download/polytopesolver-v1/polytopesolver-openmp-v1-linux-x86_64.zip",
                "sha256": "06ed5d4ffeacb04cd301dbb9b8fc8bff7b5c636a80937447573048f988cc9034",
            },
        },
    },
}

# Environment variable overrides per executable.
_ENV_VARS = {
    "diamond": "RAVEN_PYTHON_DIAMOND",
    "blastp": "RAVEN_PYTHON_BLASTP",
    "makeblastdb": "RAVEN_PYTHON_MAKEBLASTDB",
    "hmmbuild": "RAVEN_PYTHON_HMMBUILD",
    "hmmpress": "RAVEN_PYTHON_HMMPRESS",
    "hmmsearch": "RAVEN_PYTHON_HMMSEARCH",
    "hmmscan": "RAVEN_PYTHON_HMMSCAN",
    "mafft": "RAVEN_PYTHON_MAFFT",
    "cd-hit": "RAVEN_PYTHON_CDHIT",
}

# Named binary sets for the two audiences (provisioned together by the
# ``raven-toolbox-binaries`` CLI). Which of these actually have a bundle for a
# given OS/arch is decided by the registry, not here — e.g. native Windows has no
# MAFFT/CD-HIT build, so those resolve to an actionable "use conda/WSL2" error.
BINARY_SETS: dict[str, tuple[str, ...]] = {
    # End users: homology search (BLAST/DIAMOND) + KEGG HMM query (hmmsearch).
    "runtime": ("blastp", "makeblastdb", "diamond", "hmmsearch"),
    # Maintainers/developers building the KEGG HMM libraries (step 3b.3).
    "build": ("hmmbuild", "mafft", "cd-hit"),
}

# Env var to disable lazy first-use downloads (auto-fetch). Unset/anything-else =
# enabled (the zero-setup default); these values turn it off.
_AUTOFETCH_ENV = "RAVEN_PYTHON_AUTOFETCH"
_AUTOFETCH_OFF = {"0", "false", "no", "off"}


def platform_key() -> str:
    """Return the ``<os>-<arch>`` key used in the registry (for example ``linux-x86_64``)."""
    system = {"linux": "linux", "darwin": "macos", "windows": "windows"}.get(
        platform.system().lower(), platform.system().lower()
    )
    machine = platform.machine().lower()
    arch = {"x86_64": "x86_64", "amd64": "x86_64", "arm64": "arm64", "aarch64": "arm64"}.get(
        machine, machine
    )
    return f"{system}-{arch}"


def _cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")
    return Path(base) / "raven_toolbox" / "binaries"


def _bundle_for(executable: str, registry: dict):
    for name, bundle in registry.items():
        if executable in bundle.get("provides", []):
            return name, bundle
    return None, None


def _default_registry() -> dict:
    """The registry, with the manifest of ``$RAVEN_PYTHON_MANIFEST`` merged into it when that is set."""
    from raven_toolbox import manifest  # here, because manifest imports this module

    manifest.autoload()
    return _REGISTRY


@contextlib.contextmanager
def written_whole(target: Path) -> Iterator[Path]:
    """A new path next to ``target`` that is renamed to ``target`` when the block ends without an error.

    An interrupted run leaves no partial ``target``, and processes that write the same file at the same
    time do not share the path.
    """
    part = target.with_name(f"{target.name}.{os.getpid()}-{uuid.uuid4().hex[:8]}.part")
    try:
        yield part
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)


def download(url: str, target: Path, sha256: str, label: str) -> None:
    """Download ``url`` to ``target`` and verify its SHA256. ``label`` names the file in the error."""
    with written_whole(target) as part:
        with urlopen(url, timeout=60) as resp, open(part, "wb") as out:  # noqa: S310 (registry URLs)
            shutil.copyfileobj(resp, out)
        if (digest := _sha256(part)) != sha256:
            raise ValueError(f"SHA256 mismatch for {label}: expected {sha256}, got {digest}.")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_extract_zip(zf: zipfile.ZipFile, dest_dir: Path) -> None:
    """Extract ``zf`` into ``dest_dir``, rejecting members that escape it.

    ``ZipFile.extractall`` has no path-traversal guard (unlike the tarfile
    ``filter="data"`` used in ``reconstruction/kegg/download.py``), so a malicious or
    corrupt archive could write outside the cache via absolute paths, ``..``, or
    symlink members. The SHA256 check and HTTPS make a hostile archive unlikely; this
    check is an additional layer.
    """
    dest = dest_dir.resolve()
    for info in zf.infolist():
        member = info.filename
        target = (dest_dir / member).resolve()
        if target != dest and dest not in target.parents:
            raise ValueError(f"unsafe path in archive (path traversal): {member!r}")
        # Reject symlink members: extractall recreates them as real symlinks whose
        # target the path check above never validates, so one could point outside
        # dest_dir (or a later member be written through it).
        if (info.external_attr >> 16) & 0o170000 == 0o120000:  # stat.S_IFLNK
            raise ValueError(f"unsafe symlink in archive: {member!r}")
    zf.extractall(dest_dir)


def _make_executable(path: Path) -> None:
    """Add the execute bit for everyone who can already read the file.

    ZIP archives carry Unix permissions in a field ``zipfile`` does not restore,
    so every extracted file is non-executable on Linux and macOS. Each execute bit
    is set where the matching read bit is set, and no fixed mode such as 0o755 is
    applied, so a restrictive permission is not widened.
    """
    mode = path.stat().st_mode
    path.chmod(mode | ((mode & 0o444) >> 2))


_ERROR_ACCESS_DENIED = 5
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_STILL_ACTIVE = 259


def _windows_process_alive(pid: int, kernel32=None) -> bool:
    """Whether the process exists on Windows, from its exit code.

    ``os.kill(pid, 0)`` cannot be used there: Windows ends the process with exit code 0 instead of only
    testing it, and it raises ``OSError`` rather than ``ProcessLookupError`` for a process that is gone.
    ``kernel32`` is the library of the Windows API (a replacement can be passed for tests).
    """
    import ctypes

    if kernel32 is None:
        # WinDLL and get_last_error exist only in the Windows build of ctypes (a kernel32 replacement is used elsewhere)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        kernel32.OpenProcess.restype = ctypes.c_void_p
    handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        # a process of another user exists but cannot be opened; an invalid id (no such process) cannot be either
        return ctypes.get_last_error() == _ERROR_ACCESS_DENIED  # type: ignore[attr-defined]
    try:
        code = ctypes.c_ulong()
        if not kernel32.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code)):
            return True
        return code.value == _STILL_ACTIVE
    finally:
        kernel32.CloseHandle(ctypes.c_void_p(handle))


def _is_windows() -> bool:
    return os.name == "nt"


def process_alive(pid: int) -> bool:
    """Whether a process with this id exists (a process that cannot be inspected counts as alive)."""
    if _is_windows():
        return _windows_process_alive(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:  # PermissionError: the process exists
        return True
    return True


def _remove_stale(dest_dir: Path, max_age: float = 86400.0) -> None:
    """Remove the ``.tmp<pid>-*`` and ``.old<pid>-*`` folders next to ``dest_dir`` that an interrupted run left.

    Only folders that are older than ``max_age`` seconds and whose process has ended are removed.
    """
    pattern = re.compile(re.escape(dest_dir.name) + r"\.(?:tmp|old)(\d+)-[0-9a-f]+$")
    try:
        entries = list(dest_dir.parent.iterdir())
    except OSError:
        return
    for entry in entries:
        m = pattern.match(entry.name)
        if m is None or process_alive(int(m.group(1))):
            continue
        try:
            if time.time() - entry.stat().st_mtime > max_age:
                shutil.rmtree(entry, ignore_errors=True)
        except OSError:
            continue


def _download_and_extract(entry: dict, dest_dir: Path, label: str, is_complete=None) -> None:
    """Download the ZIP of a registry ``entry``, verify it and extract it into ``dest_dir``.

    The archive is downloaded and extracted into a temporary folder next to ``dest_dir``, which is renamed to
    ``dest_dir`` when everything succeeded: an interrupted run leaves no partial ``dest_dir``, and processes that
    start with an empty cache at the same time do not share a file. ``is_complete`` (optional) tells whether
    ``dest_dir`` is already complete; a ``dest_dir`` that is not complete (left by an older version) is replaced.
    ``label`` names the bundle in the error message of a checksum mismatch.
    """
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    _remove_stale(dest_dir)
    tmp = dest_dir.parent / f"{dest_dir.name}.tmp{os.getpid()}-{uuid.uuid4().hex[:8]}"
    tmp.mkdir()
    try:
        archive = tmp / "_download.zip"
        download(entry["url"], archive, entry["sha256"], label)
        with zipfile.ZipFile(archive) as zf:
            _safe_extract_zip(zf, tmp)
        archive.unlink(missing_ok=True)
        try:
            os.replace(tmp, dest_dir)
        except OSError:
            # dest_dir exists: another process finished first, or an older partial extraction is there
            if is_complete is not None and is_complete():
                return
            # The folder is moved aside, not deleted: it may be a complete folder that another process has just
            # put there. Folders left aside are removed by ``_remove_stale`` once they are old.
            with contextlib.suppress(OSError):
                os.replace(dest_dir, dest_dir.parent / f"{dest_dir.name}.old{os.getpid()}-{uuid.uuid4().hex[:8]}")
            try:
                os.replace(tmp, dest_dir)
            except OSError:
                if is_complete is None or not is_complete():
                    raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def ensure_bundle(bundle_name: str, *, registry: dict | None = None) -> Path:
    """Download (if needed) a bundle of shared libraries and return the folder it is unpacked in.

    A bundle whose ``provides`` entries are file name stems (``libpolytopesolver4`` for the
    files ``libpolytopesolver4.so`` and ``libpolytopesolver4SSE.so``) is complete when the folder holds a file for
    every stem; a platform entry can have its own ``provides`` list, which replaces the one of the bundle for that
    platform. The bundle is downloaded, verified and cached like a bundle of executables
    (:func:`ensure_binary`).

    Raises
    ------
    FileNotFoundError
        If the registry has no bundle of this name, or none for this platform.
    """
    registry = _default_registry() if registry is None else registry
    bundle = registry.get(bundle_name)
    if bundle is None:
        raise FileNotFoundError(f"No bundle {bundle_name!r} in the registry.")
    key = platform_key()
    entry = bundle.get("platforms", {}).get(key)
    if entry is None:
        raise FileNotFoundError(f"No bundle {bundle_name!r} for platform {key!r}.")
    dest_dir = _cache_dir() / f"{bundle_name}-{bundle['version']}-{key}"

    provides = entry.get("provides", bundle.get("provides", []))

    def _complete() -> bool:
        return dest_dir.is_dir() and all(any(dest_dir.glob(stem + "*")) for stem in provides)

    if not _complete():
        _download_and_extract(entry, dest_dir, f"{bundle_name!r} ({key})", _complete)
        if not _complete():
            raise FileNotFoundError(
                f"The extracted bundle at {dest_dir} lacks files for {provides}."
            )
    return dest_dir


def ensure_binary(executable: str, *, registry: dict | None = None) -> Path:
    """Download (if needed) and return the path to a bundled ``executable``.

    Consults the registry for the current platform, downloads the pinned ZIP,
    verifies its SHA256, extracts it into the cache, and returns the executable
    path. Raises ``FileNotFoundError`` if no bundle for this platform is hosted.
    Pass ``registry`` to consult an alternate bundle registry in place of the
    built-in one (mainly for tests or a custom manifest).
    """
    registry = _default_registry() if registry is None else registry
    bundle_name, bundle = _bundle_for(executable, registry)
    if bundle is None:
        raise FileNotFoundError(
            f"No bundled binary registered for {executable!r}. Install it (e.g. "
            f"`conda install -c bioconda {executable}`) or pass an explicit path."
        )
    key = platform_key()
    entry = bundle.get("platforms", {}).get(key)
    if entry is None:
        raise FileNotFoundError(
            f"No bundled {executable!r} for platform {key!r}. Install it "
            f"(e.g. `conda install -c bioconda {executable}`), set "
            f"{_ENV_VARS.get(executable, 'the binary path')}, or pass binary=."
        )

    # Windows bundles ship the executable with a .exe suffix (e.g. hmmsearch.exe,
    # blastp.exe); prefer that on Windows but tolerate a bare name too.
    candidates = [f"{executable}.exe", executable] if key.startswith("windows-") else [executable]
    dest_dir = _cache_dir() / f"{bundle_name}-{bundle['version']}-{key}"

    def _find_exe() -> Path | None:
        return next((dest_dir / name for name in candidates if (dest_dir / name).is_file()), None)

    cached = _find_exe()
    if cached is not None:
        # Re-applied on the cached path too, not only after extraction: a stale
        # cache dir may only have the one executable it was asked for marked,
        # leaving the rest unusable.
        _make_executable(cached)
        return cached

    _download_and_extract(entry, dest_dir, f"{executable!r} ({key})", lambda: _find_exe() is not None)
    exe = _find_exe()
    if exe is None:
        raise FileNotFoundError(
            f"None of {candidates} found in the extracted bundle at {dest_dir}."
        )
    # Every executable the bundle provides, not just the one asked for. The BLAST
    # bundle ships blastp *and* makeblastdb; marking only the requested one would
    # leave the other non-executable.
    for provided in bundle.get("provides", []):
        for name in ([f"{provided}.exe", provided] if key.startswith("windows-") else [provided]):
            sibling = dest_dir / name
            if sibling.is_file():
                _make_executable(sibling)
    return exe


def autofetch_enabled() -> bool:
    """Whether lazy first-use downloads are allowed.

    On by default (the zero-setup behaviour). Set ``RAVEN_PYTHON_AUTOFETCH`` to
    ``0``, ``false``, ``no`` or ``off`` (any case) to disable, so :func:`resolve_binary`
    stops at PATH and never reaches the network. A copy in the cache is not used
    either, so leave the variable unset on a machine that works from a copied cache.
    """
    val = os.environ.get(_AUTOFETCH_ENV)
    return val is None or val.strip().lower() not in _AUTOFETCH_OFF


def resolve_binary(executable: str, *, binary: str | os.PathLike | None = None) -> str:
    """Resolve an executable to a path: arg → env var → PATH → bundled ZIP → error.

    The bundled-ZIP step is skipped when auto-fetch is disabled
    (:func:`autofetch_enabled`); resolution then stops at PATH and raises an actionable
    error without downloading.
    """
    if binary is not None:
        return os.fspath(binary)
    env_var = _ENV_VARS.get(executable)
    if env_var and os.environ.get(env_var):
        return os.environ[env_var]
    found = shutil.which(executable)
    if found:
        return found
    hint = (
        f"Install it (e.g. `conda install -c bioconda {executable}`), put it on "
        f"PATH, set {env_var or 'the binary path'}, pass binary=, or run "
        f"`raven-toolbox-binaries`"
    )
    if not autofetch_enabled():
        raise FileNotFoundError(
            f"Could not find {executable!r} and auto-fetch is disabled "
            f"({_AUTOFETCH_ENV}={os.environ.get(_AUTOFETCH_ENV)!r}). {hint}."
        )
    try:
        return os.fspath(ensure_binary(executable))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Could not find {executable!r}. {hint}. ({exc})") from exc


# --------------------------------------------------------------------------- #
# Provisioning a whole set (used by the raven-toolbox-binaries CLI)
# --------------------------------------------------------------------------- #
@dataclass
class BinaryStatus:
    """Outcome of provisioning one executable.

    ``status`` is one of ``"present"`` (already on PATH / via env var),
    ``"downloaded"`` (fetched from a bundle in this call), ``"unavailable"`` (no bundle
    hosted for this OS and architecture; install via conda or WSL2), or ``"error"`` (download or
    verification failed). ``detail`` is the path for the statuses ``"present"`` and
    ``"downloaded"`` and a message otherwise.
    """

    executable: str
    status: str
    detail: str


def executables_for_set(set_name: str) -> tuple[str, ...]:
    """Return the executables in a named set (``"all"`` = the union of every set)."""
    if set_name == "all":
        seen: list[str] = []
        for execs in BINARY_SETS.values():
            seen.extend(e for e in execs if e not in seen)
        return tuple(seen)
    try:
        return BINARY_SETS[set_name]
    except KeyError:
        raise ValueError(
            f"Unknown binary set {set_name!r}. Choose from "
            f"{sorted(BINARY_SETS) + ['all']}."
        ) from None


def provision_binaries(
    executables: tuple[str, ...] | list[str],
    *,
    registry: dict | None = None,
    prefer_existing: bool = True,
) -> list[BinaryStatus]:
    """Ensure each executable is available, reporting per-tool outcomes.

    With ``prefer_existing`` (default) a tool already on PATH or pointed at by its
    env var is left as-is (``"present"``) and not downloaded. Otherwise the bundle
    is fetched via :func:`ensure_binary` (``registry``, if given, is forwarded to
    it in place of the built-in registry). A missing platform bundle is recorded as
    ``"unavailable"`` and a failed download as ``"error"``, so a caller can report the
    whole set at once.
    """
    out: list[BinaryStatus] = []
    for exe in executables:
        if prefer_existing:
            env_var = _ENV_VARS.get(exe)
            existing = (os.environ.get(env_var) if env_var else None) or shutil.which(exe)
            if existing:
                out.append(BinaryStatus(exe, "present", existing))
                continue
        try:
            out.append(BinaryStatus(exe, "downloaded", str(ensure_binary(exe, registry=registry))))
        except FileNotFoundError as exc:
            out.append(BinaryStatus(exe, "unavailable", str(exc)))
        except (ValueError, OSError, zipfile.BadZipFile) as exc:
            out.append(BinaryStatus(exe, "error", str(exc)))
    return out
