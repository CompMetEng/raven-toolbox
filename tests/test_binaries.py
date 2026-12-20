"""Tests for raven_toolbox.binaries (binary resolution + bundled-ZIP provisioning)."""
import hashlib
import os
import shutil
import stat
import zipfile
from pathlib import Path

import pytest

from raven_toolbox import binaries

_WINDOWS = os.name == "nt"


def test_resolve_explicit_path():
    assert binaries.resolve_binary("blastp", binary="/opt/x/blastp") == "/opt/x/blastp"


def test_resolve_env_var(monkeypatch):
    monkeypatch.setenv("RAVEN_PYTHON_DIAMOND", "/custom/diamond")
    assert binaries.resolve_binary("diamond") == "/custom/diamond"


@pytest.mark.skipif(not shutil.which("blastp"), reason="blastp not installed")
def test_resolve_via_path():
    assert binaries.resolve_binary("blastp") == shutil.which("blastp")


def test_resolve_unresolvable_raises(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _: None)
    # 'mafft' has no hosted bundle (only blast/diamond/hmmer are), so resolution
    # has nothing to download and must raise — hermetic, no network.
    with pytest.raises(FileNotFoundError, match="Could not find"):
        binaries.resolve_binary("mafft")


def test_default_registry_urls_point_at_toolbox_assets():
    # Guard against a straggler/old host slipping into the baked registries.
    from raven_toolbox import data as data_mod

    urls = [p["url"] for b in binaries._REGISTRY.values() for p in b["platforms"].values()]
    urls += [
        f["url"] for d in data_mod._DATA_REGISTRY.values() for f in d["files"].values()
    ]
    assert urls, "registries should not be empty"
    assert all("/CompMetEng/toolbox-assets/releases/download/" in u for u in urls), urls


# --------------------------------------------------------------------------- #
# Auto-fetch toggle (RAVEN_PYTHON_AUTOFETCH)
# --------------------------------------------------------------------------- #
def test_autofetch_enabled_default_and_off(monkeypatch):
    monkeypatch.delenv("RAVEN_PYTHON_AUTOFETCH", raising=False)
    assert binaries.autofetch_enabled() is True
    for off in ("0", "false", "No", "OFF"):
        monkeypatch.setenv("RAVEN_PYTHON_AUTOFETCH", off)
        assert binaries.autofetch_enabled() is False
    monkeypatch.setenv("RAVEN_PYTHON_AUTOFETCH", "1")
    assert binaries.autofetch_enabled() is True


def test_resolve_skips_download_when_autofetch_off(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _: None)
    monkeypatch.setenv("RAVEN_PYTHON_AUTOFETCH", "0")

    def boom(*a, **k):  # ensure_binary must NOT be reached
        raise AssertionError("ensure_binary called despite auto-fetch disabled")

    monkeypatch.setattr(binaries, "ensure_binary", boom)
    with pytest.raises(FileNotFoundError, match="auto-fetch is disabled"):
        binaries.resolve_binary("diamond")


# --------------------------------------------------------------------------- #
# Binary sets + provisioning
# --------------------------------------------------------------------------- #
def test_executables_for_set():
    assert binaries.executables_for_set("runtime") == ("blastp", "makeblastdb", "diamond", "hmmsearch")
    assert binaries.executables_for_set("build") == ("hmmbuild", "mafft", "cd-hit")
    # 'all' is the de-duplicated union of every set, order preserved.
    assert binaries.executables_for_set("all") == (
        "blastp", "makeblastdb", "diamond", "hmmsearch", "hmmbuild", "mafft", "cd-hit",
    )
    with pytest.raises(ValueError, match="Unknown binary set"):
        binaries.executables_for_set("nope")


def test_provision_prefers_existing(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda exe: "/usr/bin/diamond" if exe == "diamond" else None)
    [res] = binaries.provision_binaries(["diamond"])
    assert res.status == "present"
    assert res.detail == "/usr/bin/diamond"


def test_provision_unavailable_when_no_bundle(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _: None)
    [res] = binaries.provision_binaries(["diamond"], registry={})
    assert res.status == "unavailable"
    assert res.executable == "diamond"


def test_provision_downloads_when_missing(tmp_path, monkeypatch):
    exe = tmp_path / "diamond"
    exe.write_text("#!/bin/sh\necho hi\n")
    archive = tmp_path / "diamond.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(exe, "diamond")
    sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    registry = {
        "diamond": {
            "version": "1.0", "provides": ["diamond"],
            "platforms": {binaries.platform_key(): {"url": archive.as_uri(), "sha256": sha}},
        }
    }
    monkeypatch.setattr(shutil, "which", lambda _: None)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    [res] = binaries.provision_binaries(["diamond"], registry=registry)
    assert res.status == "downloaded"
    assert Path(res.detail).name == "diamond"


def test_ensure_binary_windows_exe_suffix(tmp_path, monkeypatch):
    # On Windows the bundle ships hmmsearch.exe; ensure_binary must look it up and
    # return it under the .exe name (otherwise Windows bundles never resolve).
    archive = tmp_path / "hmmer.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("hmmsearch.exe", "MZ binary")
        zf.writestr("cygwin1.dll", "dll")
    sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    registry = {
        "hmmer": {
            "version": "3.3.2", "provides": ["hmmsearch"],
            "platforms": {"windows-x86_64": {"url": archive.as_uri(), "sha256": sha}},
        }
    }
    monkeypatch.setattr(binaries, "platform_key", lambda: "windows-x86_64")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    path = binaries.ensure_binary("hmmsearch", registry=registry)
    assert Path(path).name == "hmmsearch.exe"
    assert Path(path).exists()


def test_platform_key_format():
    key = binaries.platform_key()
    assert "-" in key
    os_part, arch = key.split("-", 1)
    assert os_part in {"linux", "macos", "windows"} or os_part  # tolerant


def test_ensure_binary_downloads_verifies_extracts(tmp_path, monkeypatch):
    # Build a fake bundle ZIP containing an executable, served via file:// URL.
    exe = tmp_path / "footool"
    exe.write_text("#!/bin/sh\necho hi\n")
    archive = tmp_path / "footool.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(exe, "footool")
    sha = hashlib.sha256(archive.read_bytes()).hexdigest()

    registry = {
        "footool": {
            "version": "1.0",
            "provides": ["footool"],
            "platforms": {binaries.platform_key(): {"url": archive.as_uri(), "sha256": sha}},
        }
    }
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    path = binaries.ensure_binary("footool", registry=registry)
    assert Path(path).exists()
    assert Path(path).name == "footool"
    # cached on second call (same path, no re-download needed)
    assert binaries.ensure_binary("footool", registry=registry) == path


def test_ensure_binary_sha_mismatch(tmp_path, monkeypatch):
    archive = tmp_path / "x.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("footool", "data")
    registry = {
        "footool": {"version": "1", "provides": ["footool"],
                    "platforms": {binaries.platform_key(): {"url": archive.as_uri(), "sha256": "deadbeef"}}}
    }
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        binaries.ensure_binary("footool", registry=registry)


def test_ensure_binary_unhosted_platform_raises(tmp_path):
    registry = {"footool": {"version": "1", "provides": ["footool"], "platforms": {}}}
    with pytest.raises(FileNotFoundError, match="No bundled"):
        binaries.ensure_binary("footool", registry=registry)


def test_ensure_binary_rejects_path_traversal_zip(tmp_path, monkeypatch):
    # A ZIP whose member escapes the extraction dir must be refused, not written
    # outside the cache (ZipFile.extractall has no traversal guard of its own).
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("footool", "ok")
        zf.writestr("../escape.txt", "pwned")
    sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    registry = {
        "footool": {
            "version": "1.0",
            "provides": ["footool"],
            "platforms": {binaries.platform_key(): {"url": archive.as_uri(), "sha256": sha}},
        }
    }
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    with pytest.raises(ValueError, match="path traversal"):
        binaries.ensure_binary("footool", registry=registry)
    assert not (tmp_path / "escape.txt").exists()


def test_ensure_binary_rejects_symlink_zip(tmp_path, monkeypatch):
    # A ZIP member flagged as a symlink must be refused: extractall would
    # recreate it as a real symlink whose target the path guard never validates,
    # so it could point outside the cache dir.
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("footool", "ok")
        link = zipfile.ZipInfo("escape")
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(link, "/etc/passwd")
    sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    registry = {
        "footool": {
            "version": "1.0",
            "provides": ["footool"],
            "platforms": {binaries.platform_key(): {"url": archive.as_uri(), "sha256": sha}},
        }
    }
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    with pytest.raises(ValueError, match="symlink"):
        binaries.ensure_binary("footool", registry=registry)


def test_ensure_binary_passes_download_timeout(tmp_path, monkeypatch):
    # The download must use a socket timeout so a stalled server can't hang the
    # process forever. Spy on urlopen to confirm a positive timeout is forwarded.
    exe = tmp_path / "footool"
    exe.write_text("#!/bin/sh\necho hi\n")
    archive = tmp_path / "footool.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(exe, "footool")
    sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    registry = {
        "footool": {
            "version": "1.0",
            "provides": ["footool"],
            "platforms": {binaries.platform_key(): {"url": archive.as_uri(), "sha256": sha}},
        }
    }
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    seen = {}
    real_urlopen = binaries.urlopen

    def spy(url, *args, **kwargs):
        seen["timeout"] = kwargs.get("timeout")
        return real_urlopen(url, *args, **kwargs)

    monkeypatch.setattr(binaries, "urlopen", spy)
    binaries.ensure_binary("footool", registry=registry)
    assert isinstance(seen["timeout"], (int, float)) and seen["timeout"] > 0


def _two_tool_bundle(tmp_path):
    """A bundle providing two executables, like BLAST's blastp + makeblastdb."""
    archive = tmp_path / "blast.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("blastp", "#!/bin/sh\nexit 0\n")
        zf.writestr("makeblastdb", "#!/bin/sh\nexit 0\n")
    sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    return {
        "blast": {
            "version": "2.17.0",
            "provides": ["blastp", "makeblastdb"],
            "platforms": {binaries.platform_key(): {"url": archive.as_uri(), "sha256": sha}},
        }
    }


@pytest.mark.skipif(_WINDOWS, reason="the execute bit is meaningless on Windows")
def test_every_executable_in_a_bundle_is_made_executable(tmp_path, monkeypatch):
    """Not only the one that triggered the download.

    zipfile does not restore Unix permissions, so an extracted file is not
    executable. Marking only the requested one leaves the rest of the bundle
    unusable -- fetching blastp then calling makeblastdb would raise
    PermissionError.
    """
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    registry = _two_tool_bundle(tmp_path)

    fetched = binaries.ensure_binary("blastp", registry=registry)

    sibling = Path(fetched).parent / "makeblastdb"
    assert sibling.stat().st_mode & stat.S_IXUSR, "the other tool in the bundle is not executable"


@pytest.mark.skipif(_WINDOWS, reason="the execute bit is meaningless on Windows")
def test_a_cached_bundle_is_repaired_rather_than_trusted(tmp_path, monkeypatch):
    """A cached bundle missing the execute bit is repaired, not trusted as valid."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    registry = _two_tool_bundle(tmp_path)

    fetched = Path(binaries.ensure_binary("blastp", registry=registry))
    fetched.chmod(0o644)  # simulate a bundle cached without the execute bit

    again = Path(binaries.ensure_binary("blastp", registry=registry))

    assert again == fetched, "expected the cached copy, not a fresh download"
    assert again.stat().st_mode & stat.S_IXUSR


# --------------------------------------------------------------------------- #
# Bundles of shared libraries (ensure_bundle)
# --------------------------------------------------------------------------- #
def _registry(url, sha):
    key = binaries.platform_key()
    return {
        "polytopesolver": {
            "version": "t1",
            "provides": ["libpolytopesolver4"],
            "platforms": {key: {"url": url, "sha256": sha}},
        }
    }


def test_ensure_bundle_downloads_verifies_and_caches(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    archive = tmp_path / "b.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("libpolytopesolver4.so", b"x")
        zf.writestr("libpolytopesolver4SSE.so", b"x")
    reg = _registry(archive.as_uri(), binaries._sha256(archive))
    folder = binaries.ensure_bundle("polytopesolver", registry=reg)
    assert (folder / "libpolytopesolver4.so").is_file()
    archive.unlink()  # the second call needs no download
    assert binaries.ensure_bundle("polytopesolver", registry=reg) == folder


def test_ensure_bundle_rejects_a_wrong_checksum(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    archive = tmp_path / "b.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("libpolytopesolver4.so", b"x")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        binaries.ensure_bundle("polytopesolver", registry=_registry(archive.as_uri(), "0" * 64))


def test_ensure_bundle_unknown_bundle_or_platform(monkeypatch):
    with pytest.raises(FileNotFoundError, match="No bundle"):
        binaries.ensure_bundle("polytopesolver", registry={})
    reg = {"polytopesolver": {"version": "t1", "provides": [], "platforms": {"plan9-mips": {"url": "u", "sha256": "s"}}}}
    with pytest.raises(FileNotFoundError, match="platform"):
        binaries.ensure_bundle("polytopesolver", registry=reg)


def test_ensure_bundle_leaves_no_partial_folder_after_a_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    archive = tmp_path / "b.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("libpolytopesolver4.so", b"x")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        binaries.ensure_bundle("polytopesolver", registry=_registry(archive.as_uri(), "0" * 64))
    # neither the final folder nor a temporary one is left, so a later run downloads again
    assert list((tmp_path / "cache" / "raven_toolbox" / "binaries").iterdir()) == []


def test_ensure_bundle_replaces_an_incomplete_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    archive = tmp_path / "b.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("libpolytopesolver4.so", b"x")
    reg = _registry(archive.as_uri(), binaries._sha256(archive))
    key = binaries.platform_key()
    stale = tmp_path / "cache" / "raven_toolbox" / "binaries" / f"polytopesolver-t1-{key}"
    stale.mkdir(parents=True)
    (stale / "other.txt").write_text("left over")  # no solver file: not complete
    folder = binaries.ensure_bundle("polytopesolver", registry=reg)
    assert folder == stale and (folder / "libpolytopesolver4.so").is_file()
    # the folder that was there is moved aside, not deleted in place
    aside = list(stale.parent.glob(f"{stale.name}.old*"))
    assert len(aside) == 1 and (aside[0] / "other.txt").is_file()


def test_stale_temporary_and_aside_folders_are_removed_by_pid_and_age(tmp_path, monkeypatch):
    import os
    import subprocess
    import sys
    import time

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    archive = tmp_path / "b.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("libpolytopesolver4.so", b"x")
    reg = _registry(archive.as_uri(), binaries._sha256(archive))
    cache = tmp_path / "cache" / "raven_toolbox" / "binaries"
    name = f"polytopesolver-t1-{binaries.platform_key()}"
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    day_ago = time.time() - 2 * 86400
    made = {}
    for label, pid, age in (
        ("dead_old_tmp", proc.pid, day_ago),
        ("dead_old_aside", proc.pid, day_ago),
        ("dead_young", proc.pid, time.time()),
        ("alive_old", os.getpid(), day_ago),
    ):
        kind = "old" if label.endswith("aside") else "tmp"
        folder = cache / f"{name}.{kind}{pid}-{label.encode().hex()}"
        folder.mkdir(parents=True)
        os.utime(folder, (age, age))
        made[label] = folder
    binaries.ensure_bundle("polytopesolver", registry=reg)
    assert not made["dead_old_tmp"].exists() and not made["dead_old_aside"].exists()
    assert made["dead_young"].exists() and made["alive_old"].exists()


def test_ensure_bundle_uses_the_provides_list_of_the_platform(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    archive = tmp_path / "b.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("libpolytopesolver4.so", b"x")
    reg = _registry(archive.as_uri(), binaries._sha256(archive))
    key = binaries.platform_key()
    reg["polytopesolver"]["provides"] = ["libpolytopesolver4", "cpuInfo"]
    with pytest.raises(FileNotFoundError, match="lacks files"):
        binaries.ensure_bundle("polytopesolver", registry=reg)
    reg["polytopesolver"]["platforms"][key]["provides"] = ["libpolytopesolver4"]
    folder = binaries.ensure_bundle("polytopesolver", registry=reg)
    assert (folder / "libpolytopesolver4.so").is_file()


def test_process_alive_tells_a_running_process_from_an_ended_one():
    import subprocess
    import sys

    assert binaries.process_alive(os.getpid())
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    assert not binaries.process_alive(proc.pid)


class _FakeKernel32:
    """The three functions of the Windows API that the process test uses."""

    def __init__(self, handle, exit_code=0, exit_code_ok=True):
        self.handle, self.exit_code, self.exit_code_ok = handle, exit_code, exit_code_ok
        self.closed = []
        self.opened_with = None

    def OpenProcess(self, access, inherit, pid):  # noqa: N802
        self.opened_with = (access, inherit, pid)
        return self.handle

    def GetExitCodeProcess(self, handle, ref):  # noqa: N802
        ref._obj.value = self.exit_code
        return self.exit_code_ok

    def CloseHandle(self, handle):  # noqa: N802
        self.closed.append(handle)


def test_windows_process_test_reads_the_exit_code_and_does_not_signal(monkeypatch):
    import ctypes

    alive = _FakeKernel32(handle=1234, exit_code=259)
    assert binaries._windows_process_alive(42, alive)
    assert alive.opened_with == (0x1000, False, 42)  # query rights only, no right to end the process
    assert len(alive.closed) == 1
    ended = _FakeKernel32(handle=1234, exit_code=0)
    assert not binaries._windows_process_alive(42, ended)
    assert len(ended.closed) == 1
    unreadable = _FakeKernel32(handle=1234, exit_code_ok=False)
    assert binaries._windows_process_alive(42, unreadable)
    # no handle: access denied means that the process exists, an invalid id (87) that it does not
    gone = _FakeKernel32(handle=None)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 87, raising=False)
    assert not binaries._windows_process_alive(42, gone)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 5, raising=False)
    assert binaries._windows_process_alive(42, gone)


def test_process_alive_does_not_use_os_kill_on_windows(monkeypatch):
    calls = []
    monkeypatch.setattr(binaries, "_is_windows", lambda: True)
    monkeypatch.setattr(binaries, "_windows_process_alive", lambda pid: calls.append(pid) or True)
    monkeypatch.setattr(binaries.os, "kill", lambda *a: pytest.fail("os.kill ends a process on Windows"))
    assert binaries.process_alive(7) and calls == [7]
