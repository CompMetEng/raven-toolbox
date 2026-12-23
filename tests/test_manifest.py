"""Tests for the data/binary manifest loader (manifest.py) and its wiring into the
resolvers. Uses file:// URLs + a tmp manifest to avoid the network."""
import hashlib
import json
from pathlib import Path

import pytest

from raven_toolbox import binaries, data, manifest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


@pytest.fixture
def clean_registries():
    """Snapshot and restore the live registries so a test's loads don't leak."""
    data_snap = dict(data._DATA_REGISTRY)
    bin_snap = dict(binaries._REGISTRY)
    data._DATA_REGISTRY.clear()
    binaries._REGISTRY.clear()
    yield
    data._DATA_REGISTRY.clear()
    data._DATA_REGISTRY.update(data_snap)
    binaries._REGISTRY.clear()
    binaries._REGISTRY.update(bin_snap)


def _write_manifest(tmp_path: Path, payload: dict) -> Path:
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    return p


def test_converters_strip_to_registry_shapes():
    m = {
        "manifest_version": 1,
        "data": {
            "kegg": {
                "version": "kegg116",
                "license": "metadata that the registry should drop",
                "files": {"x.gz": {"url": "https://e/x.gz", "sha256": "a" * 64, "bytes": 5}},
            }
        },
        "binaries": {
            "diamond": {
                "version": "2.1.9",
                "provides": ["diamond"],
                "license": "GPL-3.0-only",
                "platforms": {"linux-x86_64": {"url": "https://e/d.zip", "sha256": "b" * 64, "bytes": 9}},
            }
        },
    }
    assert manifest.to_data_registry(m) == {
        "kegg": {"version": "kegg116", "files": {"x.gz": {"url": "https://e/x.gz", "sha256": "a" * 64}}}
    }
    assert manifest.to_binary_registry(m) == {
        "diamond": {
            "version": "2.1.9",
            "provides": ["diamond"],
            "platforms": {"linux-x86_64": {"url": "https://e/d.zip", "sha256": "b" * 64}},
        }
    }


def test_binary_registry_keeps_the_provides_list_of_a_platform():
    m = {
        "manifest_version": 1,
        "binaries": {
            "b": {
                "version": "v1",
                "provides": ["x", "y"],
                "platforms": {
                    "linux-x86_64": {"url": "https://e/b.zip", "sha256": "c" * 64},
                    "macos-arm64": {"url": "https://e/a.zip", "sha256": "d" * 64, "bytes": 3, "provides": ["x"]},
                },
            }
        },
    }
    reg = manifest.to_binary_registry(m)["b"]
    assert reg["provides"] == ["x", "y"]
    assert reg["platforms"]["linux-x86_64"] == {"url": "https://e/b.zip", "sha256": "c" * 64}
    assert reg["platforms"]["macos-arm64"] == {"url": "https://e/a.zip", "sha256": "d" * 64, "provides": ["x"]}


def test_load_manifest_rejects_unknown_version(tmp_path):
    p = _write_manifest(tmp_path, {"manifest_version": 999})
    with pytest.raises(ValueError, match="manifest_version"):
        manifest.load_manifest(p)


def test_load_manifest_requires_a_source(monkeypatch):
    monkeypatch.delenv(manifest.ENV_MANIFEST, raising=False)
    with pytest.raises(ValueError, match="No manifest source"):
        manifest.load_manifest()


def test_load_into_registries_populates_both(tmp_path, clean_registries):
    p = _write_manifest(
        tmp_path,
        {
            "manifest_version": 1,
            "data": {"kegg": {"version": "v1", "files": {"a": {"url": "https://e/a", "sha256": "0" * 64}}}},
            "binaries": {"diamond": {"version": "2", "provides": ["diamond"], "platforms": {}}},
        },
    )
    manifest.load_into_registries(p)
    assert data._DATA_REGISTRY["kegg"]["version"] == "v1"
    assert binaries._REGISTRY["diamond"]["provides"] == ["diamond"]


def test_resolver_lazy_autoload_via_env(tmp_path, monkeypatch, clean_registries):
    # A real artefact file served over file://, registered through the manifest.
    artefact = tmp_path / "reference_model.yml.gz"
    artefact.write_bytes(b"hello kegg")
    payload = {
        "manifest_version": 1,
        "data": {
            "kegg": {
                "version": "kegg-test",
                "files": {
                    artefact.name: {"url": artefact.as_uri(), "sha256": _sha256(artefact.read_bytes())}
                },
            }
        },
    }
    manifest_path = _write_manifest(tmp_path, payload)
    monkeypatch.setenv(manifest.ENV_MANIFEST, str(manifest_path))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    # _DATA_REGISTRY is empty; ensure_data_file must lazily load the manifest and fetch.
    got = data.ensure_data_file("kegg", artefact.name)
    assert got.read_bytes() == b"hello kegg"
    assert data._DATA_REGISTRY["kegg"]["version"] == "kegg-test"


@pytest.mark.parametrize("name", ["manifest.json", "manifest.example.json"])
def test_repo_manifests_are_valid(name):
    m = manifest.load_manifest(REPO_ROOT / "data" / name)
    # Both must convert cleanly to the runtime registry shapes.
    manifest.to_data_registry(m)
    manifest.to_binary_registry(m)


def test_repo_manifest_lists_the_solver_library_bundles():
    reg = manifest.to_binary_registry(manifest.load_manifest(REPO_ROOT / "data" / "manifest.json"))
    for name, platforms in (
        ("polytopesolver", {"linux-x86_64", "macos-arm64", "macos-x86_64", "windows-x86_64"}),
        ("polytopesolver-openmp", {"linux-x86_64"}),
    ):
        bundle = reg[name]
        assert bundle["version"] == "v1"
        assert bundle["provides"] == ["libpolytopesolver0", "libpolytopesolver1", "libpolytopesolver4"]
        assert set(bundle["platforms"]) == platforms
        for key, entry in bundle["platforms"].items():
            assert entry["url"] == (
                f"https://github.com/CompMetEng/toolbox-assets/releases/download/polytopesolver-v1/{name}-v1-{key}.zip"
            )
            assert len(entry["sha256"]) == 64


def test_baked_binary_registry_matches_the_repo_manifest():
    expected = manifest.to_binary_registry(manifest.load_manifest(REPO_ROOT / "data" / "manifest.json"))
    assert binaries._REGISTRY == expected


def test_matlab_only_bundles_are_not_in_the_python_registry():
    m = manifest.load_manifest(REPO_ROOT / "data" / "manifest.json")
    assert set(m["binaries"]) & manifest.MATLAB_ONLY_BUNDLES  # the manifest lists them
    assert not set(manifest.to_binary_registry(m)) & manifest.MATLAB_ONLY_BUNDLES


def test_command_line_tools_have_a_bundle_for_macos_on_intel():
    reg = manifest.to_binary_registry(manifest.load_manifest(REPO_ROOT / "data" / "manifest.json"))
    for name in ("blast", "diamond", "hmmer"):
        assert "macos-x86_64" in reg[name]["platforms"], name


def test_manifest_of_the_environment_replaces_the_shipped_entry(tmp_path, monkeypatch, clean_registries):
    """The registries that raven-toolbox ships are not empty."""
    artefact = tmp_path / "a"
    artefact.write_bytes(b"mine")
    files = {"a": {"url": artefact.as_uri(), "sha256": _sha256(b"mine")}}
    shipped = {"version": "shipped", "files": {"a": {"url": "file:///none", "sha256": "0" * 64}}}
    data._DATA_REGISTRY.update({"kegg": shipped, "transporters": shipped})
    path = _write_manifest(tmp_path, {"manifest_version": 1,
                                      "data": {"kegg": {"version": "mine", "files": files}}})
    monkeypatch.setenv(manifest.ENV_MANIFEST, str(path))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    assert data.ensure_data_file("kegg", "a").read_bytes() == b"mine"
    assert data._DATA_REGISTRY["transporters"]["version"] == "shipped"
