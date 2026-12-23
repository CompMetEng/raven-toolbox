#!/usr/bin/env python3
"""Build ``raven-toolbox-<version>-full.zip``: the package with everything it downloads on first use.

    python scripts/build_full_package.py dist/raven_toolbox-3.0.0* --out full

The ZIP holds the given distribution files (wheel and source archive) and a cache folder with the binaries
of every platform and all data files in the registries of the installed raven_toolbox. Each download is
checked against the SHA256 of its registry entry. The Python dependencies are not included.
"""

import argparse
import os
import shutil
import tempfile
from pathlib import Path

import raven_toolbox
from raven_toolbox import binaries, data

README = """\
raven-toolbox {version}, full package
https://github.com/CompMetEng/raven-toolbox

Contents
  - raven_toolbox-{version}-py3-none-any.whl: the Python package
  - raven_toolbox-{version}.tar.gz: its source code
  - cache/raven_toolbox: the binaries for Linux, macOS and Windows, the KEGG data with the HMM libraries,
    and the transporter and BRENDA data

Installation
  1. Install the wheel with pip. The Python dependencies, for example cobra, are not in this package; pip
     downloads them unless they are installed already.
  2. Copy the folder cache/raven_toolbox to the folder .cache in your home folder, on every platform. When
     the environment variable XDG_CACHE_HOME is set, copy it to that folder instead.

raven-toolbox then finds these files and does not download them. It unpacks the KEGG data in the cache at
first use, so the folder must be writable at that time.

Documentation: https://raven-docs.readthedocs.io
"""


def fill_cache(cache_home: Path) -> None:
    """Download every binary bundle and data file of the registries into the cache under ``cache_home``."""
    os.environ["XDG_CACHE_HOME"] = str(cache_home)
    for name, bundle in binaries._REGISTRY.items():
        for platform, entry in bundle["platforms"].items():
            folder = f"{name}-{bundle['version']}-{platform}"
            print(folder, flush=True)
            binaries._download_and_extract(entry, binaries._cache_dir() / folder, folder)
            for file in (binaries._cache_dir() / folder).rglob("*"):
                if file.is_file():
                    binaries._make_executable(file)
    for dataset, bundle in data._DATA_REGISTRY.items():
        for filename in bundle["files"]:
            print(f"{dataset}/{filename}", flush=True)
            data.ensure_data_file(dataset, filename)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dist", type=Path, nargs="+", help="the wheel and the source archive")
    parser.add_argument("--out", type=Path, default=Path("."), help="folder for the ZIP (default: this folder)")
    args = parser.parse_args()

    version = raven_toolbox.__version__
    names = {f"raven_toolbox-{version}-py3-none-any.whl", f"raven_toolbox-{version}.tar.gz"}
    if {path.name for path in args.dist} != names:
        parser.error(f"raven_toolbox {version} is installed, so the files must be {' and '.join(sorted(names))}")

    name = f"raven-toolbox-{version}-full"
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        root = Path(tmp) / name
        root.mkdir()
        for path in args.dist:
            shutil.copy(path, root)
        (root / "README.txt").write_text(README.format(version=version), encoding="utf-8")
        fill_cache(root / "cache")
        archive = shutil.make_archive(str(args.out / name), "zip", tmp, name)
    print(f"{archive}: {Path(archive).stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
