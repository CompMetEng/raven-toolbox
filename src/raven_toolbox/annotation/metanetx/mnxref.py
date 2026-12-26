"""The MNXref tables of MetaNetX: download, storage and lookup.

MNXref links the metabolites and reactions of many databases to MetaNetX entries.
:func:`load_mnxref` builds a :class:`MNXref` from the tables of one release and stores it in the
cache folder; :func:`map_ids_via_mnxref` translates identifiers with it. Entries are numbered in
the order of their sorted ids, and all tables refer to these numbers.
"""
from __future__ import annotations

import hashlib
import logging
import math
import re
import tarfile
import tempfile
import warnings
from bisect import bisect_left
from collections.abc import Iterable, Iterator
from functools import cached_property
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from raven_toolbox.binaries import written_whole
from raven_toolbox.data import _data_cache_dir

logger = logging.getLogger(__name__)

MNXREF_VERSION = "4.5"

_URL = "https://www.metanetx.org/ftp/{version}/mnxref_tsv.tar.gz"
_KEGG_PATHWAY_URL = "https://rest.kegg.jp/link/pathway/reaction"
_METABOLITE_DATABASES = (
    "bigg.metabolite", "kegg.compound", "kegg.drug", "kegg.glycan", "chebi", "hmdb", "lipidmaps",
    "metacyc.compound", "seed.compound",
)
_REACTION_DATABASES = ("bigg.reaction", "kegg.reaction", "metacyc.reaction", "rhea", "seed.reaction")
_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*\.?\d*)")
_FORMULA = re.compile(r"([A-Z][a-z]?\d*(\.\d+)?)+")

_loaded: dict[Path, MNXref] = {}


class LookupTable:
    """Entries per key. ``keys`` is sorted; the entries of ``keys[i]`` are
    ``entries[first[i]:first[i + 1]]``."""

    def __init__(self, keys: list[str], first: np.ndarray, entries: np.ndarray):
        self.keys = keys
        self.first = first
        self.entries = entries

    @classmethod
    def from_pairs(cls, pairs: Iterable[tuple[str, int]]) -> LookupTable:
        grouped: dict[str, set[int]] = {}
        for key, entry in pairs:
            grouped.setdefault(key, set()).add(entry)
        keys = sorted(grouped)
        first = np.cumsum([0, *(len(grouped[key]) for key in keys)])
        entries = np.array([entry for key in keys for entry in sorted(grouped[key])], dtype=np.int64)
        return cls(keys, first, entries)

    def __contains__(self, key: str) -> bool:
        at = bisect_left(self.keys, key)
        return at < len(self.keys) and self.keys[at] == key

    def __getitem__(self, key: str) -> list[int]:
        """The entries of ``key`` in ascending order; an unknown key has none."""
        at = bisect_left(self.keys, key)
        if at == len(self.keys) or self.keys[at] != key:
            return []
        return self.entries[self.first[at]:self.first[at + 1]].tolist()

    def with_prefix(self, prefix: str) -> Iterator[tuple[str, list[int]]]:
        """The keys that start with ``prefix``, without it, and their entries."""
        at = bisect_left(self.keys, prefix)
        while at < len(self.keys) and self.keys[at].startswith(prefix):
            yield self.keys[at][len(prefix):], self.entries[self.first[at]:self.first[at + 1]].tolist()
            at += 1


class MNXref:
    """The tables of one MNXref release, as returned by :func:`load_mnxref`.

    Attributes
    ----------
    version : str
        The release.
    chem_id, chem_name, chem_formula, chem_inchikey : list of str
        The metabolite entries, sorted by id. An entry is present if it occurs in a reaction or is
        linked to BiGG, ChEBI, HMDB, KEGG, LIPID MAPS, MetaCyc or SEED.
    chem_charge : numpy.ndarray
        The charges, NaN if unknown.
    chem_in_rxn : numpy.ndarray
        Whether the entry occurs in a reaction.
    other_ids : set of int
        The numbers of the metabolite entries that only other sources have.
    names, loose_names, chem_xref, skeletons : LookupTable
        Metabolite entries by lower-case name, by name with letters and digits only, by database
        identifier such as ``"chebi:15377"`` and by the first block of the InChIKey.
    chem_deprecated, rxn_deprecated : dict
        The successors of each deprecated id.
    rxn_id, rxn_equation : list of str
        The reactions.
    rxn_first, rxn_met, rxn_comp, rxn_coef : numpy.ndarray
        The participants of reaction ``r`` without H+ and water, at ``rxn_first[r]`` to
        ``rxn_first[r + 1]``: entry, compartment (0 or 1) and coefficient.
    rxn_proton, rxn_water : numpy.ndarray
        The coefficients of H+ and water per reaction and compartment.
    rxn_ec, rxn_pathway : list of frozenset
        The EC numbers and the KEGG pathways per reaction.
    rxn_xref : LookupTable
        Reactions by database identifier such as ``"kegg.reaction:R00299"``.
    """

    _TEXTS = ("chem_id", "chem_name", "chem_formula", "chem_inchikey", "rxn_id", "rxn_equation")
    _ARRAYS = ("chem_charge", "chem_in_rxn", "rxn_first", "rxn_met", "rxn_comp", "rxn_coef",
               "rxn_proton", "rxn_water")
    _TABLES = ("names", "loose_names", "chem_xref", "skeletons", "rxn_xref")

    version: str
    chem_id: list[str]
    chem_name: list[str]
    chem_formula: list[str]
    chem_inchikey: list[str]
    chem_charge: np.ndarray
    chem_in_rxn: np.ndarray
    other_ids: set[int]
    names: LookupTable
    loose_names: LookupTable
    chem_xref: LookupTable
    skeletons: LookupTable
    chem_deprecated: dict[str, list[str]]
    rxn_deprecated: dict[str, list[str]]
    rxn_id: list[str]
    rxn_equation: list[str]
    rxn_first: np.ndarray
    rxn_met: np.ndarray
    rxn_comp: np.ndarray
    rxn_coef: np.ndarray
    rxn_proton: np.ndarray
    rxn_water: np.ndarray
    rxn_ec: list[frozenset[str]]
    rxn_pathway: list[frozenset[str]]
    rxn_xref: LookupTable

    @cached_property
    def chem_index(self) -> dict[str, int]:
        return {key: i for i, key in enumerate(self.chem_id)}

    @cached_property
    def rxn_index(self) -> dict[str, int]:
        return {key: i for i, key in enumerate(self.rxn_id)}

    @cached_property
    def formula_keys(self) -> list[tuple[str, float]]:
        """The :func:`formula_key` of each entry."""
        known: dict[str, tuple[str, float]] = {}
        return [known.setdefault(f, formula_key(f)) for f in self.chem_formula]

    @cached_property
    def h_minus_charge(self) -> list[int | None]:
        """Hydrogen atoms minus charge per entry, which protonation does not change."""
        return [None if math.isnan(h - q) else round_half_up(h - q)
                for (_, h), q in zip(self.formula_keys, self.chem_charge.tolist(), strict=True)]

    @cached_property
    def rxn_n_met(self) -> np.ndarray:
        return np.diff(self.rxn_first)

    @cached_property
    def rxns_of_chem(self) -> list[np.ndarray]:
        """The reactions of each entry, in ascending order. H+ and water have none."""
        rxn = np.repeat(np.arange(len(self.rxn_id)), self.rxn_n_met)
        pairs = np.unique(np.column_stack([self.rxn_met, rxn]), axis=0)
        first = np.searchsorted(pairs[:, 0], np.arange(len(self.chem_id) + 1))
        return [pairs[a:b, 1] for a, b in zip(first[:-1], first[1:], strict=True)]

    @cached_property
    def _participants(self) -> dict[int, list[tuple[int, int, float]]]:
        return {}

    def participants(self, r: int) -> list[tuple[int, int, float]]:
        """Entry, compartment and coefficient of the participants of reaction ``r``."""
        if r not in self._participants:
            rows = slice(self.rxn_first[r], self.rxn_first[r + 1])
            self._participants[r] = list(zip(
                self.rxn_met[rows].tolist(), self.rxn_comp[rows].tolist(),
                self.rxn_coef[rows].tolist(), strict=True))
        return self._participants[r]

    def skeleton(self, entry: int) -> str:
        """The first block of the InChIKey, which stands for the atoms and bonds."""
        return self.chem_inchikey[entry][:14]

    def save(self, path: Path) -> None:
        """Write the tables to an ``.npz`` file."""
        data: dict[str, np.ndarray] = {
            "version": _pack([self.version]),
            "other_ids": np.array(sorted(self.other_ids), dtype=np.int64),
        }
        for name in self._TEXTS:
            data[name] = _pack(getattr(self, name))
        for name in self._ARRAYS:
            data[name] = getattr(self, name)
        for name in self._TABLES:
            table = getattr(self, name)
            data[f"{name}.keys"] = _pack(table.keys)
            data[f"{name}.first"] = table.first
            data[f"{name}.entries"] = table.entries
        for name in ("chem_deprecated", "rxn_deprecated"):
            data[name] = _pack([f"{old}\t{new}" for old, news in getattr(self, name).items() for new in news])
        for name in ("rxn_ec", "rxn_pathway"):
            data[name] = _pack([";".join(sorted(values)) for values in getattr(self, name)])
        with written_whole(path) as part, open(part, "wb") as out:
            np.savez_compressed(out, **data)  # type: ignore[arg-type]

    @classmethod
    def read(cls, path: Path) -> MNXref:
        """Read a file of :meth:`save`."""
        ref = cls()
        with np.load(path) as data:
            ref.version = _unpack(data["version"])[0]
            ref.other_ids = set(data["other_ids"].tolist())
            for name in cls._TEXTS:
                setattr(ref, name, _unpack(data[name]))
            for name in cls._ARRAYS:
                setattr(ref, name, data[name])
            for name in cls._TABLES:
                setattr(ref, name, LookupTable(
                    _unpack(data[f"{name}.keys"]), data[f"{name}.first"], data[f"{name}.entries"]))
            for name in ("chem_deprecated", "rxn_deprecated"):
                setattr(ref, name, _successors(line.split("\t") for line in _unpack(data[name])))
            for name in ("rxn_ec", "rxn_pathway"):
                setattr(ref, name, [frozenset(v.split(";")) if v else frozenset() for v in _unpack(data[name])])
        return ref


def _pack(texts: list[str]) -> np.ndarray:
    return np.frombuffer("".join(f"{t}\n" for t in texts).encode(), dtype=np.uint8)


def _unpack(data: np.ndarray) -> list[str]:
    return data.tobytes().decode().split("\n")[:-1]


def round_half_up(value: float) -> int:
    """The nearest whole number; halves are rounded away from zero."""
    return int(math.copysign(math.floor(abs(value) + 0.5), value))


def parse_formula(formula: str) -> dict[str, float] | None:
    """The elements of a formula such as ``"C6H12O6"`` and their counts, or None if it is empty or
    has other text than elements and counts."""
    if not _FORMULA.fullmatch(formula):
        return None
    elements: dict[str, float] = {}
    for element, count in _TOKEN.findall(formula):
        elements[element] = elements.get(element, 0) + (float(count) if count else 1)
    return elements


def formula_key(formula: str) -> tuple[str, float]:
    """The elements without hydrogen as comparable text, and the number of hydrogen atoms.

    ``"C6H12O6"`` gives ``("C6 O6", 12)``. A formula of hydrogen only keeps its hydrogen in the
    text. A formula that :func:`parse_formula` cannot read gives ``("", nan)``.
    """
    elements = parse_formula(formula)
    if elements is None:
        return "", math.nan
    other = [e for e in sorted(elements) if e != "H"] or ["H"]
    return " ".join(f"{e}{elements[e]:g}" for e in other), elements.get("H", 0)


def clean_hmdb(value: str) -> str:
    """An HMDB id with seven digits."""
    return "HMDB" + re.sub(r"^HMDB0*", "", value).rjust(7, "0")


def resolve(id: str, known: dict[str, int], deprecated: dict[str, list[str]]) -> tuple[int | None, list[int]]:
    """The index of an id, or for a deprecated id the indexes of the entries that replace it, over
    all steps. An unknown id gives ``(None, [])``."""
    if id in known:
        return known[id], []
    found: set[int] = set()
    ids = [id]
    for _ in range(20):
        ids = [successor for i in ids for successor in deprecated.get(i, ())]
        found.update(known[i] for i in ids if i in known)
        ids = [i for i in ids if i not in known]
        if not ids:
            break
    return None, sorted(found)


def as_reference(mnxref: str | MNXref) -> MNXref:
    """The reference for the option ``mnxref`` of the public functions."""
    return mnxref if isinstance(mnxref, MNXref) else load_mnxref(mnxref)


def load_mnxref(
    version: str = MNXREF_VERSION,
    *,
    data_dir: str | Path | None = None,
    source_dir: str | Path | None = None,
    rebuild: bool = False,
) -> MNXref:
    """Load the MNXref tables of MetaNetX, downloading them if needed.

    On first use the function downloads the tables of one release from https://www.metanetx.org
    (about 200 MB), builds the reference from them and stores it as one file. Later calls read that
    file, and calls within one session return the reference from memory.

    Parameters
    ----------
    version : str
        The MNXref release. Default is 4.5.
    data_dir : str or pathlib.Path, optional
        Folder for the stored file. Default is the cache folder of raven-toolbox.
    source_dir : str or pathlib.Path, optional
        Folder with the ``.tsv`` files of the release, from which the reference is built and stored
        instead of downloading them, if there is no stored file or with ``rebuild``. The links
        between KEGG reactions and pathways are read from ``kegg_reaction_pathway.tsv`` in this
        folder if it exists.
    rebuild : bool
        Build the reference again although the stored file exists.

    Returns
    -------
    MNXref
        The reference.

    Raises
    ------
    FileNotFoundError
        If ``source_dir`` lacks a table.
    ValueError
        If the download does not have the checksum that MetaNetX states, if a table has no rows, or
        if the release is older than 4.0.

    See Also
    --------
    assign_metanetx_ids, map_ids_via_mnxref

    Notes
    -----
    MNXref is distributed under CC BY 4.0, except where its sources have other terms; the header of
    the ``.tsv`` files lists them. The links between KEGG reactions and pathways are read from
    https://rest.kegg.jp, which is open to academic users. If they cannot be read, a warning is
    issued and the reference has no pathways.

    Examples
    --------
    >>> from raven_toolbox.annotation import load_mnxref
    >>> ref = load_mnxref()  # doctest: +SKIP
    >>> ref = load_mnxref(source_dir="downloads/mnxref")  # doctest: +SKIP
    """
    folder = Path(data_dir) if data_dir is not None else _data_cache_dir() / f"mnxref-{version}"
    path = (folder / f"mnxref_{version}.npz").resolve()
    if path.is_file() and not rebuild:
        if path not in _loaded:
            _loaded[path] = MNXref.read(path)
        return _loaded[path]
    folder.mkdir(parents=True, exist_ok=True)
    if source_dir is not None:
        ref = _build(Path(source_dir), version)
    else:
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            _download(Path(tmp), version)
            ref = _build(Path(tmp), version)
    ref.save(path)
    _loaded[path] = ref
    return ref


def _download(folder: Path, version: str) -> None:
    url = _URL.format(version=version)
    logger.info("Downloading MNXref %s from metanetx.org (about 200 MB)", version)
    archive = folder / "mnxref_tsv.tar.gz"
    digest = hashlib.md5(usedforsecurity=False)
    with urlopen(url, timeout=120) as response, open(archive, "wb") as out:  # noqa: S310
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            out.write(chunk)
    with urlopen(f"{url}.md5", timeout=60) as response:  # noqa: S310
        expected = re.search(r"[0-9a-f]{32}", response.read().decode())
    if expected is None or expected.group() != digest.hexdigest():
        raise ValueError(f"The download of MNXref {version} is incomplete or damaged. Try again.")
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(folder, filter="data")
    archive.unlink()


def _rows(path: Path, columns: tuple[int, ...]) -> Iterator[list[str]]:
    """The given columns of each row of a table; lines before the first row that start with # are
    left out."""
    is_header = True
    with open(path, encoding="utf-8", newline="\n") as handle:
        for line in handle:
            if is_header and line.startswith("#"):
                continue
            is_header = False
            parts = line.rstrip("\n").split("\t")
            parts += [""] * (columns[-1] + 1 - len(parts))
            yield [parts[i] for i in columns]
    if is_header:
        raise ValueError(f"{path} has no rows.")


def _successors(pairs: Iterable[list[str]]) -> dict[str, list[str]]:
    successors: dict[str, list[str]] = {}
    for old, new in pairs:
        successors.setdefault(old, []).append(new)
    return successors


def _build(folder: Path, version: str) -> MNXref:
    logger.info("Building the MNXref %s reference", version)
    ref = MNXref()
    ref.version = version

    # Reactions
    rows = list(_rows(folder / "reac_prop.tsv", (0, 1, 3)))
    ref.rxn_id = [row[0] for row in rows]
    ref.rxn_equation = [row[1] for row in rows]
    ref.rxn_ec = [frozenset(n for n in re.split(r"[;,|]+", row[2]) if re.match(r"\d+\.\d+", n)) for row in rows]
    equations = [_parse_equation(row[1]) for row in rows]
    in_reaction = {met for equation in equations for met, _, _ in equation}
    if len({comp for equation in equations for _, comp, _ in equation}) > 2:
        raise ValueError(
            f"MNXref {version} uses more than two compartments in a reaction, which is not supported.")

    # Metabolite entries to keep: in a reaction, or linked to a supported database
    databases = tuple(f"{name}:" for name in _METABOLITE_DATABASES)
    xrefs = [row for row in _rows(folder / "chem_xref.tsv", (0, 1)) if row[0].startswith(databases)]
    kept = in_reaction | {entry for _, entry in xrefs}
    entries = []
    ref.other_ids = set()
    for row in _rows(folder / "chem_prop.tsv", (0, 1, 3, 4, 7)):
        if row[0] in kept:
            entries.append(row)
        elif re.fullmatch(r"MNXM\d+", row[0]):
            ref.other_ids.add(int(row[0][4:]))
    entries.sort(key=lambda row: row[0])
    ref.chem_id = [row[0] for row in entries]
    if not {"MNXM1", "WATER"} <= set(ref.chem_id):
        raise ValueError(
            f"MNXref {version} has no entries MNXM1 and WATER for H+ and water. Use release 4.0 or later.")
    ref.chem_name = [row[1] for row in entries]
    ref.chem_formula = [row[2] for row in entries]
    ref.chem_charge = np.array([_number(row[3]) for row in entries])
    ref.chem_inchikey = [row[4] for row in entries]
    ref.chem_in_rxn = np.array([id in in_reaction for id in ref.chem_id])
    index = ref.chem_index

    # Identifiers of other databases, structures and names
    ref.chem_xref = LookupTable.from_pairs(
        (_xref_key(source), index[entry]) for source, entry in xrefs if entry in index)
    ref.skeletons = LookupTable.from_pairs(
        (key[:14], i) for i, key in enumerate(ref.chem_inchikey) if key)
    synonyms = {
        (synonym.lower(), index[entry])
        for entry, text in _rows(folder / "chem_xref.tsv", (1, 2))
        if entry in index and text and not text.startswith("secondary/obsolete")
        for synonym in text.split("||")
    }
    ref.names = LookupTable.from_pairs(synonyms)
    ref.loose_names = LookupTable.from_pairs(
        (loose, entry) for name, entry in synonyms if (loose := loose_name(name)))
    ref.chem_deprecated = _successors(_rows(folder / "chem_depr.tsv", (0, 1)))
    ref.rxn_deprecated = _successors(_rows(folder / "reac_depr.tsv", (0, 1)))

    # Stoichiometry, with H+ and water set apart
    protons = {index[id] for id in ("MNXM1", "MNXM01") if id in index}
    water = {index["WATER"]} | {
        i for i, formula in enumerate(ref.chem_formula)
        if formula == "H2O" and ref.chem_name[i].lower() in ("h2o", "water")}
    ref.rxn_proton = np.zeros((len(rows), 2))
    ref.rxn_water = np.zeros((len(rows), 2))
    first, participants = [0], []
    for r, equation in enumerate(equations):
        total: dict[tuple[int, int], float] = {}
        is_valid = not any(math.isnan(coef) for _, _, coef in equation)
        for met, comp, coef in equation:
            entry, side = index[met], int(comp != "MNXD1")
            if entry in protons:
                ref.rxn_proton[r, side] += coef
            elif entry in water:
                ref.rxn_water[r, side] += coef
            else:
                total[side, entry] = total.get((side, entry), 0) + coef
        if is_valid:
            participants += [(entry, side, total[side, entry]) for side, entry in sorted(total) if total[side, entry]]
        first.append(len(participants))
    ref.rxn_first = np.array(first)
    ref.rxn_met = np.array([p[0] for p in participants], dtype=np.int64)
    ref.rxn_comp = np.array([p[1] for p in participants], dtype=np.int64)
    ref.rxn_coef = np.array([p[2] for p in participants], dtype=float)

    # Database identifiers and KEGG pathways of the reactions
    databases = tuple(f"{name}:" for name in _REACTION_DATABASES)
    ref.rxn_xref = LookupTable.from_pairs(
        (source, ref.rxn_index[rxn]) for source, rxn in _rows(folder / "reac_xref.tsv", (0, 1))
        if source.startswith(databases) and rxn in ref.rxn_index)
    pathways: list[set[str]] = [set() for _ in rows]
    for reaction, pathway in _kegg_pathways(folder / "kegg_reaction_pathway.tsv"):
        for r in ref.rxn_xref[f"kegg.reaction:{reaction}"]:
            pathways[r].add(pathway)
    ref.rxn_pathway = [frozenset(p) for p in pathways]
    return ref


def _parse_equation(equation: str) -> list[tuple[str, str, float]]:
    """Metabolite, compartment and coefficient of each participant."""
    left, _, right = equation.partition(" = ")
    return [(met, comp, sign * _number(coef)) for side, sign in ((left, -1), (right, 1))
            for coef, met, comp in re.findall(r"(\S+) (\S+?)@(\S+)", side)]


def _number(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        return math.nan


def _xref_key(source: str) -> str:
    source = re.sub(r"^chebi:CHEBI:", "chebi:", source)
    if re.match(r"hmdb:HMDB0*\d+$", source):
        source = "hmdb:" + clean_hmdb(source[5:])
    return source


def loose_name(name: str) -> str:
    """The letters and digits of a lower-case name."""
    return re.sub(r"[^a-z0-9]", "", name)


def _kegg_pathways(path: Path) -> set[tuple[str, str]]:
    """Pairs of KEGG reaction and pathway, without the overview maps."""
    try:
        if path.is_file():
            text = path.read_text(encoding="utf-8")
        else:
            with urlopen(_KEGG_PATHWAY_URL, timeout=60) as response:
                text = response.read().decode()
    except (OSError, HTTPException, UnicodeDecodeError) as error:
        warnings.warn(
            f"Cannot read the pathways of the KEGG reactions ({error}). The reference is built "
            "without them; use rebuild=True to try again.", stacklevel=4)
        return set()
    pairs = re.findall(r"rn:(R\d+)\s+path:(?:map|rn)(\d+)", text)
    return {(r, p) for r, p in pairs if not p.startswith(("010", "011", "012"))}


def map_ids_via_mnxref(
    entity_type: str,
    ids: str | Iterable[str],
    source: str,
    target: str,
    *,
    mnxref: str | MNXref = MNXREF_VERSION,
) -> list[list[str]]:
    """Translate database identifiers with MNXref.

    Two identifiers belong together if MNXref links them to the same MetaNetX entry.

    Parameters
    ----------
    entity_type : str
        ``"metabolites"`` or ``"reactions"``.
    ids : str or iterable of str
        The identifiers, without the name of the database. ``CHEBI:`` and ``META:`` can precede
        them.
    source : str
        The database of ``ids``: ``"metanetx.chemical"``, ``"bigg.metabolite"``, ``"chebi"``,
        ``"hmdb"``, ``"kegg.compound"``, ``"kegg.drug"``, ``"kegg.glycan"``, ``"lipidmaps"``,
        ``"metacyc.compound"`` or ``"seed.compound"`` for metabolites, and
        ``"metanetx.reaction"``, ``"bigg.reaction"``, ``"kegg.reaction"``, ``"metacyc.reaction"``,
        ``"rhea"`` or ``"seed.reaction"`` for reactions.
    target : str
        The database to translate to, one of the same names.
    mnxref : str or MNXref
        The MNXref release, or a reference of :func:`load_mnxref`.

    Returns
    -------
    list of list of str
        The translations of each identifier, an empty list if there is none. There can be several,
        also obsolete ones that the database still redirects.

    Raises
    ------
    ValueError
        If ``entity_type``, ``source`` or ``target`` is not one of the listed names.

    See Also
    --------
    assign_metanetx_ids, load_mnxref, map_kegg_to_model

    Notes
    -----
    An identifier translates to all entries that MNXref gives for it. The function does not compare
    names or formulas; :func:`assign_metanetx_ids` does so for the metabolites of a model.
    Deprecated MetaNetX ids are followed to their successors.

    Examples
    --------
    >>> from raven_toolbox.annotation import map_ids_via_mnxref
    >>> map_ids_via_mnxref(
    ...     "metabolites", ["C00031"], "kegg.compound", "bigg.metabolite")  # doctest: +SKIP
    """
    ids = [ids] if isinstance(ids, str) else list(ids)
    databases: tuple[str, ...]
    if entity_type == "metabolites":
        databases = ("metanetx.chemical", *_METABOLITE_DATABASES)
    elif entity_type == "reactions":
        databases = ("metanetx.reaction", *_REACTION_DATABASES)
    else:
        raise ValueError(f"entity_type must be 'metabolites' or 'reactions', got {entity_type!r}")
    if source not in databases or target not in databases:
        raise ValueError(f"source and target must be one of: {', '.join(databases)}")
    ref = as_reference(mnxref)
    if entity_type == "metabolites":
        names, index, xref, deprecated = ref.chem_id, ref.chem_index, ref.chem_xref, ref.chem_deprecated
    else:
        names, index, xref, deprecated = ref.rxn_id, ref.rxn_index, ref.rxn_xref, ref.rxn_deprecated

    entries: list[list[int]] = []
    for id in ids:
        if source == databases[0]:
            position, successors = resolve(id, index, deprecated)
            entries.append(successors if position is None else [position])
            continue
        id = re.sub(r"^(CHEBI:|META:)", "", id, flags=re.IGNORECASE)
        entries.append(xref[f"{source}:{clean_hmdb(id) if source == 'hmdb' else id}"])
    if target == databases[0]:
        return [[names[e] for e in found] for found in entries]
    targets: dict[int, list[str]] = {e: [] for found in entries for e in found}
    for key, linked in xref.with_prefix(f"{target}:"):
        for e in linked:
            if e in targets:
                targets[e].append(key)
    return [sorted({key for e in found for key in targets[e]}) for found in entries]
