"""What a model states about its metabolites and reactions, as input for the matching.

Metabolites with the same name in different compartments are one compound, with the formulas,
charges and annotations of all of them.
"""
from __future__ import annotations

import hashlib
import itertools
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import cobra

from raven_toolbox.annotation.metanetx.mnxref import (
    MNXref,
    clean_hmdb,
    formula_key,
    round_half_up,
)
from raven_toolbox.utils.parse import subsystem_to_str

_KEGG = {"C": "kegg.compound", "D": "kegg.drug", "G": "kegg.glycan"}
_PREFIXES = {
    "chebi": "chebi", "kegg.compound": "kegg", "kegg.glycan": "kegg", "kegg.drug": "kegg",
    "bigg.metabolite": "bigg.metabolite", "hmdb": "hmdb", "lipidmaps": "lipidmaps",
    "metacyc.compound": "metacyc.compound", "biocyc": "metacyc.compound", "seed.compound": "seed.compound",
}
_STRUCTURES = ("inchikey", "inchi_key", "inchi")
_EC = re.compile(r"\d+\.\d+\.\d+\.\d+")


@dataclass
class Compound:
    """One compound of a model.

    ``label`` is the name, with the id added if several compounds have the name. ``fixed`` is the
    entry that a decision assigns, and ``has_none`` is set by a decision that no entry fits.
    """

    name: str
    label: str
    formulas: list[str] = field(default_factory=list)
    charges: list[float] = field(default_factory=list)
    xrefs: list[str] = field(default_factory=list)
    inchikeys: list[str] = field(default_factory=list)
    fixed: int | None = None
    has_none: bool = False
    rejected: set[int] = field(default_factory=set)

    @property
    def is_decided(self) -> bool:
        return self.fixed is not None or self.has_none

    def formula_keys(self) -> set[str]:
        """The formulas without hydrogen, for the formulas that can be read."""
        return {key for key, _ in map(formula_key, self.formulas) if key}

    def h_minus_charge(self) -> set[int]:
        """Hydrogen atoms minus charge, for each pair of a formula and a charge."""
        return {round_half_up(h - charge) for key, h in map(formula_key, self.formulas) if key
                for charge in self.charges}

    def is_proton(self) -> bool:
        name = self.name.lower()
        if not self.formulas:
            return name in ("h+", "h(+)", "proton", "hydron", "hydrogen ion")
        return bool({"H", "H1"} & set(self.formulas)) and bool(
            re.search(r"(?<!\w)h\+|proton|hydron|hydrogen ion|^h$", name))

    def is_water(self) -> bool:
        name = self.name.lower()
        if not self.formulas:
            return name in ("h2o", "water")
        return bool({"H2O", "H2O1"} & set(self.formulas)) and ("h2o" in name or "water" in name)


@dataclass
class ReactionInput:
    """One reaction: its participants as (compound, compartment, coefficient), and ``skipped``, the
    reason why it is not compared."""

    id: str
    participants: list[tuple[int, str, float]]
    ec: list[str]
    subsystems: list[str]
    skipped: str


def compartment_names(model: cobra.Model) -> dict[str, str]:
    """All compartments of a model, also those without metabolites, and their names."""
    return {**model._compartments, **model.compartments}  # noqa: SLF001


def annotation_values(annotation: Mapping, key: str) -> list[str]:
    """The values of one annotation as text without surrounding space. The values can also be pairs
    of a qualifier and an identifier."""
    value = annotation.get(key)
    if value is None:
        return []
    values = value if isinstance(value, (list, tuple, set)) else [value]
    values = [v[-1] if isinstance(v, (list, tuple)) and v else v for v in values]
    return [str(v).strip() for v in values if v is not None and v == v]  # without NaN


def collect(
    metabolites: Sequence[cobra.Metabolite],
    reactions: Sequence[cobra.Reaction],
    compartments: Iterable[str],
    ref: MNXref,
) -> tuple[list[Compound], list[int], list[ReactionInput]]:
    """The compounds, the compound of each metabolite, and the reactions.

    Participants that are not in ``metabolites`` are left out. If at least half of the metabolite
    ids are those of BiGG, SEED, MetaCyc or KEGG, they count as annotations of the metabolites that
    have none for this database.
    """
    names, base = _names(metabolites, compartments)
    copies = Counter(zip(names, (met.compartment for met in metabolites), strict=True))
    repeated = {name for (name, _), count in copies.items() if count > 1}
    compounds: list[Compound] = []
    index: dict[tuple[str, str], int] = {}
    of_met = []
    for name, id in zip(names, base, strict=True):
        # names that occur twice in a compartment stand for different compounds
        key = (name, id if name in repeated else "")
        if key not in index:
            index[key] = len(compounds)
            compounds.append(Compound(name, f"{name} ({id})" if name in repeated else name))
        of_met.append(index[key])

    # if not even H+ has a charge, the model does not state them
    charges = [None if met.charge is None or math.isnan(met.charge) else met.charge for met in metabolites]
    has_charges = any(charges)
    for met, charge, c in zip(metabolites, charges, of_met, strict=True):
        compound = compounds[c]
        if met.formula and str(met.formula).strip():
            compound.formulas.append(str(met.formula).strip())
        if has_charges and charge is not None:
            compound.charges.append(charge)
        compound.xrefs += _xrefs(met.annotation)
        compound.inchikeys += _inchikeys(met)

    have = {(c, xref.partition(":")[0]) for c, compound in enumerate(compounds) for xref in compound.xrefs}
    for c, xref in zip(of_met, _ids_as_xrefs(base, ref), strict=True):
        if xref and (c, xref.partition(":")[0]) not in have:
            compounds[c].xrefs.append(xref)
    for compound in compounds:
        compound.formulas = sorted(set(compound.formulas))
        compound.charges = sorted(set(compound.charges))
        compound.xrefs = sorted(set(compound.xrefs))
        compound.inchikeys = sorted(set(compound.inchikeys))

    position = {met: c for met, c in zip(metabolites, of_met, strict=True)}
    return compounds, of_met, [_reaction(rxn, position) for rxn in reactions]


def _names(metabolites: Sequence[cobra.Metabolite], compartments: Iterable[str]) -> tuple[list[str], list[str]]:
    """Names without the compartment, and ids without it. The id replaces an empty name."""
    comps = set(compartments)
    comps |= {re.sub(r"^C_", "", c) for c in comps}  # compartment 'C_c' and metabolite 'atp_c'
    any_comp = "|".join(re.escape(c) for c in sorted(comps))
    base = [re.sub(rf"(\[({any_comp})\]|_({any_comp}))$", "", met.id) for met in metabolites]
    names = [re.sub(r"[\t\r\n]+", " ", (met.name or "").strip()) for met in metabolites]
    names = [re.sub(rf"\s*\[({any_comp})\]$", "", name) for name in names]
    suffix = re.compile(rf"[-_]({any_comp})$")
    if names and sum(bool(suffix.search(name)) for name in names) > 0.9 * len(names):
        names = [suffix.sub("", name) for name in names]
    return [name or id for name, id in zip(names, base, strict=True)], base


def _xrefs(annotation: Mapping) -> list[str]:
    """Identifiers such as ``"chebi:15377"`` in the form of ``MNXref.chem_xref``."""
    found = []
    for source in annotation:
        prefix = _PREFIXES.get(source.lower())
        if prefix is None:
            continue
        for value in annotation_values(annotation, source):
            for part in re.split(r"\s*;\s*", value):
                part = re.sub(r"^(CHEBI:|META:)", "", part, flags=re.IGNORECASE)
                if not part:
                    continue
                if prefix == "kegg":
                    found.append(f"{_KEGG.get(part[0], prefix)}:{part}")
                else:
                    found.append(f"{prefix}:{clean_hmdb(part) if prefix == 'hmdb' else part}")
    return found


def _ids_as_xrefs(ids: list[str], ref: MNXref) -> list[str]:
    """The metabolite ids as identifiers of the database from which they are, if at least half of
    the different ids are in it; empty for the other ids."""
    ids = [re.sub(r"__(\d{1,5})__", lambda m: chr(int(m[1])), re.sub(r"^M_", "", id)) for id in ids]
    options = []
    for database in ("bigg.metabolite", "seed.compound", "metacyc.compound", "kegg"):
        keys = {id: f"{_KEGG.get(id[:1], '') if database == 'kegg' else database}:{id}" for id in ids}
        options.append({id: key for id, key in keys.items() if key in ref.chem_xref})
    best = max(options, key=len)
    if not ids or len(best) < 0.5 * len(set(ids)):
        return [""] * len(ids)
    return [best.get(id, "") for id in ids]


def _inchikeys(met: cobra.Metabolite) -> list[str]:
    found = []
    for source in met.annotation:
        if source.lower() in _STRUCTURES:
            for value in annotation_values(met.annotation, source):
                found.append(inchi_to_key(value) if value.startswith("InChI=") else value)
    inchi = str((met.notes or {}).get("inchis") or "")
    if inchi:
        found.append(inchi_to_key(inchi) if inchi.startswith(("InChI=", "1S/", "1/")) else inchi)
    return [key for key in found if re.fullmatch(r"[A-Z]{14}-[A-Z]{10}-[A-Z]", key)]


def _reaction(rxn: cobra.Reaction, position: Mapping[cobra.Metabolite, int]) -> ReactionInput:
    participants = [(position[met], met.compartment or "", coef) for met, coef in rxn.metabolites.items() if met in position]
    label = f"{rxn.id} {rxn.name or ''}".lower()
    skipped = ""
    if len(participants) <= 1:
        skipped = "exchange"
    elif any(word in label for word in ("biomass", "pseudoreaction", "slime")):
        skipped = "pseudoreaction"
    ec = {n for value in annotation_values(rxn.annotation, "ec-code") for n in _EC.findall(value)}
    subsystems = [s for s in subsystem_to_str(rxn.subsystem).split(";") if s]
    return ReactionInput(rxn.id, participants, sorted(ec), subsystems, skipped)


# All triplets of letters in alphabetical order, without those that start with E and TAA to TTV
_TRIPLETS = [
    t for t in map("".join, itertools.product("ABCDEFGHIJKLMNOPQRSTUVWXYZ", repeat=3))
    if t[0] != "E" and not "TAA" <= t <= "TTV"
]


def inchi_to_key(inchi: str) -> str:
    """The InChIKey of a standard InChI, with or without the prefix ``InChI=``; ``""`` for other
    text.

    The first block is a hash of the formula, connections and hydrogen layers, the second one of
    the other layers, and the last letter gives the protonation (InChI technical manual).
    """
    match = re.match(r"(?:InChI=)?1S/(.+)$", inchi)
    if match is None:
        return ""
    major, *layers = match[1].strip().split("/")
    minor, protons, is_main = "", 0, True
    for layer in layers:
        is_main = is_main and layer[:1] in ("c", "h", "q")
        if is_main:
            major += f"/{layer}"
        elif re.fullmatch(r"p[+-]\d+", layer) and not minor:
            protons = int(layer[1:])
        else:
            minor += f"/{layer}"
    if minor and len(minor) < 255:
        minor *= 2
    last = "A" if abs(protons) > 12 else chr(ord("N") + protons)
    return f"{_letters(major, 4)}-{_letters(minor, 2)}SA-{last}"


def _letters(text: str, n_triplets: int) -> str:
    """14 bits of the SHA-256 hash per triplet of letters, then 9 bits for two letters."""
    bits = int.from_bytes(hashlib.sha256(text.encode()).digest(), "little")
    triplets = [_TRIPLETS[(bits >> 14 * i) & 0x3FFF] for i in range(n_triplets)]
    pair = (bits >> 14 * n_triplets) & 0x1FF
    return "".join(triplets) + chr(ord("A") + pair // 26) + chr(ord("A") + pair % 26)
