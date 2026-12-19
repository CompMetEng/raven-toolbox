"""Lipid classes, chains and species, and the names that encode them."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

CHAIN_RE = re.compile(r"^\d+:\d+$")

# "phosphatidylcholine (1-16:0, 2-18:1)" or "1-monoglyceride (16:0)"
_SPECIES_NAME_RE = re.compile(r"^(?P<cls>.*?)\s*\((?P<inner>[^()]*\d+:\d+[^()]*)\)$")
_POSITION_RE = re.compile(r"^(\d+)-(\d+:\d+)$")


@dataclass
class Chain:
    """An acyl chain, with the metabolites that carry it."""
    label: str                                       # "16:0"
    formula: str                                     # free fatty acid, neutral: C16H32O2
    chain_met: str = ""                              # SLIME chain pseudo-metabolite
    acyl_coa: list[str] = field(default_factory=list)
    fatty_acid: list[str] = field(default_factory=list)
    code: str = ""                                   # override of the id code

    @property
    def id_code(self) -> str:
        if self.code:
            return self.code
        carbons, double_bonds = self.label.split(":")
        return f"{int(carbons):02d}{int(double_bonds)}"


@dataclass
class LipidClass:
    """A lipid class: one metabolite per compartment in the pooled model."""
    name: str
    positions: int
    name_style: str                  # positional, single, lookup or metabolite
    formula: str                     # R-group formula of the class metabolite
    split_comp: str = ""             # compartment of the SLIME split reactions
    backbone_met: str = ""           # created: SLIME backbone in split_comp
    backbone_formula: str = ""       # formula of that backbone pseudo-metabolite
    transport_rxn: str = ""          # created: backbone transport split_comp -> biomass_met
    biomass_met: str = ""            # referenced: class metabolite in the lipid pseudoreaction


@dataclass
class Species:
    """One chain configuration of a class in one compartment."""
    lipid_class: str
    comp: str
    chains: tuple[str, ...]          # positional; "" marks an unoccupied position
    parent_met: str = ""             # referenced: class metabolite in the pooled model
    met_id: str = ""                 # created: species id
    name: str = ""
    formula: str = ""                # only when it differs from the class formula rule
    split_rxn_id: str = ""           # created: SLIME split reaction

    @property
    def acyl_chains(self) -> tuple[str, ...]:
        return tuple(c for c in self.chains if c)


def chains_to_text(chains: tuple[str, ...]) -> str:
    return ";".join(chains)


def chains_from_text(text: str) -> tuple[str, ...]:
    return tuple(text.split(";")) if text else ()


def parse_species_name(name: str) -> tuple[str, str, tuple[str, ...]] | None:
    """Split a parenthesised species name into (class, style, positional chains).

    Returns None for names without a chain annotation. A positional name
    ``(1-16:0, 2-18:1, 4-16:1)`` gives ``("16:0", "18:1", "", "16:1")``.
    """
    match = _SPECIES_NAME_RE.match(name or "")
    if not match:
        return None
    cls, inner = match.group("cls"), match.group("inner")
    parts = [p.strip() for p in inner.split(",")]
    if len(parts) == 1 and CHAIN_RE.match(parts[0]):
        return cls, "single", (parts[0],)
    by_position = {}
    for part in parts:
        pos = _POSITION_RE.match(part)
        if not pos:
            return None
        by_position[int(pos.group(1))] = pos.group(2)
    chains = tuple(by_position.get(i, "") for i in range(1, max(by_position) + 1))
    return cls, "positional", chains


def build_species_name(lipid_class: LipidClass, chains: tuple[str, ...]) -> str:
    """Default species name for the positional and single name styles."""
    if lipid_class.name_style == "single":
        (label,) = [c for c in chains if c]
        return f"{lipid_class.name} ({label})"
    if lipid_class.name_style == "positional":
        inner = ", ".join(f"{i}-{c}" for i, c in enumerate(chains, 1) if c)
        return f"{lipid_class.name} ({inner})"
    raise ValueError(f"class {lipid_class.name!r} has no default species name")


def strip_chain_annotation(name: str) -> str:
    """Remove chain annotations from a name.

    Annotations are ``(1-16:0, 2-18:1)`` and ``(16:0)``, and the ``(16:0;18:1|18:1;16:0)`` that
    ``slimer`` appends to the name of an expansion that has no row in ``reactions.tsv``.
    """
    stripped = re.sub(r"\s*\((?:\d+-)?\d+:\d+(?:[,;|]\s*(?:\d+-)?\d+:\d+)*\)", "", name or "")
    return re.sub(r"\s{2,}", " ", stripped).strip()
