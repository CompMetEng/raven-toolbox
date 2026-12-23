"""Read and write the lipid config: the ``lipids:`` section of config.yml and its TSV tables."""
from __future__ import annotations

import csv
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq
from ruamel.yaml.scalarstring import DoubleQuotedScalarString

from .species import Chain, LipidClass, Species, chains_from_text, chains_to_text

SLIME_LAYER_KEYS = ("backbone_rxn", "chain_rxn", "merge_rxn", "backbone_exchange",
                    "chain_exchange", "backbone_met", "chain_met", "lipid_met")


@dataclass
class ReactionRow:
    """A chain-specific reaction of the SLIME model and the pooled reaction it expands from.

    ``chains`` holds the chain configurations of the widest participants (the key of the
    expansion). ``participants`` lists the configuration of every class and pool participant,
    as ``met=chains`` items separated by commas, and identifies the expansion exactly when
    several expansions share the key. It is empty in tables written without it; ``slimer`` then
    gives such rows to the expansions of their key in the order of the table.
    """
    parent_rxn: str
    chains: str
    rxn_id: str
    name: str
    gpr: str = ""
    note: str = ""
    participants: str = ""


@dataclass
class UnexpandedRow:
    """A class metabolite in a compartment without species of the class.

    Reactions outside the lipid layer use it, so the SLIME model keeps it as the backbone of
    the class.
    """
    lipid_class: str
    comp: str
    met: str


@dataclass
class ExceptionRow:
    parent_rxn: str
    action: str
    mapping: str = ""


@dataclass
class LipidConfig:
    tables: str = "lipids/"
    default_condition: str = "REF"
    pooled_biomass_rxn: str = "r_2108"
    slime_layer: dict[str, str] = field(default_factory=dict)
    chains: list[Chain] = field(default_factory=list)
    excluded_classes: list[str] = field(default_factory=list)
    pools: dict[str, dict[str, dict[str, str]]] = field(default_factory=dict)
    classes: list[LipidClass] = field(default_factory=list)
    species: list[Species] = field(default_factory=list)
    reactions: list[ReactionRow] = field(default_factory=list)
    exceptions: list[ExceptionRow] = field(default_factory=list)
    unexpanded: list[UnexpandedRow] = field(default_factory=list)
    class_abundance: dict[str, dict[str, float]] = field(default_factory=dict)
    chain_abundance: dict[str, dict[str, float]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# TSV helpers
# ---------------------------------------------------------------------------
_CLASS_COLUMNS = [f.name for f in fields(LipidClass)]
_CLASS_COLUMNS[_CLASS_COLUMNS.index("name")] = "class"
_SPECIES_COLUMNS = ["class", "comp", "chains", "parent_met", "met_id", "name", "formula",
                    "split_rxn_id"]
_REACTION_COLUMNS = [f.name for f in fields(ReactionRow)]
_EXCEPTION_COLUMNS = [f.name for f in fields(ExceptionRow)]
_UNEXPANDED_COLUMNS = ["class", "comp", "met"]


def _write_tsv(path: Path, columns: list[str], rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def _read_tsv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as fh:
        return [{k: (v or "") for k, v in row.items()}
                for row in csv.DictReader(fh, delimiter="\t")]


def _write_abundance(path: Path, label: str, data: dict[str, dict[str, float]]) -> None:
    conditions = sorted({c for values in data.values() for c in values})
    rows = [[key] + [repr(float(values[c])) if c in values else "" for c in conditions]
            for key, values in data.items()]
    _write_tsv(path, [label] + conditions, rows)


def _read_abundance(path: Path, label: str) -> dict[str, dict[str, float]]:
    return {row[label]: {c: float(v) for c, v in row.items() if c != label and v != ""}
            for row in _read_tsv(path)}


# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------
def _flow(items: list[str]) -> CommentedSeq:
    seq = CommentedSeq(items)
    seq.fa.set_flow_style()
    return seq


def write_config(config: LipidConfig, config_yml: str | Path) -> None:
    """Write the ``lipids:`` section into ``config_yml`` and the TSV tables beside it.

    Other sections of an existing config.yml are kept.
    """
    config_yml = Path(config_yml)
    yaml = YAML()
    yaml.width = 100
    yaml.indent(mapping=2, sequence=4, offset=2)
    document = CommentedMap()
    if config_yml.exists():
        with config_yml.open(encoding="utf-8") as fh:
            document = yaml.load(fh) or CommentedMap()

    section = CommentedMap()
    section["tables"] = config.tables
    section["default_condition"] = config.default_condition
    section["pooled_biomass_rxn"] = config.pooled_biomass_rxn
    section["slime_layer"] = CommentedMap((k, config.slime_layer[k])
                                          for k in SLIME_LAYER_KEYS if k in config.slime_layer)
    chains = CommentedSeq()
    for chain in config.chains:
        # Quoted, because YAML 1.1 readers parse 16:0 as a base-60 integer.
        entry = CommentedMap(label=DoubleQuotedScalarString(chain.label), formula=chain.formula,
                             chain_met=chain.chain_met, acyl_coa=_flow(chain.acyl_coa),
                             fatty_acid=_flow(chain.fatty_acid))
        if chain.code:
            entry["code"] = DoubleQuotedScalarString(chain.code)
        chains.append(entry)
    section["chains"] = chains
    section["excluded_classes"] = list(config.excluded_classes)
    pools = CommentedMap()
    for kind in sorted(config.pools):
        pools[kind] = CommentedMap()
        for comp in sorted(config.pools[kind]):
            entry = CommentedMap(config.pools[kind][comp])
            entry.fa.set_flow_style()
            pools[kind][comp] = entry
    section["pools"] = pools
    document["lipids"] = section
    # A reloaded label such as 16:0 is plain text; quote it again for YAML 1.1 readers.
    for entry in (document.get("lipid_conversion") or {}).get("chain_names") or ():
        entry["label"] = DoubleQuotedScalarString(entry["label"])

    config_yml.parent.mkdir(parents=True, exist_ok=True)
    with config_yml.open("w", encoding="utf-8", newline="\n") as fh:
        yaml.dump(document, fh)

    tables = config_yml.parent / config.tables
    _write_tsv(tables / "classes.tsv", _CLASS_COLUMNS,
               [[str(getattr(c, f.name)) for f in fields(LipidClass)] for c in config.classes])
    _write_tsv(tables / "species.tsv", _SPECIES_COLUMNS,
               [[s.lipid_class, s.comp, chains_to_text(s.chains), s.parent_met, s.met_id,
                 s.name, s.formula, s.split_rxn_id] for s in config.species])
    _write_tsv(tables / "reactions.tsv", _REACTION_COLUMNS,
               [[getattr(r, c) for c in _REACTION_COLUMNS] for r in config.reactions])
    _write_tsv(tables / "exceptions.tsv", _EXCEPTION_COLUMNS,
               [[getattr(r, c) for c in _EXCEPTION_COLUMNS] for r in config.exceptions])
    _write_tsv(tables / "unexpanded.tsv", _UNEXPANDED_COLUMNS,
               [[u.lipid_class, u.comp, u.met] for u in config.unexpanded])
    _write_abundance(tables / "class_abundance.tsv", "class", config.class_abundance)
    _write_abundance(tables / "chain_abundance.tsv", "chain", config.chain_abundance)


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------
def read_config(config_yml: str | Path) -> LipidConfig:
    """Read the ``lipids:`` section of ``config_yml`` and the TSV tables it references."""
    with Path(config_yml).open(encoding="utf-8") as fh:
        section = YAML(typ="safe").load(fh)["lipids"]
    config = LipidConfig(
        tables=section.get("tables", "lipids/"),
        default_condition=section.get("default_condition", "REF"),
        pooled_biomass_rxn=section.get("pooled_biomass_rxn", ""),
        slime_layer=dict(section.get("slime_layer", {})),
        chains=[Chain(label=str(c["label"]), formula=c["formula"],
                      chain_met=c.get("chain_met", ""), acyl_coa=list(c.get("acyl_coa", [])),
                      fatty_acid=list(c.get("fatty_acid", [])), code=str(c.get("code", "")))
                for c in section.get("chains", [])],
        excluded_classes=list(section.get("excluded_classes", [])),
        pools={kind: {comp: dict(v) for comp, v in by_comp.items()}
               for kind, by_comp in (section.get("pools") or {}).items()},
    )
    tables = Path(config_yml).parent / config.tables
    for row in _read_tsv(tables / "classes.tsv"):
        values: dict[str, Any] = {f.name: row.get("class" if f.name == "name" else f.name, "")
                  for f in fields(LipidClass)}
        values["positions"] = int(float(values["positions"] or 0))
        config.classes.append(LipidClass(**values))
    for row in _read_tsv(tables / "species.tsv"):
        config.species.append(Species(
            lipid_class=row["class"], comp=row["comp"], chains=chains_from_text(row["chains"]),
            parent_met=row["parent_met"], met_id=row["met_id"], name=row["name"],
            formula=row["formula"], split_rxn_id=row["split_rxn_id"]))
    config.reactions = [ReactionRow(**{c: row.get(c, "") for c in _REACTION_COLUMNS})
                        for row in _read_tsv(tables / "reactions.tsv")]
    config.exceptions = [ExceptionRow(**{c: row.get(c, "") for c in _EXCEPTION_COLUMNS})
                         for row in _read_tsv(tables / "exceptions.tsv")]
    config.unexpanded = [UnexpandedRow(r["class"], r["comp"], r["met"])
                         for r in _read_tsv(tables / "unexpanded.tsv")]
    config.class_abundance = _read_abundance(tables / "class_abundance.tsv", "class")
    config.chain_abundance = _read_abundance(tables / "chain_abundance.tsv", "chain")
    return config
