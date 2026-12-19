"""Convert a SLIME model into a pooled model and write the lipid config.

The model is changed in place. Usage::

    python -m raven_toolbox.lipids.collapse <SLIME model.yml> <pooled model.yml> <config.yml>

The conventions of the SLIME model are read from the ``lipid_conversion:`` section of
``<config.yml>``; the generated ``lipids:`` section and tables are written beside it.
"""
from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cobra

from . import formula as F
from .config import ExceptionRow, LipidConfig, ReactionRow, UnexpandedRow, write_config
from .profile import UnslimerProfile, read_profile
from .species import (
    Chain,
    LipidClass,
    Species,
    build_species_name,
    chains_from_text,
    chains_to_text,
    parse_species_name,
    strip_chain_annotation,
)

FATTY_ACID_CLASS = "fatty acid"

_CHAIN_MET_RE = re.compile(r"^C(\d+:\d+) chain$")
_NUMERIC_ID_RE = re.compile(r"^([sr])_(\d+)$")


class UnslimerError(RuntimeError):
    pass


@dataclass
class _Inventory:
    chains: list[Chain]
    chain_molar: dict[str, float]                     # mmol/gDW per chain label
    classes: dict[str, LipidClass]
    species: dict[str, Species]                       # species met id -> Species
    split_rxns: dict[str, str]                        # species met id -> split reaction id
    class_met: dict[tuple[str, str], str] = field(default_factory=dict)   # (class, comp) -> id


# ---------------------------------------------------------------------------
# Ids
# ---------------------------------------------------------------------------
class _IdSource:
    """Next free numeric ``s_`` and ``r_`` ids, counted from the input model."""

    def __init__(self, model: cobra.Model):
        self.next = {"s": 0, "r": 0}
        for obj in list(model.metabolites) + list(model.reactions):
            match = _NUMERIC_ID_RE.match(obj.id)
            if match:
                prefix, number = match.group(1), int(match.group(2))
                self.next[prefix] = max(self.next[prefix], number + 1)

    def take(self, prefix: str) -> str:
        new_id = f"{prefix}_{self.next[prefix]:04d}"
        self.next[prefix] += 1
        return new_id


# ---------------------------------------------------------------------------
# Reading the SLIME model
# ---------------------------------------------------------------------------
def _is_split(rxn: cobra.Reaction) -> bool:
    return "SLIME rxn" in (rxn.name or "")


def _read_chains(model, layer, chain_names) -> tuple[list[Chain], dict[str, float]]:
    chain_rxn = model.reactions.get_by_id(layer["chain_rxn"])
    chains, molar = [], {}
    for met, coeff in sorted(chain_rxn.metabolites.items(), key=lambda mc: mc[0].id):
        match = _CHAIN_MET_RE.match(met.name or "")
        if coeff >= 0 or not match:
            continue
        label = match.group(1)
        fa_name, coa_names = chain_names[label]
        chains.append(Chain(
            label=label, formula=met.formula, chain_met=met.id,
            acyl_coa=sorted(m.id for m in model.metabolites if m.name in coa_names),
            fatty_acid=sorted(m.id for m in model.metabolites if m.name == fa_name)))
        molar[label] = -coeff / (F.mass(F.parse(met.formula)) / 1000)
    return chains, molar


def _species_identity(met, lookup_names) -> tuple[str, str, tuple[str, ...]] | None:
    parsed = parse_species_name(met.name)
    if parsed:
        return parsed
    if met.name in lookup_names:
        cls, label = lookup_names[met.name]
        return cls, "lookup", (label,)
    return None


def _read_inventory(model, layer, excluded, chain_names, lookup_classes) -> _Inventory:
    chains, chain_molar = _read_chains(model, layer, chain_names)
    fa_name = {label: chain_names[label][0] for label in chain_molar}
    lookup_names = {template.format(fatty_acid=fa_name[label]): (cls, label)
                    for cls, template in lookup_classes.items() for label in fa_name}
    fa_label = {met_id: c.label for c in chains for met_id in c.fatty_acid}

    split_of: dict[str, cobra.Reaction] = {}
    for rxn in model.reactions:
        if _is_split(rxn):
            (species_met,) = [m for m, c in rxn.metabolites.items() if c < 0 and m.name != "H+"]
            split_of[species_met.id] = rxn

    species: dict[str, Species] = {}
    styles: dict[str, Counter] = defaultdict(Counter)
    for met in model.metabolites:
        identity = _species_identity(met, lookup_names)
        if identity is None and met.id in fa_label and met.id in split_of:
            identity = (FATTY_ACID_CLASS, "metabolite", (fa_label[met.id],))
        if identity is None or identity[0] in excluded:
            continue
        cls, style, chain_tuple = identity
        styles[cls][style] += 1
        species[met.id] = Species(lipid_class=cls, comp=met.compartment, chains=chain_tuple,
                                  met_id=met.id, name=met.name)

    backbone_rxn = model.reactions.get_by_id(layer["backbone_rxn"])
    in_biomass = {m.id for m, c in backbone_rxn.metabolites.items() if c < 0}

    classes: dict[str, LipidClass] = {}
    for cls in sorted(styles):
        (style, _), = styles[cls].most_common(1)
        members = [s for s in species.values() if s.lipid_class == cls]
        generic: Counter = Counter()
        for s in members:
            s_formula = model.metabolites.get_by_id(s.met_id).formula
            generic[F.to_generic(s_formula, s.acyl_chains)] += 1
        (class_formula, _), = generic.most_common(1)
        for s in members:
            s_formula = model.metabolites.get_by_id(s.met_id).formula
            if F.to_generic(s_formula, s.acyl_chains) != class_formula:
                s.formula = s_formula
        lipid_class = LipidClass(name=cls, positions=max(len(s.chains) for s in members),
                                 name_style=style, formula=class_formula)

        splits = [split_of[s.met_id] for s in members if s.met_id in split_of]
        if splits:
            backbone = {m for r in splits for m, c in r.metabolites.items()
                        if c > 0 and (m.name or "").endswith(" backbone")}
            (backbone,) = backbone
            biomass_met = _biomass_end(model, backbone, in_biomass)
            if biomass_met:
                lipid_class.split_comp = backbone.compartment
                lipid_class.backbone_met = backbone.id
                lipid_class.backbone_formula = backbone.formula or ""
                assert biomass_met is not None
                lipid_class.biomass_met = biomass_met.id
                if biomass_met is not backbone:
                    transport = _transport(backbone, biomass_met)
                    if transport is None:
                        raise UnslimerError(f"no transport reaction from {backbone.id} to "
                                            f"{biomass_met.id}")
                    lipid_class.transport_rxn = transport.id
                for s in members:
                    if s.met_id in split_of:
                        s.split_rxn_id = split_of[s.met_id].id
        classes[cls] = lipid_class

    for s in species.values():
        species_class = classes[s.lipid_class]
        if (species_class.name_style in ("positional", "single")
                and build_species_name(species_class, s.chains) == s.name):
            s.name = ""

    return _Inventory(chains=chains, chain_molar=chain_molar, classes=classes,
                      species=species,
                      split_rxns={m: r.id for m, r in split_of.items() if m in species})


def _transport(source, target) -> cobra.Reaction | None:
    for rxn in source.reactions:
        if target in rxn.metabolites and len(rxn.metabolites) == 2:
            return rxn
    return None


def _biomass_end(model, backbone, in_biomass):
    """The backbone in the lipid backbone pseudoreaction that ``backbone`` reaches, if any."""
    if backbone.id in in_biomass:
        return backbone
    name = backbone.name
    for rxn in backbone.reactions:
        for met in rxn.metabolites:
            if met is not backbone and met.name == name and met.id in in_biomass:
                return met
    return None


# ---------------------------------------------------------------------------
# Building the pooled model
# ---------------------------------------------------------------------------
def _top_level_or(rule: str) -> list[str]:
    terms, depth, start = [], 0, 0
    for i, ch in enumerate(rule):
        depth += ch == "("
        depth -= ch == ")"
        if depth == 0 and rule.startswith(" or ", i):
            terms.append(rule[start:i].strip())
            start = i + 4
    terms.append(rule[start:].strip())
    return [t for t in terms if t]


def _gpr_union(rules: list[str]) -> str:
    terms: list[str] = []
    for rule in rules:
        for term in _top_level_or(rule):
            if term not in terms:
                terms.append(term)
    return " or ".join(terms)


def _merge_name(names: set[str], merge_names: dict[str, set[str]]) -> str | None:
    if len(names) == 1:
        return next(iter(names))
    for merged, members in merge_names.items():
        if names == members:
            return merged
    return None


def unslimer(model: cobra.Model, profile: UnslimerProfile, *, condition="REF",
             log=print) -> LipidConfig:
    """Convert ``model`` in place into a pooled model and return the lipid config.

    ``profile`` holds the conventions of the SLIME model (see ``raven_toolbox.lipids.profile``).

    ``unslimer`` is meant to be run once, to derive the pooled model and the config from a SLIME
    model. The conversion is not reproducible in every case: expanding the result again with
    ``slimer`` gives back the SLIME model only where the chain balance and the rows of
    ``exceptions.tsv`` decide every expansion. Where a SLIME model has reactions that the balance
    cannot tell apart and that no exception covers, reactions with different names can collapse into
    one pooled reaction, and ``unslimer`` stops with an error that lists them.
    """
    layer = dict(profile.slime_layer)
    excluded = list(profile.excluded_classes)
    chain_names = profile.chain_names
    lookup_classes = profile.lookup_classes
    merge_names = profile.merge_names
    ids = _IdSource(model)
    comp_name = model.compartments

    inv = _read_inventory(model, layer, excluded, chain_names, lookup_classes)
    total = sum(inv.chain_molar.values())
    fraction = {label: v / total for label, v in inv.chain_molar.items()}
    log(f"Input: {len(model.reactions)} reactions, {len(model.metabolites)} metabolites")
    log(f"  {len(inv.classes)} lipid classes, {len(inv.species)} species, "
        f"{sum(1 for s in inv.species.values() if s.split_rxn_id)} split reactions on the biomass path")

    # --- abundances, read before the SLIME layer is removed --------------------------
    backbone_rxn = model.reactions.get_by_id(layer["backbone_rxn"])
    chain_rxn = model.reactions.get_by_id(layer["chain_rxn"])
    class_of_biomass_met = {c.biomass_met: c.name for c in inv.classes.values() if c.biomass_met}
    class_abundance: dict[str, dict[str, float]] = {}
    plain_biomass: dict[str, str] = {}                # class without chains -> met id
    for met, coeff in backbone_rxn.metabolites.items():
        if coeff >= 0:
            continue
        if met.id in class_of_biomass_met:
            class_abundance[class_of_biomass_met[met.id]] = {condition: -coeff}
        else:
            # A real metabolite in mmol; its abundance is the mass this coefficient makes.
            class_abundance[met.name] = {condition: -coeff * F.mass(F.parse(met.formula)) / 1000}
            plain_biomass[met.name] = met.id
    chain_abundance = {c.label: {condition: -chain_rxn.metabolites[model.metabolites.get_by_id(c.chain_met)]}
                       for c in inv.chains}

    # --- class metabolites -------------------------------------------------------------
    # A backbone that lies on the biomass path, or that metabolism outside the SLIME
    # layer uses, keeps its id as the class metabolite of its compartment.
    slime_rxn_ids = {r.id for r in model.reactions if _is_split(r)}
    layer_rxn_ids = {layer[k] for k in ("backbone_rxn", "chain_rxn", "merge_rxn",
                                        "backbone_exchange", "chain_exchange")}
    transports = {c.transport_rxn for c in inv.classes.values() if c.transport_rxn}
    backbone_mets = [m for m in model.metabolites
                     if (m.name or "").endswith(" backbone") and m.id not in layer.values()]
    kept_backbones: dict[tuple[str, str], str] = {}
    for c in inv.classes.values():
        if c.backbone_met:
            kept_backbones[(c.name, model.metabolites.get_by_id(c.backbone_met).compartment)] = c.backbone_met
            kept_backbones[(c.name, model.metabolites.get_by_id(c.biomass_met).compartment)] = c.biomass_met
    for m in backbone_mets:
        cls = m.name[: -len(" backbone")]
        others = [r for r in m.reactions
                  if r.id not in slime_rxn_ids | layer_rxn_ids and r.id not in transports
                  and not all((x.name or "").endswith(" backbone") for x in r.metabolites)]
        if others and cls in inv.classes:
            kept_backbones.setdefault((cls, m.compartment), m.id)

    needed = sorted({(s.lipid_class, s.comp) for s in inv.species.values()
                     if s.lipid_class != FATTY_ACID_CLASS} | set(kept_backbones))
    charge: dict = defaultdict(Counter)
    for s in inv.species.values():
        charge[s.lipid_class][model.metabolites.get_by_id(s.met_id).charge] += 1
    species_places = {(s.lipid_class, s.comp) for s in inv.species.values()
                      if s.lipid_class != FATTY_ACID_CLASS}
    unexpanded = []
    for (cls, comp), met_id in sorted(kept_backbones.items()):
        lipid_class = inv.classes[cls]
        if (cls, comp) not in species_places and met_id not in (lipid_class.backbone_met,
                                                                 lipid_class.biomass_met):
            unexpanded.append(UnexpandedRow(cls, comp, met_id))
            if not lipid_class.backbone_formula:
                lipid_class.backbone_formula = model.metabolites.get_by_id(met_id).formula or ""
    # A class metabolite that slimer left in place, because a skipped reaction still uses it, is
    # the class metabolite of its compartment already.
    species_ids = {s.met_id for s in inv.species.values()}
    backbone_ids = set(kept_backbones.values())
    left_pooled: dict[tuple[str, str], str] = {}
    for m in model.metabolites:
        if (m.name in inv.classes and m.id not in species_ids | backbone_ids | set(layer.values())
                and any(r.id not in slime_rxn_ids | layer_rxn_ids for r in m.reactions)):
            left_pooled.setdefault((m.name, m.compartment), m.id)
    for cls, comp in needed:
        lipid_class = inv.classes[cls]
        kept_id = kept_backbones.get((cls, comp)) or left_pooled.get((cls, comp))
        if kept_id is None:
            met = cobra.Metabolite(ids.take("s"), compartment=comp)
            model.add_metabolites([met])
        else:
            met = model.metabolites.get_by_id(kept_id)
        met.name = cls
        met.formula = lipid_class.formula
        met.charge = charge[cls].most_common(1)[0][0]
        inv.class_met[(cls, comp)] = met.id
    for s in inv.species.values():
        if s.lipid_class != FATTY_ACID_CLASS:
            s.parent_met = inv.class_met[(s.lipid_class, s.comp)]
    log(f"  {len(needed)} class metabolites, {len(set(kept_backbones.values()))} with the id "
        f"of the backbone they replace")

    # --- pools -----------------------------------------------------------------------------
    collapse = {s.met_id: s.parent_met for s in inv.species.values()
                if s.lipid_class != FATTY_ACID_CLASS}
    for (cls, comp), met_id in kept_backbones.items():
        collapse.setdefault(met_id, inv.class_met[(cls, comp)])
    coa_label = {m: c.label for c in inv.chains for m in c.acyl_coa}
    fa_label = {m: c.label for c in inv.chains for m in c.fatty_acid}

    lipid_rxns = [r for r in model.reactions
                  if r.id not in slime_rxn_ids | layer_rxn_ids
                  and any(m.id in collapse for m in r.metabolites)]
    pooled_mets: dict[str, dict[str, dict[str, str]]] = {"acyl_coa": {}, "fatty_acid": {}}
    for kind, labels in (("acyl_coa", coa_label), ("fatty_acid", fa_label)):
        for rxn in lipid_rxns:
            for met in rxn.metabolites:
                if met.id in labels:
                    pooled_mets[kind].setdefault(met.compartment, {})[labels[met.id]] = met.id

    fa_class = inv.classes.get(FATTY_ACID_CLASS)
    pools: dict[str, dict[str, dict[str, str]]] = {"acyl_coa": {}, "fatty_acid": {}}
    template = {"acyl_coa": ("acyl-CoA", "acyl-CoA pool"),
                "fatty_acid": ("fatty acid", "fatty acid pool")}
    # a pool metabolite that slimer left in place, because a skipped reaction still uses it, is
    # the pool metabolite of its compartment already
    chain_met_ids = set(coa_label) | set(fa_label)
    left_pools: dict[tuple[str, str], str] = {}
    for m in model.metabolites:
        if (m.name in (template["acyl_coa"][0], template["fatty_acid"][0])
                and m.id not in chain_met_ids | species_ids | backbone_ids | set(layer.values())
                and any(r.id not in slime_rxn_ids | layer_rxn_ids for r in m.reactions)):
            left_pools.setdefault((m.name, m.compartment), m.id)
    for kind in ("acyl_coa", "fatty_acid"):
        members_by_comp = dict(pooled_mets[kind])
        if kind == "fatty_acid" and fa_class:
            members_by_comp.setdefault("c", {})
            for chain in inv.chains:
                for m in chain.fatty_acid:
                    if model.metabolites.get_by_id(m).compartment == "c":
                        members_by_comp["c"].setdefault(chain.label, m)
        for comp in sorted(members_by_comp):
            pool_members = members_by_comp[comp]
            example_id = next(iter(pool_members.values()))
            example = model.metabolites.get_by_id(example_id)
            generic_formula = F.to_generic(example.formula, [coa_label.get(example_id) or fa_label[example_id]])
            if kind == "fatty_acid" and fa_class and comp == "c":
                met = model.metabolites.get_by_id(fa_class.biomass_met)
            elif (template[kind][0], comp) in left_pools:
                met = model.metabolites.get_by_id(left_pools[(template[kind][0], comp)])
            else:
                met = cobra.Metabolite(ids.take("s"), compartment=comp)
                model.add_metabolites([met])
            met.name, met.formula, met.charge = template[kind][0], generic_formula, example.charge
            pools[kind][comp] = {"met": met.id}
            if kind == "fatty_acid":
                inv.class_met[(FATTY_ACID_CLASS, comp)] = met.id
        for comp in sorted(pools[kind]):
            pool_members = members_by_comp[comp]
            share = {label: fraction[label] for label in pool_members}
            norm = sum(share.values())
            rxn = cobra.Reaction(ids.take("r"),
                                 name=f"{template[kind][1]}, {comp_name.get(comp, comp)}",
                                 lower_bound=-1000.0, upper_bound=1000.0)
            model.add_reactions([rxn])
            rxn.add_metabolites({model.metabolites.get_by_id(pool_members[label]): -share[label] / norm
                                 for label in sorted(pool_members)})
            rxn.add_metabolites({model.metabolites.get_by_id(pools[kind][comp]["met"]): 1.0})
            pools[kind][comp]["rxn"] = rxn.id
            if len(pool_members) < len(inv.chains):
                log(f"  NOTE: {template[kind][1]} in [{comp}] has only "
                    f"{', '.join(sorted(pool_members))}; their ratio is renormalised")
    for s in inv.species.values():
        if s.lipid_class == FATTY_ACID_CLASS:
            s.parent_met = pools["fatty_acid"]["c"]["met"]

    # --- rewrite lipid reactions ---------------------------------------------------------------
    original = {r.id: (dict((m.id, c) for m, c in r.metabolites.items()), r.name,
                       r.gene_reaction_rule, r.notes.get("note", "")) for r in lipid_rxns}
    pool_of = {}
    for kind, labels in (("acyl_coa", coa_label), ("fatty_acid", fa_label)):
        for met_id in labels:
            comp = model.metabolites.get_by_id(met_id).compartment
            if comp in pools[kind] and met_id in pooled_mets[kind].get(comp, {}).values():
                pool_of[met_id] = pools[kind][comp]["met"]
    for rxn in lipid_rxns:
        new: Counter = Counter()
        for met, coeff in rxn.metabolites.items():
            new[collapse.get(met.id) or pool_of.get(met.id) or met.id] += coeff
        rxn.subtract_metabolites(dict(rxn.metabolites))
        rxn.add_metabolites({model.metabolites.get_by_id(m): c for m, c in new.items()
                             if abs(c) > 1e-12})
    empty = [r for r in lipid_rxns if not r.metabolites]
    if empty:
        raise UnslimerError(f"reactions empty after collapse: {[r.id for r in empty][:10]}")

    # --- remove the SLIME layer ----------------------------------------------------------------
    excluded_backbones = {m.id for m in backbone_mets if m.id not in collapse}
    blocked_transports = [r for r in model.reactions
                          if r.id not in transports and r.metabolites
                          and all(m.id in excluded_backbones | set(collapse) for m in r.metabolites)
                          and any(m.id in excluded_backbones for m in r.metabolites)]
    removed_rxns = [model.reactions.get_by_id(i) for i in sorted(slime_rxn_ids)] + blocked_transports
    removed_rxns += [model.reactions.get_by_id(layer[k])
                     for k in ("backbone_rxn", "chain_rxn", "backbone_exchange", "chain_exchange")]
    model.remove_reactions(removed_rxns)
    log(f"  removed {len(slime_rxn_ids)} split reactions, {len(blocked_transports)} transports of "
        f"backbones off the biomass path, and the backbone and chain pseudoreactions")

    # --- merge duplicates ------------------------------------------------------------------------
    lookup_species_names = sorted(
        ((model.metabolites.get_by_id(s.met_id).name, s.lipid_class) for s in inv.species.values()
         if inv.classes[s.lipid_class].name_style == "lookup"),
        key=lambda nc: -len(nc[0]))

    def plain_name(name: str) -> str:
        name = strip_chain_annotation(name)
        for species_name, cls in lookup_species_names:
            name = name.replace(species_name, cls)
        return name

    groups: dict[tuple, list[cobra.Reaction]] = defaultdict(list)
    for rxn in lipid_rxns:
        key = (tuple(sorted((m.id, round(c, 10)) for m, c in rxn.metabolites.items())),
               rxn.lower_bound, rxn.upper_bound)
        groups[key].append(rxn)
    parent_of: dict[str, str] = {}
    to_remove: list[cobra.Reaction] = []
    for group in groups.values():
        members = group
        members.sort(key=lambda r: r.id)
        survivor = members[0]
        names = {plain_name(r.name) for r in members}
        merged = _merge_name(names, merge_names)
        if merged is None:
            raise UnslimerError(f"reactions {[r.id for r in members]} become identical but their "
                                f"names differ: {sorted(names)}")
        survivor.name = merged
        survivor.gene_reaction_rule = _gpr_union([original[r.id][2] for r in members])
        confidence = {r.notes.get("confidence_score") for r in members}
        if len(confidence) > 1:
            raise UnslimerError(f"reactions {[r.id for r in members]} become identical but their "
                                f"confidence scores differ: {sorted(map(str, confidence))}")
        for r in members:
            parent_of[r.id] = survivor.id
        to_remove += members[1:]
    model.remove_reactions(to_remove)
    log(f"  merged {len(lipid_rxns)} lipid reactions into {len(groups)}")
    by_stoich: dict[tuple, list[cobra.Reaction]] = defaultdict(list)
    for members in groups.values():
        survivor = members[0]
        by_stoich[tuple(sorted((m.id, round(c, 10)) for m, c in survivor.metabolites.items()))].append(survivor)
    for same in by_stoich.values():
        if len(same) > 1:
            log("  NOTE: reactions with identical stoichiometry and different bounds, left unmerged: "
                + ", ".join(f"{r.id} {r.bounds}" for r in same))

    # --- lipid pseudoreaction -------------------------------------------------------------------------
    mean_r = sum(fraction[label] * F.mass(F.acyl_r(label)) for label in fraction)
    merge_rxn = model.reactions.get_by_id(layer["merge_rxn"])
    lipid_met = model.metabolites.get_by_id(layer["lipid_met"])
    merge_rxn.subtract_metabolites(dict(merge_rxn.metabolites))
    stoich = {}
    for cls, values in class_abundance.items():
        grams = values[condition]
        if cls in plain_biomass:
            met = model.metabolites.get_by_id(plain_biomass[cls])
            mw = F.mass(F.parse(met.formula))
        else:
            lipid_class = inv.classes[cls]
            met = model.metabolites.get_by_id(lipid_class.biomass_met)
            counts = F.parse(lipid_class.formula)
            mw = F.mass(counts) + counts["R"] * mean_r
        stoich[met] = -grams / (mw / 1000)
    stoich[lipid_met] = 1.0
    merge_rxn.add_metabolites(stoich)
    merge_rxn.name = "lipid pseudoreaction"
    merge_rxn.bounds = (0.0, 1000.0)

    # --- remove orphaned metabolites --------------------------------------------------------------
    orphans = [m for m in model.metabolites if not m.reactions and
               (m.id in inv.species and inv.species[m.id].lipid_class != FATTY_ACID_CLASS
                or _CHAIN_MET_RE.match(m.name or "")
                or m.id in (layer["backbone_met"], layer["chain_met"])
                or m.id in {b.id for b in backbone_mets})]
    model.remove_metabolites(orphans)
    leftover = [m.id for m in model.metabolites if (m.name or "").endswith(" backbone")
                and m.name[: -len(" backbone")] not in excluded]
    if leftover:
        raise UnslimerError(f"backbone metabolites left in the pooled model: {leftover}")
    log(f"  removed {len(orphans)} metabolites")

    # --- config ----------------------------------------------------------------------------------------
    plain_rows = [LipidClass(name=cls, positions=0, name_style="", formula=model.metabolites.get_by_id(m).formula,
                             biomass_met=m) for cls, m in plain_biomass.items()]
    reaction_rows = []
    species_ids = {m for m, s in inv.species.items() if s.lipid_class != FATTY_ACID_CLASS}
    for rxn_id, (stoich_before, name, gpr, note) in original.items():
        if not species_ids & set(stoich_before):
            continue
        parent = model.reactions.get_by_id(parent_of[rxn_id])
        parent_note = parent.notes.get("note", "")
        reaction_rows.append(ReactionRow(
            parent_rxn=parent.id,
            chains=_reaction_chains_from(stoich_before, inv.species),
            rxn_id=rxn_id, name=name,
            gpr="" if gpr == parent.gene_reaction_rule else gpr,
            note="" if note == parent_note else note,
            participants=",".join(sorted(_participants(stoich_before, inv.species, pools, pool_of,
                                                       coa_label, fa_label)))))
    reaction_rows.sort(key=lambda r: (r.parent_rxn, r.rxn_id))

    config = LipidConfig(
        default_condition=condition,
        pooled_biomass_rxn=layer["merge_rxn"],
        slime_layer=layer,
        chains=inv.chains,
        excluded_classes=excluded,
        classes=sorted(inv.classes.values(), key=lambda c: c.name) + plain_rows,
        species=sorted(inv.species.values(), key=lambda s: (s.lipid_class, s.comp, s.chains)),
        reactions=reaction_rows,
        unexpanded=unexpanded,
        class_abundance=class_abundance,
        chain_abundance=chain_abundance,
        pools=pools,
    )
    config.exceptions = _find_exceptions(model, config, original, inv, pool_of, parent_of,
                                         coa_label, fa_label, pools, log)
    log(f"Output: {len(model.reactions)} reactions, {len(model.metabolites)} metabolites")
    return config


def _find_exceptions(model, config, original, inv, pool_of, parent_of, coa_label, fa_label,
                     pools, log) -> list[ExceptionRow]:
    """Expand the pooled model with ``slimer`` and list what differs from the input model.

    For every pooled reaction whose expansion differs from the input, one ``map`` row per
    chain-specific reaction of the input gives the configuration of each participant.
    """
    from .expand import _Builder
    builder = _Builder(model, config, config.default_condition, "first", lambda *a: None)
    builder.read_pools()
    _, expansions = builder.expand_all()
    strict = _Builder(model, config, config.default_condition, "strict", lambda *a: None)
    strict.read_pools()
    strict.expand_all()                    # reactions it fails on are ambiguous or unbalanced
    failed = builder.failed | strict.failed
    mine: dict[str, Counter] = defaultdict(Counter)
    for e in expansions:
        mine[e["parent"].id][e["key"]] += 1
    published: dict[str, Counter] = defaultdict(Counter)
    for row in config.reactions:
        published[row.parent_rxn][frozenset(chains_from_text(t) for t in row.chains.split("|"))] += 1
    differing = [p for p in sorted(set(mine) | set(published))
                 if mine.get(p, Counter()) != published.get(p, Counter()) or p in failed]

    species_ids = {m for m, s in inv.species.items() if s.lipid_class != FATTY_ACID_CLASS}
    rows = []
    for rxn_id in sorted(original):
        parent = parent_of[rxn_id]
        stoich = original[rxn_id][0]
        if parent not in differing or not species_ids & set(stoich):
            continue
        items = _participants(stoich, inv.species, pools, pool_of, coa_label, fa_label)
        rows.append(ExceptionRow(parent_rxn=parent, action="map", mapping=",".join(items)))
    log(f"  {len(differing)} pooled reactions expand differently from the input and get "
        f"{len(rows)} rows in exceptions.tsv")
    return rows


def _participants(stoich, species, pools, pool_of, coa_label, fa_label) -> list[str]:
    """The ``met=chains`` items of the class and pool participants of a chain-specific reaction."""
    items = []
    for met_id in stoich:
        member = species.get(met_id)
        if member is not None and member.lipid_class != FATTY_ACID_CLASS:
            items.append(f"{member.parent_met}={chains_to_text(member.chains)}")
        elif member is not None:
            items.append(f"{pools['fatty_acid'][member.comp]['met']}={member.chains[0]}")
        elif met_id in pool_of:
            items.append(f"{pool_of[met_id]}={coa_label.get(met_id) or fa_label[met_id]}")
    return items


def _reaction_chains_from(stoich: dict[str, float], species: dict[str, Species]) -> str:
    configs = [species[m].chains for m in stoich if m in species]
    width = max(len([c for c in cfg if c]) for cfg in configs)
    chosen = []
    for cfg in configs:
        if len([c for c in cfg if c]) == width and cfg not in chosen:
            chosen.append(cfg)
    return "|".join(chains_to_text(c) for c in chosen)


def main(argv: list[str]) -> None:
    from raven_toolbox.io import read_yaml_model, write_yaml_model
    model_in, model_out, config_yml = (Path(a) for a in argv[1:4])
    model = read_yaml_model(str(model_in))
    config = unslimer(model, read_profile(config_yml))
    model_out.parent.mkdir(parents=True, exist_ok=True)
    write_yaml_model(model, str(model_out))
    write_config(config, config_yml)


if __name__ == "__main__":
    main(sys.argv)
