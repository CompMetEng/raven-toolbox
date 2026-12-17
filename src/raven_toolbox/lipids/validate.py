"""Check a lipid config against a pooled model."""
from __future__ import annotations

import cobra

from .config import LipidConfig


def validate_config(model: cobra.Model, config: LipidConfig) -> list[str]:
    """List the ways in which ``config`` does not fit the pooled ``model``.

    The ids of the config are of two kinds. *Created* ids (species of chain-specific
    classes, split reactions and the reactions that ``slimer`` adds) must not be in the
    model, so that a curation cannot reuse an id that ``slimer`` will add. *Referenced*
    ids (parent metabolites and reactions, backbone and biomass metabolites, transport
    reactions) must be in the model, so that a renamed or deleted parent is found.
    An empty list means that the config fits the model.
    """
    mets = {m.id for m in model.metabolites}
    rxns = {r.id for r in model.reactions}
    problems: list[str] = []
    kept = {c.name for c in config.classes if c.name_style == "metabolite"}
    for s in config.species:
        if s.parent_met not in mets:
            problems.append(f"species {s.met_id}: parent metabolite {s.parent_met} is not in the model")
        if (s.met_id in mets) != (s.lipid_class in kept):
            problems.append(
                f"species {s.met_id}: id is {'' if s.met_id in mets else 'not '}in the model, "
                f"but class {s.lipid_class!r} is {'' if s.lipid_class in kept else 'not '}"
                "a metabolite class")
        if s.split_rxn_id and s.split_rxn_id in rxns:
            problems.append(f"species {s.met_id}: split reaction {s.split_rxn_id} is in the model")
    for r in config.reactions:
        if r.parent_rxn not in rxns:
            problems.append(f"reaction {r.rxn_id}: parent reaction {r.parent_rxn} is not in the model")
        if r.rxn_id != r.parent_rxn and r.rxn_id in rxns:
            problems.append(f"reaction {r.rxn_id} is in the model")
    for c in config.classes:
        for met_id in (c.backbone_met, c.biomass_met):
            if met_id and met_id not in mets:
                problems.append(f"class {c.name}: metabolite {met_id} is not in the model")
        if c.transport_rxn and c.transport_rxn not in rxns:
            problems.append(f"class {c.name}: transport reaction {c.transport_rxn} is not in the model")
    return problems
