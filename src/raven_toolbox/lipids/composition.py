"""Set the lipid composition of a pooled model from the abundance files of the config.

A new lipidomics dataset is a new column in ``class_abundance.tsv`` and
``chain_abundance.tsv``; this writes it into the pooled model without a rerun of
``unslimer``::

    python -m raven_toolbox.lipids.composition <pooled model.yml> <config.yml> <condition> [<output model.yml>]

Two things in the pooled model depend on the condition:

* the pooling reactions: each converts the chain-specific acyl-CoA or fatty acid
  metabolites of a compartment into the pooled one at the molar ratio of the chains in
  ``chain_abundance.tsv`` (renormalised over the chains the compartment has);
* the lipid pseudoreaction: each class in biomass takes ``abundance / mean species molar
  mass`` mmol per gDW. The mean species molar mass is the class formula without R plus one
  mean R per acyl position, weighted by the molar chain ratio of all chains. A class without
  chains (ergosterol) takes its abundance divided by its molar mass.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cobra

from . import formula as F
from .config import LipidConfig, read_config


class CompositionError(RuntimeError):
    pass


def chain_fractions(config: LipidConfig, condition: str) -> dict[str, float]:
    """Molar fraction of each chain, from the chain abundances (g/gDW) of ``condition``."""
    molar = {}
    for chain in config.chains:
        values = config.chain_abundance.get(chain.label, {})
        if condition not in values:
            raise CompositionError(f"no abundance of chain {chain.label!r} for condition {condition!r}")
        molar[chain.label] = values[condition] / (F.mass(F.parse(chain.formula)) / 1000)
    total = sum(molar.values())
    return {label: v / total for label, v in molar.items()}


def mean_species_mass(lipid_class, fraction: dict[str, float]) -> float:
    """Mean molar mass (g/mol) of the species of a class, with the mean chain of ``fraction``."""
    counts = F.parse(lipid_class.formula)
    mean_r = sum(fraction[label] * F.mass(F.acyl_r(label)) for label in fraction)
    return F.mass(counts) + counts["R"] * mean_r


def chain_balance(config: LipidConfig, condition: str) -> tuple[float, float]:
    """The chains (mmol/gDW) that the chain abundances supply and that the class abundances need.

    The classes with chains in the biomass need ``abundance / mean species molar mass`` species
    per gDW, each with one chain per acyl position; the chain abundances (g/gDW) divided by the
    molar mass of the chain supply them. The two agree when both come from one lipidomics
    dataset; the SLIME model needs them to agree within a few tenths of a percent to grow.
    """
    fraction = chain_fractions(config, condition)
    supply = sum(config.chain_abundance[chain.label][condition]
                 / (F.mass(F.parse(chain.formula)) / 1000) for chain in config.chains)
    demand = 0.0
    for cls in config.classes:
        values = config.class_abundance.get(cls.name, {})
        if cls.biomass_met and cls.positions > 0 and condition in values:
            demand += values[condition] / (mean_species_mass(cls, fraction) / 1000) * cls.positions
    return supply, demand


def balance_chain_abundance(config: LipidConfig, condition: str) -> float:
    """Scale the chain abundances of ``condition`` so that they supply the chains the classes need.

    All chains are scaled by the same factor, so the chain distribution stays as measured and
    only the total changes. ``config`` is changed in place and the factor is returned. Use it when
    :func:`chain_balance` shows that the two abundances of a condition disagree, for example
    because the class and chain abundances were measured or scaled separately; the SLIME model
    can only grow when the chains supplied and needed agree within a few tenths of a percent.
    """
    supply, demand = chain_balance(config, condition)
    if supply <= 0 or demand <= 0:
        raise CompositionError(f"no chains to balance for condition {condition!r}")
    factor = demand / supply
    for chain in config.chains:
        config.chain_abundance[chain.label][condition] *= factor
    return factor


def set_lipid_composition(model: cobra.Model, config: LipidConfig,
                          condition: str | None = None) -> cobra.Model:
    """Write the pooling reactions and the lipid pseudoreaction of ``condition`` into ``model``."""
    condition = condition or config.default_condition
    fraction = chain_fractions(config, condition)

    label_of: dict[str, dict[str, str]] = {"acyl_coa": {}, "fatty_acid": {}}
    for chain in config.chains:
        for met_id in chain.acyl_coa:
            label_of["acyl_coa"][met_id] = chain.label
        for met_id in chain.fatty_acid:
            label_of["fatty_acid"][met_id] = chain.label
    for kind, by_comp in config.pools.items():
        for entry in by_comp.values():
            rxn = model.reactions.get_by_id(entry["rxn"])
            members = [m for m, c in rxn.metabolites.items() if c < 0]
            share = {m: fraction[label_of[kind][m.id]] for m in members}
            total = sum(share.values())
            pooled = model.metabolites.get_by_id(entry["met"])
            rxn.subtract_metabolites(dict(rxn.metabolites))
            rxn.add_metabolites({m: -v / total for m, v in share.items()})
            rxn.add_metabolites({pooled: 1.0})

    layer = config.slime_layer
    rxn = model.reactions.get_by_id(config.pooled_biomass_rxn)
    stoich = {model.metabolites.get_by_id(layer["lipid_met"]): 1.0}
    classes = {c.name: c for c in config.classes}
    for name, cls in classes.items():
        if not cls.biomass_met:
            continue
        values = config.class_abundance.get(name, {})
        if condition not in values:
            raise CompositionError(f"no abundance of class {name!r} for condition {condition!r}")
        mw = (F.mass(F.parse(cls.formula)) if cls.positions == 0
              else mean_species_mass(cls, fraction))
        stoich[model.metabolites.get_by_id(cls.biomass_met)] = -values[condition] / (mw / 1000)
    rxn.subtract_metabolites(dict(rxn.metabolites))
    rxn.add_metabolites(stoich)
    return model


def main(argv: list[str]) -> None:
    from raven_toolbox.io import read_yaml_model, write_yaml_model
    if len(argv) not in (4, 5):
        raise SystemExit(__doc__)
    model_path, config_yml, condition = argv[1], Path(argv[2]), argv[3]
    model = read_yaml_model(model_path)
    set_lipid_composition(model, read_config(config_yml), condition)
    write_yaml_model(model, argv[4] if len(argv) == 5 else model_path)


if __name__ == "__main__":
    main(sys.argv)
