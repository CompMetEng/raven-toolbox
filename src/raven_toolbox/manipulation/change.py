"""Change the stoichiometry of existing reactions from equation strings.

Editing the ``Reaction`` object in place changes its stoichiometry only; cobra keeps its id,
name, bounds, GPR, subsystem and position.

The equation is parsed with the metabolite matching of
:func:`~raven_toolbox.manipulation.add.add_reactions_from_equations` (including the name and
``name[comp]`` modes that cobra lacks), and the metabolites of the reaction are replaced.

Bounds are left unchanged, even if the arrow of the new equation implies a different
reversibility; the bounds are set separately.
"""
from __future__ import annotations

from collections.abc import Mapping

import cobra
from cobra import Metabolite, Reaction

from raven_toolbox.manipulation.add import _stoichiometry
from raven_toolbox.utils.gpr import set_gene_rule
from raven_toolbox.utils.ids import id_sequence
from raven_toolbox.utils.parse import name_compartment_index

__all__ = ["change_reaction_equations", "change_gene_reaction_rules"]


def change_reaction_equations(
    model: cobra.Model,
    equations: Mapping[str, str],
    *,
    mets_by: str = "id",
    compartment: str | None = None,
    allow_new_mets: bool = False,
    new_met_prefix: str = "m_",
) -> list[Reaction]:
    """Replace the stoichiometry of existing reactions.

    Parameters
    ----------
    model
        Target ``cobra.Model``, mutated in place.
    equations
        Mapping of ``reaction_id -> equation string``. Every ID must already
        exist in the model. The equation syntax is that of
        :func:`~raven_toolbox.manipulation.add.add_reactions_from_equations`.
    mets_by, compartment, allow_new_mets, new_met_prefix
        Metabolite-matching options, as in ``add_reactions_from_equations``.

    Returns
    -------
    list of cobra.Reaction
        The reactions changed, in input order.

    Notes
    -----
    Bounds are not modified, as in RAVEN. Changing an equation from
    ``-->`` to ``<=>`` leaves the reaction irreversible until the bounds are set.
    """
    if mets_by not in ("id", "name"):
        raise ValueError(f"mets_by must be 'id' or 'name', got {mets_by!r}")

    # The model is changed after every equation is read, so that an error leaves it unchanged.
    pending: list[tuple[Reaction, dict[Metabolite, float]]] = []
    new_mets: dict[str, Metabolite] = {}
    met_index = name_compartment_index(model)
    new_ids = id_sequence((m.id for m in model.metabolites), new_met_prefix)
    for rxn_id, equation in equations.items():
        if rxn_id not in model.reactions:
            raise ValueError(f"Reaction {rxn_id!r} not found in the model.")
        rxn = model.reactions.get_by_id(rxn_id)

        coeffs, _reversible = _stoichiometry(
            model,
            equation,
            mets_by=mets_by,
            compartment=compartment,
            allow_new_mets=allow_new_mets,
            new_ids=new_ids,
            met_index=met_index,
            new_mets=new_mets,
        )
        pending.append((rxn, coeffs))

    model.add_metabolites(list(new_mets.values()))
    for rxn, coeffs in pending:
        rxn.subtract_metabolites(dict(rxn.metabolites), combine=True)
        rxn.add_metabolites(coeffs)

    return [rxn for rxn, _coeffs in pending]


def change_gene_reaction_rules(
    model: cobra.Model,
    rules: Mapping[str, str],
    *,
    replace: bool = True,
) -> list[Reaction]:
    """Set or append gene-reaction rules on existing reactions.

    Rules are read with :func:`~raven_toolbox.utils.parse_gr_rule`, the grammar of RAVEN's
    ``parseGrRule`` (``G1&G2`` is one gene id); a rule that the grammar does not accept is read with
    cobra's parser. New genes are created in the model. ``replace=False`` appends the rule
    as an isozyme, as RAVEN's ``changeGrRules`` with ``replace`` false does.

    Parameters
    ----------
    model
        Target ``cobra.Model``, mutated in place.
    rules
        Mapping of ``reaction_id -> GPR string``. Every ID must already exist.
    replace
        If True (default), overwrite the existing GPR. If False, append the new
        rule as an isozyme: ``(old) or (new)`` (``new`` if the reaction has
        no GPR).

    Returns
    -------
    list of cobra.Reaction
        The reactions changed, in input order.
    """
    changed: list[Reaction] = []
    for rxn_id, rule in rules.items():
        if rxn_id not in model.reactions:
            raise ValueError(f"Reaction {rxn_id!r} not found in the model.")
        rxn = model.reactions.get_by_id(rxn_id)

        if replace or not rxn.gene_reaction_rule:
            new_rule = rule
        elif not rule.strip():
            new_rule = rxn.gene_reaction_rule
        else:
            new_rule = f"({rxn.gene_reaction_rule}) or ({rule})"

        set_gene_rule(rxn, new_rule)
        changed.append(rxn)

    return changed
