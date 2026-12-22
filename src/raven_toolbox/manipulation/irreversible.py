"""Convert reversible reactions to an irreversible (forward and reverse) form."""
from __future__ import annotations

import copy

import cobra
from cobra.util.solver import linear_reaction_coefficients

from raven_toolbox.utils.gpr import set_gene_rule
from raven_toolbox.utils.sort import negate_delta_g


def convert_to_irreversible(
    model: cobra.Model, rxns: list[str] | None = None
) -> list[str]:
    """Split every reversible reaction into a forward and a reverse reaction.

    The split applies to each reaction with ``lb < 0``, including exchange (boundary)
    reactions, as in RAVEN's ``convertToIrrev``:

    - The original reaction is kept as the forward direction. Its
      lower bound is set to 0.
    - A new reaction with the same ID plus a ``_REV`` suffix is added,
      representing the reverse direction. Its stoichiometry is the
      negation of the original and its bounds are ``(0, -original_lb)``.
      It takes the name of the original (with " (reversible)" appended), the
      gene-protein rule, the subsystem, the annotations and the notes
      of the original, with the sign of the ``deltaG`` note reversed.
      RAVEN's ``convertToIrrev`` copies the same per-reaction fields
      (``eccodes``, ``rxnMiriams``, ``subSystems``, ``rxnNotes``, ...).
    - The forward reaction keeps the objective coefficient ``c`` of the original,
      and the reverse reaction gets ``-c``, so that a flux distribution has the
      same objective value before and after the split.

    Parameters
    ----------
    model
        The ``cobra.Model``, modified in place.
    rxns
        Reaction IDs eligible for splitting. Reactions outside this set
        are left unchanged even if reversible. Defaults to every
        reaction in the model, as the ``rxns`` argument of RAVEN's
        ``convertToIrrev`` defaults to ``model.rxns``.

    Returns
    -------
    list of str
        Sorted IDs of newly added reverse reactions (the ones ending in
        ``_REV``). The forward reactions keep their original IDs.

    Raises
    ------
    ValueError
        If the model already has a reaction with the id of a new reverse reaction.
    """
    eligible = None if rxns is None else set(rxns)
    taken = [r.id for r in model.reactions if r.lower_bound < 0 and f"{r.id}_REV" in model.reactions
             and (eligible is None or r.id in eligible)]
    if taken:
        raise ValueError(
            f"The model already has a reaction <id>_REV for the reversible reactions {taken}.")

    reverse_rxns_to_add: list[cobra.Reaction] = []
    forward_updates: list[cobra.Reaction] = []
    reverse_objective: dict[cobra.Reaction, float] = {}
    objective = linear_reaction_coefficients(model)

    for rxn in model.reactions:
        if rxn.lower_bound >= 0:
            continue
        if eligible is not None and rxn.id not in eligible:
            continue

        rev_rxn = cobra.Reaction(
            id=f"{rxn.id}_REV",
            name=(f"{rxn.name} (reversible)" if rxn.name else f"{rxn.id}_REV"),
        )
        rev_rxn.bounds = (max(0.0, -rxn.upper_bound), -rxn.lower_bound)
        rev_rxn.add_metabolites({m: -c for m, c in rxn.metabolites.items()})
        set_gene_rule(rev_rxn, rxn.gpr)
        rev_rxn.subsystem = rxn.subsystem
        rev_rxn.annotation = copy.deepcopy(rxn.annotation)
        rev_rxn.notes = copy.deepcopy(rxn.notes)
        negate_delta_g(rev_rxn)

        reverse_rxns_to_add.append(rev_rxn)
        forward_updates.append(rxn)
        if objective.get(rxn):
            reverse_objective[rev_rxn] = -objective[rxn]

    for rxn in forward_updates:
        rxn.bounds = (0.0, max(0.0, rxn.upper_bound))

    if reverse_rxns_to_add:
        model.add_reactions(reverse_rxns_to_add)

    for reverse, coefficient in reverse_objective.items():
        reverse.objective_coefficient = coefficient

    return sorted(r.id for r in reverse_rxns_to_add)
