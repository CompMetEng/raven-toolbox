"""Sort a model's identifiers alphabetically and standardise reaction directions and ordering.

Sorted lists give deterministic output, which keeps diffs of written model files small.
cobra's ``DictList.sort`` reorders one list and rebuilds its lookup index; cobra has no single
call that sorts a whole model, and :func:`sort_identifiers` is that call.
"""
from __future__ import annotations

import cobra
import numpy as np

from raven_toolbox.utils.parse import subsystem_to_str

#: Subsystems with more reactions than this are skipped by the reaction-order search.
MAX_SUBSYSTEM_REACTIONS = 250


def sort_identifiers(model: cobra.Model) -> cobra.Model:
    """Sort reactions, metabolites and genes alphabetically by ID, in place.

    Returns the same model object. Compartments are a plain dict, which this function leaves
    unchanged; writers sort them as needed.

    Parameters
    ----------
    model : cobra.Model
        Model sorted in place.
    """
    model.reactions.sort(key=lambda r: r.id)
    model.metabolites.sort(key=lambda m: m.id)
    model.genes.sort(key=lambda g: g.id)
    return model


def _subsystem_entries(rxn: cobra.Reaction) -> list[str]:
    return [e for e in subsystem_to_str(rxn.subsystem).split(";") if e]


def _subsystem_groups(model: cobra.Model) -> dict[str, list[int]]:
    """Map each subsystem name (sorted) to the indices of the reactions that list it."""
    groups: dict[str, list[int]] = {}
    for i, rxn in enumerate(model.reactions):
        for name in set(_subsystem_entries(rxn)):
            groups.setdefault(name, []).append(i)
    return {name: groups[name] for name in sorted(groups)}


def _stoichiometry_columns(model: cobra.Model, indices: list[int]) -> np.ndarray:
    """Dense (involved metabolites x reactions) stoichiometry of the given reactions."""
    met_index = {m.id: i for i, m in enumerate(model.metabolites)}
    columns = [{met_index[m.id]: c for m, c in model.reactions[i].metabolites.items() if c != 0} for i in indices]
    rows = sorted({r for column in columns for r in column})
    row_of = {r: k for k, r in enumerate(rows)}
    sub = np.zeros((len(rows), len(indices)))
    for j, column in enumerate(columns):
        for r, c in column.items():
            sub[row_of[r], j] = c
    return sub


def _order_score(sub: np.ndarray) -> int:
    """Number of metabolites whose first producing reaction precedes the first consuming one.

    Two columns are appended so that every metabolite is produced and consumed at the end.
    """
    ones = np.ones((sub.shape[0], 1))
    s = np.hstack([sub, ones, -ones])
    first_produced = (s > 0).argmax(axis=1)
    first_consumed = (s < 0).argmax(axis=1)
    return int((first_produced < first_consumed).sum())


def subsystem_order_scores(model: cobra.Model) -> dict[str, int]:
    """Order score of every subsystem with 2 to 250 reactions, in the current reaction order.

    The score is the number of metabolites of the subsystem that are produced by a reaction
    before the first reaction that consumes them (reaction directions as stored). It is the
    quantity that ``sort_model(..., sort_reaction_order=True)`` maximises.

    Parameters
    ----------
    model : cobra.Model
        Model whose reaction order is scored. It is not modified.
    """
    scores = {}
    for name, indices in _subsystem_groups(model).items():
        if 2 <= len(indices) <= MAX_SUBSYSTEM_REACTIONS:
            scores[name] = _order_score(_stoichiometry_columns(model, indices))
    return scores


def negate_delta_g(rxn: cobra.Reaction) -> None:
    """Negate the Gibbs energy in ``rxn.notes["deltaG"]``, as text when it is text. A note that is
    missing or not a number is left as it is."""
    value = rxn.notes.get("deltaG")
    try:
        negated = 0.0 - float(value)
    except (TypeError, ValueError):
        return
    rxn.notes["deltaG"] = str(negated) if isinstance(value, str) else negated


def reverse_reaction(rxn: cobra.Reaction) -> None:
    """Write ``rxn`` in the opposite direction, with its bounds, objective coefficient and Gibbs
    energy, so that the model keeps its solutions."""
    negate_delta_g(rxn)
    coefficient = rxn.objective_coefficient
    for met, coef in list(rxn.metabolites.items()):
        rxn.add_metabolites({met: -coef}, combine=False)
    rxn.bounds = (-rxn.upper_bound, -rxn.lower_bound)
    if coefficient:
        rxn.objective_coefficient = -coefficient


def reversible_orientation(rxn: cobra.Reaction, met_index: dict[str, int]) -> int:
    """``-1`` when a reversible reaction is written with its first metabolite (sorted by name and
    compartment) as a product, so ``sort_reversible`` would reverse it; ``1`` otherwise."""
    if not rxn.reversibility:
        return 1
    mets = sorted((m for m, c in rxn.metabolites.items() if c != 0), key=lambda m: met_index[m.id])
    if not mets:
        return 1
    first = sorted(mets, key=lambda m: f"{m.name or m.id}{m.compartment}")[0]
    return -1 if rxn.metabolites[first] > 0 else 1


def _sort_reversible(model: cobra.Model) -> None:
    met_index = {m.id: i for i, m in enumerate(model.metabolites)}
    for rxn in model.reactions:
        if reversible_orientation(rxn, met_index) < 0:
            reverse_reaction(rxn)


def _sort_subsystem_order(model: cobra.Model, rng: np.random.Generator) -> None:
    for name in _subsystem_groups(model):
        indices = _subsystem_groups(model).get(name, [])
        n = len(indices)
        if n < 2 or n > MAX_SUBSYSTEM_REACTIONS:
            continue
        rxns = [model.reactions[i] for i in indices]
        rev_local = [j for j, r in enumerate(rxns) if r.reversibility]
        sub = _stoichiometry_columns(model, indices)

        order = np.arange(n)
        old_rev = np.ones(len(rev_local))
        old_score = -np.inf
        counter = 0
        first_iter = True
        while True:
            counter += 1
            if counter == 100 * n:
                break
            new_order = order.copy()
            rev = old_rev.copy()
            if not first_iter:
                y = rng.permutation(n)[:2]
                new_order[y[0]] = order[y[1]]
                new_order[y[1]] = order[y[0]]
                # With a 50% chance, one reversible reaction is also reversed.
                if rng.random() > 0.5 and len(rev) > 0:
                    k = rng.integers(len(rev))
                    rev[k] = -rev[k]
            first_iter = False

            temp = sub.copy()
            for k, j in enumerate(rev_local):
                if rev[k] == -1:
                    temp[:, j] = -temp[:, j]
            score = _order_score(temp[:, new_order])
            if score >= old_score:
                if score > old_score:
                    counter = 0
                old_score = score
                old_rev = rev
                order = new_order

        for k, j in enumerate(rev_local):
            if old_rev[k] == -1:
                reverse_reaction(rxns[j])
        slots = sorted(indices)
        placed = {rxns[order[k]].id: slots[k] for k in range(n)}
        position = {r.id: i for i, r in enumerate(model.reactions)}
        position.update(placed)
        model.reactions.sort(key=lambda r: position[r.id])


def sort_model(
    model: cobra.Model,
    *,
    sort_reversible: bool = False,
    sort_met_name: bool = False,
    sort_reaction_order: bool = False,
    seed: int | None = None,
) -> cobra.Model:
    """Standardise the direction and order of reactions and metabolites, in place.

    Mirrors RAVEN's ``sortModel``. Returns the same (mutated) model.

    Parameters
    ----------
    model
        The model to sort.
    sort_reversible
        Reverse the stoichiometry of each reversible reaction whose metabolite that is first
        in sorted order of ``name + compartment`` is a product; that metabolite then is a
        reactant. The bounds and the objective coefficient are mirrored, so the model keeps its
        solutions. Ignored when ``sort_reaction_order`` is true.
    sort_met_name
        Order the metabolites of the model by ``name[compartment]``.
    sort_reaction_order
        Reorder the reactions of each subsystem with 2 to 250 reactions, and reverse reversible
        reactions, to maximise the number of metabolites that are produced before they are
        consumed (see ``subsystem_order_scores``). A reaction that lists several subsystems
        takes part in each of them in turn. Reactions without a subsystem are not moved.
    seed
        Seed of the random generator of the reaction-order search; ``None`` draws fresh entropy.

    Notes
    -----
    The reaction-order search is the random pair-swap search of ``sortModel.m``, with the same
    score and stop rule. It draws from a numpy generator, so the same seed gives a different
    permutation than in MATLAB; their scores can be compared. RAVEN positions the reactions of
    a later subsystem with indices found before the first subsystem is reordered; here the
    positions are found again after each subsystem, which gives the same result when no
    reaction lists several subsystems.
    """
    if sort_met_name:
        model.metabolites.sort(key=lambda m: f"{m.name or m.id}[{m.compartment}]")
    if sort_reversible and not sort_reaction_order:
        _sort_reversible(model)
    if sort_reaction_order:
        _sort_subsystem_order(model, np.random.default_rng(seed))
    return model
