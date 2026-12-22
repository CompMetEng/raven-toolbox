"""Shared data structures and materialisation for compartment assignment.

This module holds the pieces that the compartment-assignment method builds on, independent of how
placement is decided:

* :class:`AssignmentProposal`: the outcome of an assignment (per-reaction and per-gene compartments,
  added transports and gap-fill reactions, and a growth certificate);
* :class:`GrowthCondition`: a soft multi-medium growth requirement;
* :func:`apply_assignment`: materialise a proposal into a compartmentalised :class:`cobra.Model`
  (a deep copy). It moves reactions to their compartments, duplicates them for multi-localisation,
  adds the star-topology transports and adds any gap-fill reactions.

Placement is decided by :func:`raven_toolbox.localization.assign_compartments`, which accepts a
placement only if an FBA on the model built by :func:`apply_assignment` reaches the growth floor.
Localisation evidence is a ``gene x compartment`` score table
(:class:`raven_toolbox.localization.scores.LocalizationScores`) from any predictor or database.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

import cobra

from raven_toolbox.manipulation.compartments import (
    MERGED_BASE_ID_NOTE,
    _copy_metabolite,
    _copy_reaction,
)
from raven_toolbox.utils.parse import base_id

__all__ = ["AssignmentProposal", "GrowthCondition", "apply_assignment"]


# --------------------------------------------------------------------------- helpers
def _base_met(m: cobra.Metabolite) -> str:
    """The default compartment-agnostic key of a metabolite.

    The base id that :func:`~raven_toolbox.manipulation.merge_compartments` stored in
    ``notes["merged_base_id"]``, if there is one; otherwise the id without the trailing
    ``_<compartment>`` suffix of the metabolite's own compartment.
    """
    stored = (m.notes or {}).get(MERGED_BASE_ID_NOTE)
    if isinstance(stored, str) and stored:
        return stored
    return base_id(m)


def _check_unique_keys(metabolites: Iterable[cobra.Metabolite],
                       base: Callable[[cobra.Metabolite], str]) -> None:
    """Raise :class:`ValueError` when two metabolites in one compartment have the same key, which
    would make them one species."""
    seen: dict[tuple[str, str], str] = {}
    clashes: list[str] = []
    for m in metabolites:
        key = (base(m), m.compartment)
        if key in seen and seen[key] != m.id:
            clashes.append(f"{seen[key]} and {m.id} (key {key[0]!r} in {key[1]!r})")
        else:
            seen.setdefault(key, m.id)
    if clashes:
        raise ValueError("metabolites with the same key in one compartment: "
                         + "; ".join(clashes[:5])
                         + "; pass a base_metabolite that tells them apart")


class _Species:
    """The metabolites of a model by compartment-agnostic key and compartment.

    Raises :class:`ValueError` when two metabolites in one compartment have the same key.
    """

    def __init__(self, model: cobra.Model, base: Callable[[cobra.Metabolite], str]):
        _check_unique_keys(model.metabolites, base)
        self.model, self.base = model, base
        self._by_key = {(base(m), m.compartment): m for m in model.metabolites}

    def find(self, key: str, compartment: str) -> cobra.Metabolite | None:
        """The metabolite with ``key`` in ``compartment``, or ``None``."""
        return self._by_key.get((key, compartment))

    def any_copy(self, key: str) -> cobra.Metabolite | None:
        """A metabolite with ``key`` in any compartment, or ``None``."""
        return next((m for (k, _c), m in self._by_key.items() if k == key), None)

    def in_compartment(self, template: cobra.Metabolite, compartment: str) -> cobra.Metabolite:
        """The metabolite with the key of ``template`` in ``compartment``. When the model has none, a
        copy of ``template`` with the id ``<base id>_<compartment>`` is added."""
        key = (self.base(template), compartment)
        met = self._by_key.get(key)
        if met is None:
            new_id = f"{_base_met(template)}_{compartment}"
            if new_id in self.model.metabolites:  # the id belongs to another species
                new_id = f"{template.id}__{compartment}"
            met = _copy_metabolite(template, new_id, compartment)
            self.model.add_metabolites([met])
            self._by_key[key] = met
        return met


def _transport_id(key: str, compartment: str) -> str:
    """Id of the transport of a species between the hub and ``compartment``."""
    return re.sub(r"\s+", "_", f"tr_{key}_{compartment}")


def _rxn_compartment(rxn: cobra.Reaction) -> str | None:
    """The compartment of a reaction with all metabolites in one, else ``None`` (a transport)."""
    comps = {m.compartment for m in rxn.metabolites if m.compartment}
    return next(iter(comps)) if len(comps) == 1 else None


@dataclass(frozen=True)
class GrowthCondition:
    """An extra medium that the placement must also support, checked when certifying functionality.

    :func:`assign_compartments` materialises the placement and confirms that it reaches
    ``min_growth`` by an FBA on the primary medium and on each ``GrowthCondition`` medium.
    A transport or placement therefore has to serve every condition that needs it, which
    keeps alternative-carbon-source pathways (respiration, β-oxidation, the glyoxylate cycle, ...)
    connected to the rest of the network.

    Parameters
    ----------
    name:
        Short label for the condition, used in the per-condition growth report. Unique per
        condition.
    medium:
        ``exchange_reaction_id -> max uptake (>= 0)``. Exchanges not listed are closed for uptake,
        so ``medium`` fully specifies the environment (carbon source and supplements).
    min_growth:
        Biomass floor this condition must reach on the materialised model.
    """

    name: str
    medium: Mapping[str, float]
    min_growth: float


@dataclass
class AssignmentProposal:
    """Outcome of :func:`assign_compartments`.

    Attributes
    ----------
    placements:
        ``reaction_id -> [compartments]`` the reaction is assigned to (one or more).
    gene_compartments:
        ``gene_id -> [compartments]``.
    added_transports:
        ``(base_metabolite_id, compartment)`` pairs that need a transport between the compartment
        and ``default_compartment``.
    added_reactions:
        ids of gap-fill reactions taken from the ``universal`` model to make the
        compartmentalised network functional.
    unplaced_reactions:
        relocate-set reactions that have genes, none of which has a score (the placement master
        places them without gene evidence).
    objective:
        objective value of the placement. ``assign_compartments`` leaves it at the default ``0.0``.
    min_growth:
        the growth floor enforced.
    status:
        solver status (``"optimal"``, ``"infeasible"``, ...), ``"certified"`` or ``"uncertified"``.
        The last two state whether an FBA on the materialised model confirmed the functionality of
        the placement.
    certified:
        ``True`` if and only if ``apply_assignment`` followed by FBA reaches the growth floor on
        every medium.
    growths:
        set by :func:`assign_compartments`: the materialised biomass flux per medium
        (``"__primary__"`` and each :class:`GrowthCondition` name), which shows how far
        an uncertified placement fell short.
    """

    placements: dict[str, list[str]] = field(default_factory=dict)
    gene_compartments: dict[str, list[str]] = field(default_factory=dict)
    added_transports: list[tuple[str, str]] = field(default_factory=list)
    added_reactions: list[str] = field(default_factory=list)
    unplaced_reactions: list[str] = field(default_factory=list)
    objective: float = 0.0
    min_growth: float = 0.0
    status: str = "not_solved"
    certified: bool = False
    growths: dict[str, float] = field(default_factory=dict)


def apply_assignment(
    model: cobra.Model, proposal: AssignmentProposal, *, default_compartment: str = "c",
    base_metabolite: Callable[[cobra.Metabolite], str] | None = None,
    universal: cobra.Model | None = None,
) -> cobra.Model:
    """Build the compartmentalised model from a proposal (deep copy; the original is unchanged).

    The same ``base_metabolite`` and ``universal`` as in :func:`assign_compartments` give the same
    compartment-agnostic keying (existing per-compartment metabolites are reused and not duplicated)
    and add the chosen gap-fill reactions. A metabolite that a compartment lacks is a copy with the id
    ``<base id>_<compartment>``, and a transport has the id ``tr_<key>_<compartment>``; a transport
    whose id is in the model is not added again. Raises :class:`ValueError` when two metabolites in
    one compartment of ``model`` have the same key.

    Parameters
    ----------
    model : cobra.Model
        The model the proposal was computed for. It is copied; the original is unchanged.
    proposal : AssignmentProposal
        Placements, added transports and added gap-fill reactions to apply.
    default_compartment : str
        Hub compartment of the star-topology transports in ``proposal.added_transports``
        (default ``"c"``).
    base_metabolite : callable or None
        Maps a metabolite to its compartment-agnostic key. The default key is the base id that
        :func:`~raven_toolbox.manipulation.merge_compartments` stored on a merged metabolite,
        otherwise the id without the suffix of the metabolite's own compartment.
    universal : cobra.Model or None
        Reaction database that contains the ids in ``proposal.added_reactions``. When ``None``,
        no gap-fill reactions are added.
    """
    out = model.copy()
    species = _Species(out, base_metabolite if base_metabolite is not None else _base_met)

    for rid, comps in proposal.placements.items():
        if not comps:
            continue
        rxn = out.reactions.get_by_id(rid)
        _move_reaction(rxn, comps[0], species)
        for extra in comps[1:]:
            _duplicate_reaction(rxn, extra, species)
    for b, c in proposal.added_transports:
        _add_transport(b, c, default_compartment, species)
    if universal is not None:
        _add_universal_reactions(
            [universal.reactions.get_by_id(rid) for rid in proposal.added_reactions], species)
    return out


def _add_universal_reactions(reactions: Iterable[cobra.Reaction],
                             species: _Species) -> list[cobra.Reaction]:
    """Add copies of ``reactions`` that are not in the model and return them.

    Each metabolite is the one with the same key and compartment in the model, whatever its id.
    """
    new = [_copy_reaction(r, r.id, {species.in_compartment(m, m.compartment): coeff
                                    for m, coeff in r.metabolites.items()})
           for r in reactions if r.id not in species.model.reactions]
    species.model.add_reactions(new)  # one batch: single adds are slow at scale
    return new


def _move_reaction(rxn: cobra.Reaction, compartment: str, species: _Species) -> None:
    """Replace the metabolites of ``rxn`` with those of the same species in ``compartment``."""
    old = dict(rxn.metabolites)
    if all(m.compartment == compartment for m in old):
        return
    rxn.subtract_metabolites(old)
    rxn.add_metabolites({species.in_compartment(m, compartment): coeff for m, coeff in old.items()})


def _duplicate_reaction(rxn: cobra.Reaction, compartment: str, species: _Species) -> None:
    """Add a copy of ``rxn`` in ``compartment`` with the id ``<rxn id>_<compartment>``, unless the
    model has a reaction with that id."""
    new_id = f"{rxn.id}_{compartment}"
    if new_id not in species.model.reactions:
        species.model.add_reactions([_copy_reaction(
            rxn, new_id, {species.in_compartment(m, compartment): coeff
                          for m, coeff in rxn.metabolites.items()})])


def _add_transport(key: str, compartment: str, hub: str,
                   species: _Species) -> cobra.Reaction | None:
    """Add a reversible diffusion of a species between ``hub`` and ``compartment``.

    The species gets a metabolite in either compartment when it has none, also in ``hub``: a species
    that is only in two other compartments is transported through ``hub``. Returns ``None`` when the
    model has no species with ``key``, or has a reaction with the id of the transport.
    """
    template = species.find(key, hub) or species.any_copy(key)
    tr_id = _transport_id(key, compartment)
    if template is None or compartment == hub or tr_id in species.model.reactions:
        return None
    source = species.in_compartment(template, hub)
    tr = cobra.Reaction(tr_id, name=f"transport {source.name} ({hub}<->{compartment})",
                        lower_bound=-1000, upper_bound=1000)
    tr.add_metabolites({source: -1.0, species.in_compartment(template, compartment): 1.0})
    species.model.add_reactions([tr])
    return tr
