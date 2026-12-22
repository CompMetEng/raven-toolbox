"""Compartment manipulation: merge all compartments, or copy reactions to a new compartment.

The functions port RAVEN's ``mergeCompartments`` and ``copyToComps``. Both work independently of
:func:`raven_toolbox.localization.predict_localization`. ``merge_compartments`` flattens a
multi-compartment model for a simplified analysis (for example checking whether the network can make
a metabolite when no compartment topology is involved); ``copy_to_compartment`` creates the
compartment copy needed to construct dual-localised pathways. cobra has no equivalents.
"""
from __future__ import annotations

import copy
import warnings
from collections import Counter
from collections.abc import Callable, Iterable

import cobra

from raven_toolbox.manipulation.simplify import contract_model
from raven_toolbox.utils.gpr import copy_gene, set_gene_rule
from raven_toolbox.utils.parse import base_id, name_compartment_index, species_name

# Compartments produced by merge_compartments (RAVEN uses 's' for "system").
_MERGED_COMPARTMENT = "s"

#: Key in ``Metabolite.notes`` where :func:`merge_compartments` stores the base id of a merged
#: metabolite, read by the default metabolite key of :mod:`raven_toolbox.localization`.
MERGED_BASE_ID_NOTE = "merged_base_id"


def merge_compartments(
    model: cobra.Model,
    *,
    merged_id: str = _MERGED_COMPARTMENT,
    merged_name: str = "system",
    base_metabolite: Callable[[cobra.Metabolite], str] | None = None,
    drop_single_metabolite_reactions: bool = False,
    deduplicate_reactions: bool = True,
) -> tuple[cobra.Model, list[str], list[str]]:
    """Merge every metabolite of ``model`` into one ``merged_id`` compartment.

    Returns ``(merged_model, deleted_single_met_reactions, deduplicated_reactions)``. The input
    model is not modified. Use cases:

    * Check whether the network can produce or consume a metabolite at all, without
      compartment topology.
    * Simplify a model for visualisation or for an analysis that ignores compartments.
    * Prepare a localisation from scratch (call :func:`merge_compartments`, then
      :func:`raven_toolbox.localization.predict_localization` or
      :func:`raven_toolbox.localization.assign_compartments` with the full reaction list).

    Metabolites that share a key become one metabolite in the merged compartment, and their
    stoichiometric contributions are summed per reaction. A reaction whose metabolites all cancel
    (``A[c] → A[m]`` becomes ``A → A``) is always deleted, and metabolites without a reaction are
    left out, as in RAVEN. The objective is carried over to the returned model.
    ``deleted_single_met_reactions`` lists the reactions whose metabolites all cancelled and, with ``drop_single_metabolite_reactions=True``, those reduced to
    one metabolite. RAVEN's ``deletedRxns`` lists only the latter, so it is empty with
    ``deleteRxnsWithOneMet`` off.

    Each merged metabolite stores its base id in ``notes["merged_base_id"]``
    (:data:`MERGED_BASE_ID_NOTE`): the id of the kept copy without the suffix of the compartment it
    came from (``ACCOA`` for ``ACCOA_c``). The default metabolite key of
    :func:`~raven_toolbox.localization.assign_compartments`,
    :func:`~raven_toolbox.localization.apply_assignment`,
    :func:`~raven_toolbox.localization.relocate_reactions` and
    :func:`~raven_toolbox.localization.curation_priority` reads it, so the merged ``ACCOA_c`` in
    compartment ``s`` and ``ACCOA_m`` of a universal model are the same species there. When two merged
    metabolites would get the same base id (a ``base_metabolite`` that keeps ``X_c`` and ``X_m``
    apart), both store their own id, so they remain distinct species. The note is kept by
    ``model.copy()``, cobra's JSON and SBML files and :func:`~raven_toolbox.io.write_yaml_model`
    with :func:`~raven_toolbox.io.read_yaml_model`. RAVEN's ``readYAMLmodel`` shows it in
    ``metNotes``, for example ``merged_base_id: ACCOA note: free text note`` for a metabolite
    that also has the free-text note ``free text note``; no RAVEN function uses it. A round trip
    through RAVEN YAML (``readYAMLmodel`` and ``writeYAMLmodel``) or through a .mat file does not
    preserve the note: RAVEN joins the key and the free text into one string, which
    :func:`~raven_toolbox.io.read_yaml_model` reads back as the free-text note, and
    :func:`~raven_toolbox.io.write_matlab_model` and :func:`~raven_toolbox.io.read_matlab_model`
    carry only the free-text note. The localisation functions then key the metabolite by its id
    without the suffix of its own compartment, so a merged ``ACCOA_c`` in compartment ``s`` gets the key
    ``ACCOA_c``, and no error is raised.

    Parameters
    ----------
    model : cobra.Model
        Model to merge. It is copied and not modified.
    merged_id : str
        Identifier of the merged compartment. The default is ``"s"`` (RAVEN's "system").
    merged_name : str
        Name of the merged compartment, stored in ``compartments``. The default is
        ``"system"``.
    base_metabolite : Callable[[cobra.Metabolite], str] or None
        Maps a metabolite to the compartment-independent key that decides which
        metabolites are the same species (two compartment copies with one key become one
        metabolite). The default ``None`` uses the metabolite name, as RAVEN's
        ``mergeCompartments`` does; for a metabolite without a name it is the id without a trailing
        ``_<compartment>`` suffix (``glc__D_c`` and ``glc__D_e`` both give ``glc__D``).
        :func:`~raven_toolbox.localization.assign_compartments` has its own default key, based on
        the ids; a model that uses a different id per compartment for the same species, for
        example the ``s_####`` ids of yeast-GEM, needs ``base_metabolite=lambda m: m.name``
        there. The key decides the grouping
        only. The merged metabolite keeps the id, name, formula, charge, annotation and notes of
        one of its copies and never gets an id built from the key. The copy is the one already in
        ``merged_id`` if there is one, otherwise the copy whose id sorts first (``ACCOA_c``
        before ``ACCOA_m``); among several copies in ``merged_id``, the one whose id sorts
        first. RAVEN's ``mergeCompartments`` applies the same rule. The id can therefore name a
        compartment that no longer exists. A name-based key such as
        ``"1-acyl-sn-glycerol 3-phosphate (16:0)"`` merges the copies, and the merged id is
        still the id of one of them, so the characters of the key do not enter the id.
    drop_single_metabolite_reactions : bool
        With ``True`` (RAVEN's ``deleteRxnsWithOneMet``; default ``False`` in both) a reaction
        that the merge reduces to one metabolite is deleted. A reaction with a single metabolite
        before the merge is an exchange (``=> glucose``) and is always kept, as in RAVEN,
        because dropping these reactions would remove the medium and the biomass reaction of
        the model.
    deduplicate_reactions : bool
        With ``True`` (the default), reactions that are identical after the merge (same
        stoichiometry and same reversibility) are merged into the first one with
        :func:`~raven_toolbox.manipulation.contract_model`, as in RAVEN: it gets the widest bounds,
        the largest objective coefficient and the isozymes of all of them. The others are listed
        in ``deduplicated_reactions``.
    """
    key = base_metabolite if base_metabolite is not None else species_name

    # 1. Metabolites with the same key become one.
    groups: dict[str, list[cobra.Metabolite]] = {}
    for m in model.metabolites:
        groups.setdefault(key(m), []).append(m)

    # 2. Each merged metabolite is a copy of one member, chosen as the docstring states. Groups are
    #    disjoint and model ids are unique, so the chosen ids are unique too.
    protos = {}
    for base, mets in groups.items():
        in_target = [m for m in mets if m.compartment == merged_id]
        protos[base] = min(in_target or mets, key=lambda m: m.id)
    base_id_count = Counter(base_id(proto) for proto in protos.values())
    canonical: dict[cobra.Metabolite, cobra.Metabolite] = {}
    for base, proto in protos.items():
        new_met = _copy_metabolite(proto, proto.id, merged_id)
        stored = base_id(proto)
        new_met.notes[MERGED_BASE_ID_NOTE] = stored if base_id_count[stored] == 1 else proto.id
        new_met._bound = proto._bound
        canonical.update(dict.fromkeys(groups[base], new_met))

    # 3. Rewrite the reactions in a new model, summing the coefficients of merged metabolites.
    merged = cobra.Model(model.id or "merged")
    merged.solver = model.problem  # else cobra's global default, not the model's
    merged.compartments = {merged_id: merged_name}
    for gene in model.genes:
        copy_gene(gene, merged)
    deleted_single: list[str] = []
    objective: dict[cobra.Reaction, float] = {}
    keep_reactions: list[cobra.Reaction] = []
    for r in model.reactions:
        summed: dict[cobra.Metabolite, float] = {}
        for m, coeff in r.metabolites.items():
            summed[canonical[m]] = summed.get(canonical[m], 0.0) + coeff
        stoich = {m: c for m, c in summed.items() if c != 0.0}
        # Only reactions that *became* trivial through merging are dropped. One
        # that already had a single metabolite is an exchange/boundary reaction
        # (``=> glucose``), and deleting those silently strips the model of its
        # medium and its biomass reaction. RAVEN reserves them the same way.
        was_single = len(r.metabolites) <= 1
        if not stoich or (drop_single_metabolite_reactions and len(stoich) == 1 and not was_single):
            deleted_single.append(r.id)
            continue
        new_r = _copy_reaction(r, r.id, stoich)
        keep_reactions.append(new_r)
        if r.objective_coefficient:
            objective[new_r] = r.objective_coefficient
    used = {m for r in keep_reactions for m in r.metabolites}
    merged.add_metabolites([m for m in dict.fromkeys(canonical.values()) if m in used])
    merged.add_reactions(keep_reactions)

    if objective:
        merged.objective = objective
        merged.objective_direction = model.objective_direction
    elif any(r.objective_coefficient for r in model.reactions):
        warnings.warn(
            "merge_compartments: every reaction carrying an objective coefficient was "
            "removed by the merge; the returned model has no objective.",
            stacklevel=2,
        )
    deduplicated = contract_model(merged) if deduplicate_reactions else []
    return merged, deleted_single, deduplicated


def copy_to_compartment(
    model: cobra.Model,
    reactions: Iterable[str],
    target_compartment: str,
    *,
    target_compartment_name: str | None = None,
    delete_original: bool = False,
    id_suffix: str | None = None,
) -> tuple[cobra.Model, list[str], list[str]]:
    """Copy a set of reactions into ``target_compartment`` (RAVEN's ``copyToComps``).

    Returns ``(model_copy, new_reaction_ids, new_metabolite_ids)``. The input model is not modified.
    Use cases:

    * Build a dual-localised pathway (for example duplicate glycolysis into a peroxisome).
    * Copy a curated subsystem into an additional compartment as a draft to refine.
    * Prepare the input for a flux comparison between alternative compartmentalisations.

    Each copied reaction gets the id ``"<orig_id>_<id_suffix>"``. Each metabolite of the reaction
    maps to its copy in ``target_compartment``: the metabolite with the same name there, as in RAVEN,
    or the one with the id ``"<base id>_<id_suffix>"``, which is created when neither exists;
    a metabolite that is already in ``target_compartment`` is used unchanged. A reaction whose copy
    id is already in the model is skipped. A reaction whose metabolites all cancel in
    ``target_compartment`` (the transport ``A[c] -> A[p]`` copied to ``p``) is not copied, and its
    original stays in the model, with a warning. With ``delete_original=True`` the original reactions
    are moved; their metabolites remain in the model.

    Parameters
    ----------
    model : cobra.Model
        Model to copy reactions in. It is copied and not modified.
    reactions : Iterable[str]
        Identifiers of the reactions to copy. An identifier that is not in the model raises
        ``ValueError``.
    target_compartment : str
        Identifier of the compartment the copies are placed in. It is added to the model's
        compartments when missing.
    target_compartment_name : str or None
        Name stored for ``target_compartment`` when it is added. The default ``None`` uses the
        identifier as the name. The value is ignored when the compartment already exists.
    delete_original : bool
        With ``True``, the original reactions are removed after copying. The default is
        ``False``.
    id_suffix : str or None
        Suffix of the copied reaction and metabolite ids. The default ``None`` uses
        ``target_compartment``.
    """
    out = model.copy()
    suffix = id_suffix if id_suffix is not None else target_compartment
    known = {**out.compartments, **out._compartments}  # also compartments without metabolites
    if target_compartment not in known:
        out.compartments = {target_compartment: target_compartment_name or target_compartment}

    by_name = name_compartment_index(out)
    new_mets: dict[str, cobra.Metabolite] = {}
    new_reactions: dict[str, cobra.Reaction] = {}
    to_delete: list[str] = []
    cancelled: list[str] = []
    for rid in list(reactions):
        if rid not in out.reactions:
            raise ValueError(f"reaction {rid!r} not in model")
        src = out.reactions.get_by_id(rid)
        new_id = f"{rid}_{suffix}"
        if new_id in out.reactions or new_id in new_reactions:
            continue  # already copied; idempotent
        new_stoich: dict[cobra.Metabolite, float] = {}
        for m, coeff in src.metabolites.items():
            target = _met_in_compartment(out, m, target_compartment, suffix, by_name, new_mets)
            new_stoich[target] = new_stoich.get(target, 0.0) + coeff
        new_stoich = {m: c for m, c in new_stoich.items() if c != 0.0}
        if not new_stoich and src.metabolites:
            cancelled.append(rid)
            continue
        new_reactions[new_id] = _copy_reaction(src, new_id, new_stoich)
        if delete_original:
            to_delete.append(src.id)

    if cancelled:
        warnings.warn(
            f"These reactions have the same metabolites on both sides in {target_compartment!r} and "
            f"are not copied: {cancelled}.", stacklevel=2)
    used = {m for r in new_reactions.values() for m in r.metabolites}
    new_mets = {mid: m for mid, m in new_mets.items() if m in used}
    out.add_metabolites(list(new_mets.values()))
    out.add_reactions(list(new_reactions.values()))  # one batch: single adds are slow at scale
    if to_delete:
        out.remove_reactions(to_delete, remove_orphans=False)
    return out, list(new_reactions), list(new_mets)


# ----------------------------------------------------------------- helpers

def _copy_reaction(
    src: cobra.Reaction, new_id: str, stoichiometry: dict[cobra.Metabolite, float]
) -> cobra.Reaction:
    """A copy of ``src`` with another id and stoichiometry, in no model."""
    new = cobra.Reaction(new_id, name=src.name, lower_bound=src.lower_bound,
                         upper_bound=src.upper_bound)
    new.add_metabolites(stoichiometry)
    set_gene_rule(new, src.gpr)
    new.subsystem = src.subsystem
    new.annotation = copy.deepcopy(src.annotation)
    new.notes = copy.deepcopy(src.notes)
    return new


def _copy_metabolite(src: cobra.Metabolite, new_id: str, compartment: str) -> cobra.Metabolite:
    """A copy of ``src`` with another id and compartment, in no model."""
    new = cobra.Metabolite(new_id, name=src.name, compartment=compartment, formula=src.formula,
                           charge=src.charge)
    new.annotation = copy.deepcopy(src.annotation)
    new.notes = copy.deepcopy(src.notes)
    return new


def _met_in_compartment(
    model: cobra.Model, source: cobra.Metabolite, compartment: str, suffix: str,
    by_name: dict[tuple[str, str | None], cobra.Metabolite],
    new_mets: dict[str, cobra.Metabolite],
) -> cobra.Metabolite:
    """The copy of ``source`` in ``compartment``: the metabolite with the same name there, else the
    one with the id ``<base>_<suffix>``, else a new one, which is added to ``new_mets``."""
    if source.compartment == compartment:
        return source
    if source.name and (source.name, compartment) in by_name:
        return by_name[source.name, compartment]
    new_id = f"{base_id(source)}_{suffix}"
    if new_id in model.metabolites:
        return model.metabolites.get_by_id(new_id)
    if new_id not in new_mets:
        new_mets[new_id] = _copy_metabolite(source, new_id, compartment)
    return new_mets[new_id]
