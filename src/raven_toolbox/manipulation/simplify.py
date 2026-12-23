"""Reduce a model by removing or merging reactions that cannot carry flux.

Individual reduction modes (each acts in place):

* ``remove_zero_interval_reactions``: removes reactions locked at zero flux (``lb == ub == 0``);
  RAVEN ``simplifyModel`` ``deleteZeroInterval``.
* ``remove_dead_end_reactions``: removes reactions that touch a topological dead-end metabolite
  (one that, given the reaction directions, can only be produced or only be consumed, or
  participates in a single reaction); RAVEN ``deleteInaccessible``. Repeats until no dead end
  remains and removes orphaned metabolites.
* ``remove_no_flux_reactions``: removes reactions that cannot carry flux under the bounds of the
  model, found by FVA (minimum and maximum flux both zero); RAVEN ``deleteMinMax``. It also
  removes blocked reactions that are not topological dead ends.
* ``contract_model``: removes all but one of each set of reactions with identical
  stoichiometry and reversibility (bounds merged to the widest); RAVEN ``contractModel`` and
  the ``deleteDuplicates`` mode of ``simplifyModel``
  (detection only: ``find_duplicate_reactions``).
* ``constrain_reversible_reactions``: does not remove reactions; it tightens bounds and makes
  reversible reactions that can only carry flux in one direction irreversible (by FVA); RAVEN
  ``constrainReversible``.
* ``group_linear_reactions``: merges chains of single-producer, single-consumer reactions into
  one reaction and drops the gene rules; RAVEN ``mergeLinear``.

``simplify_model`` combines these modes through the boolean-flag interface of RAVEN's
``simplifyModel`` and applies the selected modes in the order of RAVEN.
``remove_dead_end_reactions`` uses reaction directions only; ``remove_no_flux_reactions`` uses FVA
and also removes flux-blocked reactions that the first function does not.
"""
from __future__ import annotations

import ast
import math
import re
import warnings
from collections.abc import Iterable

import cobra
from cobra.flux_analysis import find_blocked_reactions, flux_variability_analysis

from raven_toolbox.manipulation.irreversible import convert_to_irreversible
from raven_toolbox.utils.solver import replace_infinite_bounds, set_raven_tolerance
from raven_toolbox.utils.sort import reverse_reaction, reversible_orientation

_EXP_SUFFIX = re.compile(r"_EXP_\d+$")


def _prune_orphan_metabolites(model: cobra.Model) -> list[str]:
    orphans = [m for m in model.metabolites if not m.reactions]
    if orphans:
        model.remove_metabolites(orphans)
    return [m.id for m in orphans]


def _can_produce_and_consume(met) -> tuple[bool, bool]:
    """Whether the network can both produce and consume ``met``, by direction alone.

    The check is topological, as RAVEN ``deleteInaccessible``: the reverse direction of a
    reaction counts when ``lower_bound < 0``, and its forward direction counts unless the
    reaction only runs backwards (``lower_bound < 0`` and ``upper_bound <= 0``). The check does
    not test whether a reaction can carry flux; that test is ``remove_no_flux_reactions``
    (RAVEN ``deleteMinMax``, by FVA). A reaction locked at zero flux (``lb == ub == 0``) counts
    as if it were open forwards, as in RAVEN.
    """
    produce = consume = False
    for rxn in met.reactions:
        coef = rxn.get_coefficient(met)
        backward = rxn.lower_bound < 0
        forward = not (backward and rxn.upper_bound <= 0)
        if coef > 0:
            produce |= forward
            consume |= backward
        elif coef < 0:
            consume |= forward
            produce |= backward
    return produce, consume


def remove_dead_end_reactions(
    model: cobra.Model, *, reserved: Iterable[str] | None = None
) -> tuple[list[str], list[str]]:
    """Iteratively remove dead-end reactions and metabolites.

    A metabolite is a dead end if it participates in only one reaction, or if (given the
    reaction directions) it can only be produced or only be consumed. Such a metabolite cannot
    carry steady-state flux, so the reactions that contain it are removed. The removal repeats
    until no dead end remains. A reserved reaction is kept even if it contains a dead-end
    metabolite.

    Returns ``(removed_reaction_ids, removed_metabolite_ids)``.

    Parameters
    ----------
    model : cobra.Model
        Model modified in place.
    reserved : Iterable[str] or None
        Reaction ids that are never removed. The default ``None`` reserves none.
    """
    reserved = set(reserved or [])
    removed_rxns: list[str] = []
    removed_mets: list[str] = []

    def is_dead(m: cobra.Metabolite) -> bool:
        return len(m.reactions) <= 1 or not all(_can_produce_and_consume(m))

    removed_mets += _prune_orphan_metabolites(model)
    # Worklist of metabolites to (re)examine. Only a metabolite touched by a
    # reaction removed in the previous pass can have newly become a dead end, so
    # re-checking every metabolite each pass is unnecessary once the first pass
    # has run.
    pending: set[cobra.Metabolite] = set(model.metabolites)
    while pending:
        dead = [m for m in pending if m in model.metabolites and is_dead(m)]
        if not dead:
            break
        rxns = {r for m in dead for r in m.reactions}
        to_delete = [r for r in rxns if r.id not in reserved]
        if not to_delete:
            break
        touched = {m for r in to_delete for m in r.metabolites}
        removed_rxns += [r.id for r in to_delete]
        model.remove_reactions(to_delete)
        removed_mets += _prune_orphan_metabolites(model)
        pending = {m for m in touched if m in model.metabolites}
    return removed_rxns, removed_mets


def remove_zero_interval_reactions(
    model: cobra.Model, *, reserved: Iterable[str] | None = None
) -> list[str]:
    """Remove reactions locked at zero flux (``lb == ub == 0``), pruning orphans.

    This is the ``deleteZeroInterval`` mode of RAVEN ``simplifyModel``. Such reactions cannot
    carry flux. Every metabolite left without a reaction is removed, including metabolites that
    had no reaction before. Genes are kept, as in RAVEN ``removeReactions`` with its defaults.
    The model is modified in place; the function returns the removed reaction ids.

    Parameters
    ----------
    model : cobra.Model
        Model modified in place.
    reserved : Iterable[str] or None
        Reaction ids that are never removed. The default ``None`` reserves none.
    """
    reserved = set(reserved or [])
    zero = [
        r for r in model.reactions
        if r.lower_bound == 0 and r.upper_bound == 0 and r.id not in reserved
    ]
    if zero:
        model.remove_reactions(zero, remove_orphans=False)
    _prune_orphan_metabolites(model)
    return [r.id for r in zero]


def remove_no_flux_reactions(
    model: cobra.Model,
    *,
    open_exchanges: bool = False,
    reserved: Iterable[str] | None = None,
) -> list[str]:
    """Remove reactions that cannot carry flux under the tested bounds (RAVEN ``deleteMinMax``).

    Runs FVA and removes every reaction whose minimum and maximum flux are both zero.
    A reaction that is blocked under the tested bounds stays blocked under any tighter bounds,
    so removing it before task discovery or the merge holds as long as no later step relaxes a
    sink, demand or internal bound. Every metabolite left without a
    reaction is removed; genes are kept, as in RAVEN ``removeReactions`` with its
    defaults. The model is modified in place; the function returns the removed reaction ids.

    For the test, the bounds in the directions that a reaction can run are multiplied by 1000, up
    to the largest finite bound of the model (at least 1000), as in RAVEN. A trace flux, such as
    that of a vitamin in the medium, is then above the cutoff of 1e-6 (or the tolerance of the
    model, when that is larger). The bound of a forced flux that is nearest to zero is not changed,
    and the model keeps its bounds. A reaction that only a forced flux elsewhere prevents from
    carrying flux can be kept, as in RAVEN.

    Parameters
    ----------
    model : cobra.Model
        Model modified in place.
    open_exchanges : bool
        With ``False`` (the default) an exchange reaction can run only in the directions that its
        bounds allow, as in RAVEN's ``deleteMinMax``. With ``True`` the reactions in ``model.exchanges`` are first
        opened to at least ``(-1000, 1000)``, so a reaction that is blocked only by the medium
        is kept; sink and demand reactions and all internal bounds keep their current values.
    reserved : Iterable[str] or None
        Reaction ids that are never removed. The default ``None`` reserves none.
    """
    reserved = set(reserved or [])
    with model:
        _widen_bounds(model)
        blocked = [
            rid for rid in find_blocked_reactions(model, open_exchanges=open_exchanges,
                                                  zero_cutoff=max(1e-6, model.tolerance))
            if rid not in reserved
        ]
    if blocked:
        model.remove_reactions(blocked, remove_orphans=False)
    _prune_orphan_metabolites(model)
    return blocked


def _widen_bounds(model: cobra.Model) -> None:
    """Multiply the bounds away from zero by 1000, up to the largest finite bound."""
    widest = max([1000.0, *(abs(b) for r in model.reactions for b in r.bounds if math.isfinite(b))])
    for rxn in model.reactions:
        lower, upper = rxn.bounds
        bounds = (max(lower * 1000, -widest) if lower < 0 else lower,
                  min(upper * 1000, widest) if upper > 0 else upper)
        if bounds != (lower, upper):
            rxn.bounds = bounds


def _signature(rxn, met_index: dict[str, int], dist_reverse: bool = True):
    """Stoichiometry (reversible reactions written in the ``sort_model`` direction) and, with
    ``dist_reverse``, reversibility, as RAVEN ``contractModel`` compares reactions."""
    sign = reversible_orientation(rxn, met_index)
    mets = frozenset((m.id, sign * c) for m, c in rxn.metabolites.items())
    return (mets, rxn.reversibility) if dist_reverse else (mets,)


def _stoich_signature(rxn, *, ignore_direction: bool) -> frozenset:
    """Signature considering stoichiometry only (used by find_duplicate_reactions).

    When ``ignore_direction`` is True, ``A → B`` and ``B → A`` (the same
    reaction with all coefficients negated) share a signature. The
    lexicographically smaller of the two orientations is used, so the signature
    does not depend on the direction.
    """
    forward = frozenset((m.id, c) for m, c in rxn.metabolites.items())
    if not ignore_direction:
        return forward
    backward = frozenset((m.id, -c) for m, c in rxn.metabolites.items())
    return min(forward, backward, key=lambda s: sorted(s))


def find_duplicate_reactions(
    model: cobra.Model,
    *,
    ignore_direction: bool = True,
) -> list[list[cobra.Reaction]]:
    """Return groups of reactions that share identical stoichiometry.

    This is the detection-only counterpart to :func:`contract_model`.
    Only the stoichiometry is compared; bounds, objective coefficients, GPRs and annotations
    are ignored, as in yeast-GEM ``findDuplicatedRxns``. The groups are reactions that could
    be merged.

    Parameters
    ----------
    model : cobra.Model
        Model searched. It is not modified.
    ignore_direction
        When True (default), ``A → B`` and ``B → A`` are treated as
        duplicates (the convention of yeast-GEM). If False, identical
        orientation is required.

    Returns
    -------
    A list of duplicate groups. Each group is a list of
    at least 2 reactions with the same stoichiometry. Reactions that have
    no duplicate are omitted.
    """
    groups: dict[frozenset, list[cobra.Reaction]] = {}
    for rxn in model.reactions:
        sig = _stoich_signature(rxn, ignore_direction=ignore_direction)
        groups.setdefault(sig, []).append(rxn)
    return [g for g in groups.values() if len(g) >= 2]


def contract_model(
    model: cobra.Model,
    *,
    dist_reverse: bool = True,
    restrict_to_metabolites: Iterable[cobra.Metabolite] | None = None,
) -> list[str]:
    """Contract a model by merging identical reactions (RAVEN ``contractModel``).

    Reactions are duplicates when they have identical stoichiometry and, with ``dist_reverse``,
    the same reversibility, as in RAVEN ``contractModel``: reversible reactions are compared in the
    direction ``sort_model(sort_reversible=True)`` gives them, so ``A <=> B`` and ``B <=> A``
    are duplicates. Bounds and objective coefficients may differ; the survivor takes the
    lowest lower bound, the highest upper bound and the highest objective coefficient of its
    group, with a warning where they differ. The values of a reaction written in the opposite
    direction are mirrored first. One reaction of each set is kept; there is no
    reserved-reaction option, as in ``contractModel``. Returns the removed reaction IDs.

    The survivor is the first reaction of the set in ``model.reactions`` order
    (as in RAVEN's ``contractModel``). Its ``gene_reaction_rule`` becomes the
    union of the top-level OR-clauses of every duplicate, sorted and without repeated clauses,
    as in ``contractModel``; an isozyme recorded on another duplicate is therefore kept. The
    EC codes (``annotation["ec-code"]``) are merged in the same way.
    If every reaction in the set has an ``_EXP_<digits>`` suffix
    (the naming of :func:`~raven_toolbox.manipulation.expand.expand_model`), the suffix is removed
    from the id of the survivor, so that ``expand_model`` followed by ``contract_model``
    restores the original reaction id.

    Parameters
    ----------
    model : cobra.Model
        Model modified in place.
    dist_reverse : bool
        ``True`` (default) treats reactions with the same metabolites and a different
        reversibility as different reactions. ``False`` compares the stoichiometry only, so an
        irreversible and a reversible reaction with the same metabolites are duplicates, as with
        ``distReverse=false`` in ``contractModel``.
    restrict_to_metabolites:
        If given, only reactions that contain at least one of these metabolites
        are checked for duplicates; every other reaction is left unchanged even
        if it is a duplicate of another reaction (as the ``mets`` argument of ``contractModel``;
        ``replace_metabolite`` uses it).
    """
    touching = (
        {r for m in restrict_to_metabolites for r in m.reactions}
        if restrict_to_metabolites is not None else None
    )
    met_index = {m.id: i for i, m in enumerate(model.metabolites)}
    groups: dict = {}
    for i, rxn in enumerate(model.reactions):
        key = (_signature(rxn, met_index, dist_reverse)
               if touching is None or rxn in touching else (object(), i))
        groups.setdefault(key, []).append(rxn)

    removed: list[str] = []
    for rxns in groups.values():
        if len(rxns) <= 1:
            continue
        keep = rxns[0]
        to_remove = [r for r in rxns if r is not keep]

        _merge_bounds_and_objective(
            keep, rxns, [reversible_orientation(r, met_index) for r in rxns])
        _merge_gene_reaction_rules(keep, rxns)
        _merge_ec_codes(keep, rxns)
        if all(_EXP_SUFFIX.search(r.id) for r in rxns):
            keep.id = _EXP_SUFFIX.sub("", keep.id)

        removed += [r.id for r in to_remove]
    model.remove_reactions(removed)  # one batch: cobra renumbers the reactions at every removal
    return removed


def _merge_bounds_and_objective(
    keep: cobra.Reaction, group: list[cobra.Reaction], orientations: list[int]
) -> None:
    """Give ``keep`` the widest bounds and the largest objective coefficient of ``group``.

    ``orientations`` has the :func:`reversible_orientation` of each reaction; ``keep`` is the
    first one, and a reaction with another orientation is written in its opposite direction.
    The largest coefficient is the one for maximisation, so the lowest of a minimised objective.
    """
    values = [
        (r.lower_bound, r.upper_bound, r.objective_coefficient) if o == orientations[0]
        else (-r.upper_bound, -r.lower_bound, -r.objective_coefficient)
        for r, o in zip(group, orientations, strict=True)
    ]
    lowers, uppers, objectives = zip(*values, strict=True)
    if len(set(lowers)) > 1:
        warnings.warn(f"Duplicates of reaction {keep.id} have different lower bounds. "
                      "Uses the lowest.", stacklevel=3)
    if len(set(uppers)) > 1:
        warnings.warn(f"Duplicates of reaction {keep.id} have different upper bounds. "
                      "Uses the highest.", stacklevel=3)
    if len(set(objectives)) > 1:
        warnings.warn(f"Duplicates of reaction {keep.id} have different objective coefficients. "
                      "Uses the largest.", stacklevel=3)
    keep.bounds = (min(lowers), max(uppers))
    largest = max if keep.model.objective_direction == "max" else min
    keep.objective_coefficient = largest(objectives)


def _top_level_or_clauses(gpr: cobra.core.gene.GPR) -> list[str]:
    """The top-level OR-clauses of a GPR, as strings, from the syntax tree of cobra.

    A clause that contains "and" is parenthesised when rejoined with " or ". The parentheses
    are not required (the operator precedence of Python already parses "A and B or C" as
    "(A and B) or C"); they follow the form that RAVEN's ``contractModel`` writes.
    """
    body = gpr.body
    if body is None:
        return []
    is_or = isinstance(body, ast.BoolOp) and isinstance(body.op, ast.Or)
    clauses = body.values if is_or else [body]
    out = []
    for clause in clauses:
        text = ast.unparse(clause)
        if isinstance(clause, ast.BoolOp) and isinstance(clause.op, ast.And):
            text = f"({text})"
        out.append(text)
    return out


def _merge_gene_reaction_rules(keep: cobra.Reaction, group: list[cobra.Reaction]) -> None:
    """Set the GPR of ``keep`` to the sorted union of the OR-clauses of ``group``."""
    clauses = {clause for rxn in group for clause in _top_level_or_clauses(rxn.gpr)}
    if clauses:
        keep.gene_reaction_rule = " or ".join(sorted(clauses))


def _merge_ec_codes(keep: cobra.Reaction, group: list[cobra.Reaction]) -> None:
    """Set the EC codes of ``keep`` to the sorted union of the EC codes of ``group``."""
    codes: set[str] = set()
    for rxn in group:
        value = rxn.annotation.get("ec-code") or []
        codes.update([value] if isinstance(value, str) else value)
    if codes:
        keep.annotation["ec-code"] = sorted(codes)


def constrain_reversible_reactions(
    model: cobra.Model, *, eps: float = 1e-7
) -> list[str]:
    """Constrain reversible reactions that can only carry flux in one direction.

    Runs FVA on each reversible reaction. If the minimum is 0 and the maximum is not, the lower bound
    is set to 0. If the maximum is 0 and the minimum is not, the reaction is turned into a forward
    reaction: the stoichiometry and the objective coefficient are negated and the bounds become ``(0,
    -lower_bound)``. A reaction whose flux is forced, so that neither end is 0, is not changed, as in
    RAVEN. Returns the IDs of the changed reactions. An end counts as zero when ``|flux|
    < eps``. The default is 1e-7: in the ranges of Human-GEM the rounding errors are at most
    1.1e-8 with HiGHS and 3e-12 with Gurobi, and no other end is below 1e-3. RAVEN
    ``simplifyModel`` uses 1e-10, which gives the same reactions with Gurobi. The FVA uses -10000
    and 10000 for infinite bounds. Raises ``RuntimeError`` if the FVA fails or returns NaN ranges
    (an infeasible model).

    The FVA runs with the tolerance of RAVEN
    (:data:`~raven_toolbox.utils.solver.RAVEN_TOLERANCE`), and the tolerance of the model is restored
    after it. At the default tolerance of a solver, a reaction with a tiny one-way flux is
    misclassified, which changes its reversibility and how ``group_linear_reactions`` merges it.

    Parameters
    ----------
    model : cobra.Model
        Model modified in place.
    eps : float
        A flux bound counts as zero when its absolute value is below ``eps``. The default is
        1e-7.
    """
    revs = [r for r in model.reactions if r.lower_bound < 0 < r.upper_bound]
    if not revs:
        return []
    tolerance = model.tolerance
    set_raven_tolerance(model)
    # Infeasible models surface as either OptimizationError (Gurobi/HiGHS) or
    # NaN-filled ranges (some optlang backends silently). Catch both and raise
    # a single clear error — an unguarded ``abs(NaN) < eps`` comparison silently
    # evaluates to False, letting bogus "all reactions truly reversible"
    # decisions sneak through.
    try:
        with model:
            replace_infinite_bounds(model)
            fva = flux_variability_analysis(
                model, reaction_list=revs, fraction_of_optimum=0.0
            )
    except Exception as exc:  # noqa: BLE001 - solver-family agnostic
        raise RuntimeError(
            "constrain_reversible_reactions: FVA failed — the model is likely "
            "infeasible at fraction_of_optimum=0. Fix the infeasibility first "
            "(often a missing exchange or an over-constrained essential). "
            f"({exc})"
        ) from exc
    finally:
        model.tolerance = tolerance
    if fva[["minimum", "maximum"]].isna().any().any():
        raise RuntimeError(
            "constrain_reversible_reactions: FVA returned NaN ranges — the "
            "model is infeasible at fraction_of_optimum=0. Fix the infeasibility "
            "first (often a missing exchange or an over-constrained essential)."
        )

    changed: list[str] = []
    for rxn in revs:
        lo = fva.at[rxn.id, "minimum"]
        hi = fva.at[rxn.id, "maximum"]
        min_zero, max_zero = abs(lo) < eps, abs(hi) < eps
        if min_zero == max_zero:  # blocked, or both ends differ from 0
            continue
        if max_zero:  # only reverse flux → flip to a forward reaction
            reverse_reaction(rxn)
        rxn.lower_bound = 0.0
        changed.append(rxn.id)
    return changed


def group_linear_reactions(
    model: cobra.Model, *, reserved: Iterable[str] | None = None
) -> None:
    """Merge linear (single-producer, single-consumer) reaction chains.

    All gene-reaction rules are cleared and all genes are removed from the model, as in RAVEN. The
    model is first made irreversible, then any metabolite that is produced by exactly one reaction
    and consumed by exactly one reaction is eliminated by merging the two reactions. Metabolites are
    visited in model order and the reaction with the lower index survives a merge, as in RAVEN's
    ``groupLinear``, so the survivor of a chain is its first reaction. A reserved reaction
    is never merged away. The model is modified in place.

    Parameters
    ----------
    model : cobra.Model
        Model modified in place.
    reserved : Iterable[str] or None
        Reaction ids that are never merged away. The default ``None`` reserves none.
    """
    reserved = set(reserved or [])

    # Lossy: drop all gene information.
    for rxn in model.reactions:
        rxn.gene_reaction_rule = ""
    for gene in list(model.genes):
        model.genes.remove(gene)

    convert_to_irreversible(model)

    # Worklist of metabolites to (re)consider for merging. Each metabolite
    # participating in a merge can expose new linear chains in its neighbours,
    # so touched mets are re-enqueued rather than restarting a full scan of
    # all metabolites after every merge.
    met_pos = {m: i for i, m in enumerate(model.metabolites)}
    rxn_pos = {r: i for i, r in enumerate(model.reactions)}
    pending: list = list(reversed(model.metabolites))  # popped in model order
    seen_in_pass: set = set()
    while pending:
        met = pending.pop()
        if met not in model.metabolites:  # removed in a previous merge
            continue
        rxns = list(met.reactions)
        if len(rxns) != 2 or any(r.id in reserved for r in rxns):
            continue
        r1, r2 = sorted(rxns, key=rxn_pos.__getitem__)
        c1, c2 = r1.get_coefficient(met), r2.get_coefficient(met)
        if (c1 > 0) == (c2 > 0):  # need one producer and one consumer
            continue
        ratio = abs(c1 / c2)
        new_lb = max(r1.lower_bound, r2.lower_bound / ratio)
        new_ub = min(r1.upper_bound, r2.upper_bound / ratio)
        new_obj = r1.objective_coefficient + r2.objective_coefficient * ratio
        # Re-enqueue every metabolite touched by either side — the merge can
        # turn neighbours into single-producer/consumer chains in turn.
        touched = {m for m in r1.metabolites} | {m for m in r2.metabolites}
        # Merge r2*ratio into r1; the shared metabolite cancels and is dropped.
        merged = {m: c * ratio for m, c in r2.metabolites.items()}
        merged[met] = -c1  # cancels exactly, without floating-point residue
        before = r1.metabolites
        r1.add_metabolites(merged)
        # A shared metabolite that cancels up to rounding would stay as a side product.
        r1.subtract_metabolites({
            m: c for m, c in r1.metabolites.items()
            if m in before and m in merged and abs(c) <= 1e-12 * abs(before[m])})
        model.remove_reactions([r2])
        r1.bounds = (new_lb, new_ub)
        r1.objective_coefficient = new_obj
        seen_in_pass.clear()
        for m in sorted(touched, key=met_pos.__getitem__, reverse=True):
            if m in model.metabolites and id(m) not in seen_in_pass:
                seen_in_pass.add(id(m))
                pending.append(m)
    # One terminal cleanup pass (cheap; only what remains).
    empty = [r for r in model.reactions if not r.metabolites]
    if empty:
        model.remove_reactions(empty)
    _prune_orphan_metabolites(model)


def simplify_model(
    model: cobra.Model,
    *,
    delete_zero_interval: bool = False,
    delete_dead_end: bool = False,
    delete_no_flux: bool = False,
    delete_duplicates: bool = False,
    group_linear: bool = False,
    constrain_reversible: bool = False,
    reserved: Iterable[str] | None = None,
    open_exchanges: bool = False,
) -> None:
    """Reduce a model by the selected simplification modes (RAVEN ``simplifyModel``).

    The function has the boolean-flag interface of RAVEN's ``simplifyModel``, so a simplification
    is composed as in RAVEN (for example the first simplification of ftINIT is
    ``delete_zero_interval + delete_dead_end + delete_no_flux``, and the second is
    ``constrain_reversible``). Modes run in the order of RAVEN: duplicates, zero-interval,
    topological dead-end, no-flux (FVA ``deleteMinMax``), constrain-reversible, then linear
    grouping, so reversible reactions that carry flux in one direction only are made
    irreversible before they are grouped. Each mode delegates to the function of this module with
    the same name. All modes operate in place.

    RAVEN's ``deleteUnconstrained`` (boundary-metabolite removal) has no analogue here: cobra
    models have explicit boundary reactions and no ``unconstrained`` field.

    Parameters
    ----------
    model : cobra.Model
        Model modified in place.
    delete_zero_interval : bool
        Run :func:`remove_zero_interval_reactions`. The default is ``False``.
    delete_dead_end : bool
        Run :func:`remove_dead_end_reactions`. The default is ``False``.
    delete_no_flux : bool
        Run :func:`remove_no_flux_reactions`. The default is ``False``.
    delete_duplicates : bool
        Run :func:`contract_model` on the whole model. The default is ``False``.
    group_linear : bool
        Run :func:`group_linear_reactions`, which clears all gene-reaction rules and removes all
        genes. The default is ``False``.
    constrain_reversible : bool
        Run :func:`constrain_reversible_reactions` with its default ``eps``. The default is
        ``False``.
    reserved : Iterable[str] or None
        Reaction ids that are never removed by the zero-interval, dead-end, no-flux and
        group-linear modes (the duplicates mode ignores them, as in RAVEN). The default
        ``None`` reserves none.
    open_exchanges : bool
        Passed to the no-flux mode. The default is ``False``.
    """
    if delete_duplicates:
        contract_model(model)
    if delete_zero_interval:
        remove_zero_interval_reactions(model, reserved=reserved)
    if delete_dead_end:
        remove_dead_end_reactions(model, reserved=reserved)
    if delete_no_flux:
        remove_no_flux_reactions(model, open_exchanges=open_exchanges, reserved=reserved)
    if constrain_reversible:
        constrain_reversible_reactions(model)
    if group_linear:
        group_linear_reactions(model, reserved=reserved)
