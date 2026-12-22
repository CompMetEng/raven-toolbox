"""Sub-cellular localisation by MILP.

Assigns reactions to compartments by maximising per-gene localisation evidence minus
inter-compartment transport cost. A metabolite that the placement uses in several compartments needs
a transport between ``default_compartment`` and each of the others. Behaviour:

* The caller passes the set of reactions to (re-)place (``reactions_to_relocate``);
  all other reactions are pinned. Boundary reactions and existing inter-compartment
  transports are always pinned, also when listed.
* Incomplete models are accepted: no reaction is removed because a metabolite is not
  produced. Reactions whose genes all lack a score are reported in ``unplaced_reactions``.
* The MILP is solved with Gurobi for a model on the gurobi interface and with HiGHS for every other
  model (:func:`raven_toolbox.utils.milp.solve_milp`).
* ``apply=False`` returns a :class:`LocalizationProposal` (a diff) and leaves the model unchanged.
* Multi-compartment placement is the default. A gene is assigned to every compartment that has one of
  its reactions, also a reaction that stays where it is. One compartment is free, and every
  additional compartment costs ``multi_compartment_penalty``.
  A high ``multi_compartment_penalty`` gives mono-localised genes.

Limitations:

* Isozymes are not separated: a reaction with isozymes requires all listed genes in its
  compartment. For per-isozyme placement, call
  :func:`raven_toolbox.manipulation.expand_model` first.
* Transports go through ``default_compartment``.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace

import cobra
import pandas as pd
from optlang.symbolics import Real, add, mul

from raven_toolbox.localization.assign import (
    _add_transport,
    _base_met,
    _move_reaction,
    _rxn_compartment,
    _Species,
)
from raven_toolbox.localization.scores import LocalizationScores
from raven_toolbox.utils.milp import (
    RAVEN_MILP_SETTINGS,
    backend_interface,
    default_backend,
    solve_milp,
)

# Weight in the MILP of keeping every reaction in its compartment, divided over the reactions. It
# decides between placements whose scores differ by less than this and is not part of the reported
# objective.
_STAY_WEIGHT = 1e-3


@dataclass
class LocalizationProposal:
    """What :func:`predict_localization` proposes, before applying it.

    All DataFrames have one row per item. With ``apply=False``, the proposal previews
    the changes; :func:`apply_localization` applies it.
    """

    moved: pd.DataFrame                       # rxn_id, from_compartment, to_compartment
    added_transports: pd.DataFrame            # met_id, compartment (other than default)
    gene_compartments: dict[str, list[str]]   # gene_id → list of compartments assigned
    unplaced_reactions: list[str] = field(default_factory=list)  # had no scored gene support
    objective: float = 0.0


@dataclass
class LocalizationResult:
    """Outcome of :func:`predict_localization` (when ``apply=True``)."""

    model: cobra.Model
    proposal: LocalizationProposal
    added_transports: list[cobra.Reaction] = field(default_factory=list)


# --------------------------------------------------------------------- helpers

def _proposal(moved=(), transports=(), **fields) -> LocalizationProposal:
    return LocalizationProposal(
        moved=pd.DataFrame(moved, columns=["rxn_id", "from_compartment", "to_compartment"]),
        added_transports=pd.DataFrame(transports, columns=["met_id", "compartment"]),
        **{"gene_compartments": {}, **fields})


# --------------------------------------------------------------------- the MILP

def predict_localization(
    model: cobra.Model,
    scores: LocalizationScores,
    reactions_to_relocate: Iterable[str],
    *,
    default_compartment: str = "c",
    base_metabolite: Callable[[cobra.Metabolite], str] | None = None,
    transport_cost: float | Mapping[str, float] = 0.5,
    multi_compartment_penalty: float = 0.5,
    apply: bool = True,
    mip_gap: float | None = None,
    time_limit: float | None = None,
) -> LocalizationResult | LocalizationProposal:
    """Place a caller-specified set of reactions in compartments with a MILP.

    Returns a :class:`LocalizationProposal` (when ``apply=False``) or a
    :class:`LocalizationResult` (when ``apply=True``).

    **Multi-compartment gene scoring (default):** a gene contributes its
    predictor score in each compartment it is assigned to. The highest-scoring compartment
    is free, and each additional compartment costs ``multi_compartment_penalty``. A
    secondary compartment is picked when its score (lower than the primary) exceeds the
    penalty; there is no hard cutoff. A large ``multi_compartment_penalty`` gives
    mono-localised genes.

    Parameters
    ----------
    model : cobra.Model
        The model to place reactions in. With ``apply=True`` the result holds a copy and the
        original is unchanged.
        Raises :class:`ValueError` when ``default_compartment`` is neither a compartment of
        ``model`` nor of ``scores``.
    scores : LocalizationScores
        Gene x compartment localisation scores. A reaction whose genes all have no row in the
        scores is listed in ``unplaced_reactions`` and is not moved.
    reactions_to_relocate : iterable of str
        The reaction ids to (re-)place. All other reactions stay where they are. Boundary reactions
        and existing multi-compartment transports in this set are filtered out without a message
        (they are always pinned). An empty set, or a set without non-boundary reactions, gives an
        empty proposal (a :class:`LocalizationResult` holding a copy of the model when
        ``apply=True``).
    default_compartment : str
        Hub compartment of the added transports (default ``"c"``). Each transport connects the
        metabolite in this compartment to the metabolite in the target compartment.
    base_metabolite : callable or None
        Maps a metabolite to the key that its copies in all compartments share. The default
        (``None``) is that of :func:`~raven_toolbox.localization.assign_compartments`, based on the
        ids. A model with a different id per compartment, for example yeast-GEM, needs
        ``lambda m: m.name``. Raises :class:`ValueError` when two metabolites in one compartment have
        the same key.
    transport_cost : float or mapping of str to float
        A scalar (same cost per added transport) or a mapping ``{key: cost}`` (default ``0.5``) by
        the key of ``base_metabolite``, for example ``"glc__D"`` for ``"glc__D_c"`` and
        ``"glc__D_e"``; a full metabolite id is also looked up. A metabolite missing from the mapping
        costs ``0.5``. Negative costs favour adding the transport. A metabolite that is used in a
        compartment and elsewhere before the placement costs nothing there: the model has its
        transport, or none was given to it.
    multi_compartment_penalty : float
        Cost (default ``0.5``) of each additional compartment of a gene (see above). A value of
        ``0`` applies no penalty.
    apply : bool
        If True (default), apply the proposal with :func:`apply_localization` and return a
        :class:`LocalizationResult`. If False, return the :class:`LocalizationProposal` and leave
        the model unchanged.
    mip_gap : float or None
        Relative MIP gap at which the solver stops (default ``None``, the gap of
        :data:`~raven_toolbox.utils.milp.RAVEN_MILP_SETTINGS`, 1e-12).
    time_limit : float or None
        Maximum solve time of the MILP in seconds (``None`` = no limit). With no limit, a model with
        more than about 5,000 gene-associated reactions, or with ambiguous scores, can make the solve
        run for a long time; ``time_limit=900`` stops it after 15 min with the best solution found.
        Raises :class:`RuntimeError` when none was found. MATLAB RAVEN's ``predictLocalization`` has a
        default ``maxTime`` of 15 min (900 s), but it solves this problem with simulated annealing,
        so its ``maxTime`` is not a solver cutoff with an optimality guarantee.
    """
    base = base_metabolite if base_metabolite is not None else _base_met
    species = _Species(model, base)

    def result(proposal: LocalizationProposal) -> LocalizationResult | LocalizationProposal:
        if not apply:
            return proposal
        placed, transports = apply_localization(
            model, proposal, default_compartment=default_compartment, base_metabolite=base)
        return LocalizationResult(model=placed, proposal=proposal, added_transports=transports)

    # ---- 1. Scope: which reactions move, which are pinned. -----------------
    current = {r.id: _rxn_compartment(r) for r in model.reactions}
    moving = [model.reactions.get_by_id(rid) for rid in sorted(set(reactions_to_relocate))]
    moving = [r for r in moving if not r.boundary and current[r.id] is not None]
    if not moving:
        return result(_proposal())

    # ---- 2. Compartments universe (model + scores). ------------------------
    compartments = sorted(set(model.compartments) | set(scores.compartments))
    if default_compartment not in compartments:
        raise ValueError(f"default_compartment={default_compartment!r} not in known "
                         f"compartments {compartments}")

    # ---- 3. Genes with scores; a reaction whose genes all lack a score is not placed. ---
    table = scores.df.reindex(columns=compartments).fillna(0.0)
    genes_of = {r.id: sorted(g.id for g in r.genes if g.id in table.index) for r in moving}
    unplaced = [r.id for r in moving if r.genes and not genes_of[r.id]]
    placeable = [r for r in moving if r.id not in unplaced]
    if not placeable:
        return result(_proposal(unplaced_reactions=unplaced))
    genes = sorted({g for r in placeable for g in genes_of[r.id]})
    score = table.loc[genes].to_dict("index")

    # ---- 4. Where each species is used. ------------------------------------
    placeable_ids = {r.id for r in placeable}
    keys_of = {r.id: sorted({base(m) for m in r.metabolites}) for r in placeable}
    keys = sorted({k for ks in keys_of.values() for k in ks})
    used_now: dict[str, set[str]] = {k: set() for k in keys}
    used_by_pinned: dict[str, set[str]] = {k: set() for k in keys}
    for r in model.reactions:
        here = current[r.id]
        if here is None:
            continue
        for key in {base(m) for m in r.metabolites} & used_now.keys():
            used_now[key].add(here)
            if r.id not in placeable_ids:
                used_by_pinned[key].add(here)

    # ---- 5. Build the MILP. ------------------------------------------------
    prob = backend_interface(default_backend(model.solver))
    opt = prob.Model()

    def binary(name: str):
        return prob.Variable(name, type="binary")

    # x[r, c] = 1 iff reaction r is placed in c; y[g, c] = 1 iff gene g is assigned to c.
    x = {(r.id, c): binary(f"x_{r.id}_{c}") for r in placeable for c in compartments}
    y = {(g, c): binary(f"y_{g}_{c}") for g in genes for c in compartments}
    # t[k, c] = 1 iff species k is transported between the default compartment and c. The model has
    # that transport, or does without it, when k is in both before the placement.
    t = {(k, c): binary(f"t_{n}_{c}") for n, k in enumerate(keys) for c in compartments
         if c != default_compartment and not {c, default_compartment} <= used_now[k]}
    # alone[k, c] = 1 only if k is in c and in no other compartment, so that it needs no transport.
    alone = {(k, c): binary(f"alone_{n}_{c}") for n, k in enumerate(keys) for c in compartments
             if (k, c) in t and not (c in used_now[k] and len(used_now[k]) > 1)}

    cons: list = []

    def constrain(expression, **bounds) -> None:
        cons.append(prob.Constraint(expression, **bounds))

    for r in placeable:
        constrain(add([x[r.id, c] for c in compartments]), lb=1.0, ub=1.0)  # one compartment
        for g in genes_of[r.id]:  # every scored gene of r is in the compartment of r
            for c in compartments:
                constrain(x[r.id, c] - y[g, c], ub=0.0)
    pinned_in = {(g.id, current[r.id]) for r in model.reactions if r.id not in placeable_ids
                 for g in r.genes}
    reactions_of: dict[str, list[str]] = {g: [] for g in genes}
    for rid, gs in genes_of.items():
        for g in gs:
            reactions_of[g].append(rid)
    for g in genes:  # a gene is where its reactions are, including those that stay where they are
        for c in compartments:
            if (g, c) in pinned_in:
                y[g, c].lb = 1
            else:
                constrain(y[g, c] - add([x[rid, c] for rid in reactions_of[g]]), ub=0.0)
    users: dict[str, list[str]] = {k: [] for k in keys}
    for r in placeable:
        for key in keys_of[r.id]:
            users[key].append(r.id)
    for (key, c), tvar in t.items():
        if (key, c) not in alone:  # in c and in another compartment that is not the default one
            new = [x[rid, h] for rid in users[key] for h in compartments if h not in used_now[key]]
            for xvar in new:
                constrain(xvar - tvar, ub=0.0)
            constrain(tvar - add(new), ub=0.0)
            continue
        single = alone[key, c]
        if used_by_pinned[key] - {c}:
            single.ub = 0
        if c in used_by_pinned[key]:
            constrain(single + tvar, lb=1.0, ub=1.0)
        else:  # no transport to a compartment without the species, whatever its cost
            constrain(single + tvar, ub=1.0)
            constrain(tvar - add([x[rid, c] for rid in users[key]]), ub=0.0)
        for rid in users[key]:
            constrain(x[rid, c] - single - tvar, ub=0.0)
            constrain(single - x[rid, c], ub=0.0)

    # ---- 6. Objective: scores - transport costs - penalty per extra compartment. ---
    def cost(key: str) -> float:
        if not isinstance(transport_cost, Mapping):
            return float(transport_cost)
        ids = [m.id for c in compartments if (m := species.find(key, c)) is not None]
        return float(next((transport_cost[k] for k in (key, *ids) if k in transport_cost), 0.5))

    weights = {var: score[g][c] - multi_compartment_penalty for (g, c), var in y.items()}
    costs = {key: cost(key) for key, _c in t}
    weights.update({var: -costs[key] for (key, _c), var in t.items()})
    stay = {x[r.id, current[r.id]]: _STAY_WEIGHT / len(placeable) for r in placeable}
    opt.add([*x.values(), *y.values(), *alone.values(), *t.values(), *cons])
    terms = [mul([Real(w), var]) for var, w in {**weights, **stay}.items() if w]
    opt.objective = prob.Objective(add(terms), direction="max")

    # The absolute gap is below the weight of one reaction, so that ties are decided.
    settings = replace(RAVEN_MILP_SETTINGS, time_limit=time_limit,
                       mip_gap_abs=0.1 * _STAY_WEIGHT / len(placeable))
    if mip_gap is not None:
        settings = replace(settings, mip_gap=mip_gap)
    solution = solve_milp(opt, settings)
    if not solution.has_solution:
        raise RuntimeError(f"localisation MILP did not solve (status: {solution.status}).")

    # ---- 7. Read the solution into a proposal. -----------------------------
    def on(var) -> bool:
        return solution.values[var.name] >= 0.5

    placed_in = {rid: c for (rid, c), var in x.items() if on(var)}
    return result(_proposal(
        moved=[(rid, current[rid], c) for rid, c in placed_in.items() if c != current[rid]],
        transports=[(m.id, c) for (k, c), var in t.items() if on(var)
                    and (m := species.find(k, default_compartment) or species.any_copy(k))],
        gene_compartments={g: [c for c in compartments if on(y[g, c])] for g in genes},
        unplaced_reactions=unplaced,
        objective=float(sum(w for var, w in weights.items() if on(var))  # the primary is free
                        + multi_compartment_penalty * len(genes))))


# --------------------------------------------------------------------- apply

def apply_localization(
    model: cobra.Model,
    proposal: LocalizationProposal,
    *,
    default_compartment: str = "c",
    base_metabolite: Callable[[cobra.Metabolite], str] | None = None,
) -> tuple[cobra.Model, list[cobra.Reaction]]:
    """Apply a :class:`LocalizationProposal` to ``model``: move reactions, add the
    inter-compartment transports of the proposal, and return ``(model_copy, added)``.

    The returned model is a deep copy of the input (the original is unchanged). Moved
    reactions get the metabolites of the same species in the target compartment (for example
    ``A_c → A_m``), which are added when the model has none. Each added
    transport is a passive diffusion ``M[default] ⇌ M[c]`` (RAVEN convention),
    named ``tr_<met>_<c>``.

    Parameters
    ----------
    model : cobra.Model
        The model the proposal was computed for. It is copied; the original is unchanged.
    proposal : LocalizationProposal
        The reactions to move and the transports to add.
    default_compartment : str
        Compartment from which each added transport starts (default ``"c"``).
    base_metabolite : callable or None
        The same as in :func:`predict_localization`.
    """
    out = model.copy()
    base = base_metabolite if base_metabolite is not None else _base_met
    species = _Species(out, base)
    for row in proposal.moved.itertuples():
        _move_reaction(out.reactions.get_by_id(row.rxn_id), row.to_compartment, species)
    added: list[cobra.Reaction] = []
    for row in proposal.added_transports.itertuples():
        key = base(model.metabolites.get_by_id(row.met_id))
        tr = _add_transport(key, row.compartment, default_compartment, species)
        if tr is not None:
            tr.notes["localization"] = "added by predict_localization"
            added.append(tr)
    return out, added
