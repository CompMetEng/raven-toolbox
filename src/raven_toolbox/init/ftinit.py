"""The ftINIT MILP, the faster staged variant of INIT.

ftINIT keeps the objective of tINIT, which picks the reaction subset that best matches the
expression scores while staying flux-consistent. Its MILP encoding is cheaper because a
positive-score reaction needs no binary. The objective maximises ``Σ score·y`` with
``score > 0``, so the optimiser pushes the continuous indicator ``y ∈ [0,1]`` to 1, and the
gate ``net_flux ≥ force_on·y`` lets ``y`` reach 1 only if the reaction can carry flux. Only
negative-score reactions need an on/off binary ``{0,1}``, because their indicator would
otherwise be 0 at no cost. The integer variables are these on/off binaries and the direction
binaries of reversible reactions with a positive score or a metabolomics producer role.

Reaction categories (RAVEN's six), by score sign and reversibility:

* score 0: left in the model, not in the problem. The flux variable is free; the
  reaction can carry flux for connectivity but is neither scored nor removable.
* positive, irreversible: continuous ``y∈[0,1]``; ``v ≥ force_on·y``. No binary.
* positive, reversible: split ``v = v⁺ − v⁻``; continuous ``y``; a single
  direction binary keeps one of ``v⁺`` and ``v⁻`` at 0 (a forward and backward
  loop cannot count as "on"); ``v⁺+v⁻ ≥ force_on·y``.
* negative, irreversible: binary ``x∈{0,1}``; ``v ≤ M·x``, with ``M`` the big-M of the
  reaction (see below).
* negative, reversible: split; binary ``x``; ``v⁺+v⁻ ≤ M·x``.
* essential: forced on (``v ≥ force_on_ess``); no indicator. The reaction is assumed to
  be oriented irreversibly in its forced direction (``prepINITModel`` does this).

Objective: maximise ``Σ score·indicator`` (``+ Σ prod_weight·mon`` when
``metabolomics`` is given). The objective has no term for the production of metabolites in
general: ``prod_weight`` applies only to metabolomics-detected metabolites, each with one
continuous ``mon`` variable capped by the sum of its producers' own indicators (see the
docstring of ``run_ftinit``). Connectivity otherwise follows from the flux gates and the
essential reactions. ``allow_excretion`` relaxes ``S·v = 0`` to ``≥ 0``; ``rem_pos_rev``
sets the score of positive reversible reactions to 0 (used in the staging schedule); such a
reaction that produces a metabolomics-detected metabolite still gets an indicator.

Needs a MILP solver (cobra's configured optlang solver). In the `INIT solver benchmark
<https://github.com/CompMetEng/raven-docs/blob/main/docs/parameter-tuning/studies/init-solver-benchmark.md>`_
on raven-docs (Human-GEM, one cell line), Gurobi completed the full pipeline in 92 s; GLPK
completed it in 2182 s with both main steps stopped at the time limit (Jaccard index 0.892
against the Gurobi result); optlang's ``scipy`` interface failed because it handles
continuous variables only. The constants ``force_on`` and ``force_on_ess`` (default 0.1) and
``big_m`` (default 1000) are parameters whose values depend on the scale of the model; calibration
tables are in the `INIT parameter calibration
study
<https://github.com/CompMetEng/raven-docs/blob/main/docs/parameter-tuning/studies/init-param-calibration.md>`_
on raven-docs. Each scored reaction's on/off (direction) constraints use its own big-M,
as RAVEN's ``ftINITInternalAlg`` does: its flux capacity ``max(min(ub, big_m),
min(-lb, big_m), 0)`` (an infinite bound counts as ``big_m``), raised to ``force_on`` so
that the "on" floor stays feasible. ``big_m`` is therefore the cap on that capacity. Free and
essential reactions keep their real bounds.

Loops. The MILP has no loopless constraint. An internal thermodynamically infeasible
cycle satisfies ``S·v = 0``, so if its reactions carry positive net score the optimiser
includes them with no real exchange flux. RAVEN's ``ftINITInternalAlg`` adds no loopless
constraint either: loop-free models come from the staged pipeline and the exchange handling,
and at genome scale real exchange reactions make such cycles not score-optimal.
"""
from __future__ import annotations

import math
import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace

import cobra
from cobra.exceptions import OptimizationError
from optlang.interface import Variable  # untyped (resolves to Any); used for container hints
from optlang.symbolics import Real, add, mul

from raven_toolbox.init.genes import remove_low_score_genes
from raven_toolbox.init.hpa import HPAData, HPARnaData
from raven_toolbox.init.merge import group_rxn_scores
from raven_toolbox.init.model_scores import TranscrData, score_for_init
from raven_toolbox.init.steps import get_init_steps
from raven_toolbox.init.taskfill import fill_tasks
from raven_toolbox.utils.milp import (
    MilpResult,
    MilpSettings,
    backend_interface,
    default_backend,
    solve_milp,
)

_FORCE_ON = 0.1  # min flux for a reaction to count as "on" (RAVEN forceOnLim)
_BIG_M = 1000.0  # cap on a scored reaction's per-reaction big-M (RAVEN's bigMCap)
_EXTRACT_SEED = 1234  # default of ``seed``; RAVEN's ftINIT uses 1 in the first run and 1234 after it
_EXTRACT_THREADS = 1  # RAVEN forces single-threaded solving; see the ``threads`` parameter
_EXTRACT_TOL = 1e-9   # RAVEN optimizeProb Feasibility/Optimality/IntFeas tolerances (Gurobi's floor)
_EXTRACT_PRESOLVE = 2  # RAVEN optimizeProb Presolve (aggressive)


def _reaction_big_m(lb: float, ub: float, cap: float, force_on: float) -> float:
    """Big-M of one scored reaction, as RAVEN's ``ftINITInternalAlg`` computes it.

    The reaction's flux capacity in either direction, each capped at ``cap`` (an infinite
    or NaN bound counts as ``cap``), and at least ``force_on`` so that ``|flux| >= force_on``
    stays reachable when the indicator is on. For a forward-only reaction (``lb >= 0``)
    this is RAVEN's ``max(min(ub, cap), forceOnLim)``; for a reversible one it is
    ``max(min(ub, cap), min(-lb, cap), forceOnLim)``. A reverse-only reaction
    (``ub <= 0``) gets its reverse capacity ``min(-lb, cap)``.
    """
    ub_safe = min(ub, cap) if math.isfinite(ub) else cap
    lb_safe = max(min(-lb, cap) if math.isfinite(lb) else cap, 0.0)
    return max(ub_safe, lb_safe, force_on)

# A resolve_ties tie-break phase is adopted whether it proves or times out (see
# _resolve_ties), so it is given a fraction of the primary solve's own budget rather than
# the full amount again: a phase that does converge does so far inside either budget (a
# pure integer count/id-rank objective with a 0.4 absolute gap). Not tuned.
_TIE_BREAK_TIME_FRACTION = 0.5


def _check_scores(rxn_scores: Mapping[str, float]) -> None:
    """Raise ``ValueError`` for reaction scores that are NaN or infinite."""
    bad = [rid for rid, score in rxn_scores.items() if not math.isfinite(score)]
    if bad:
        raise ValueError(f"The scores of {len(bad)} reaction(s) are not finite numbers "
                         f"(for example {bad[0]}); leave a reaction without a score out")


def _dbg(msg: str) -> None:
    """Print a diagnostic line to stderr when FTINIT_DEBUG is set (off by default)."""
    import os
    import sys
    if os.environ.get("FTINIT_DEBUG"):
        print(msg, file=sys.stderr, flush=True)


@dataclass
class FtInitResult:
    """Result of :func:`run_ftinit`."""

    model: cobra.Model
    kept_reactions: list[str]
    deleted_reactions: list[str]
    fluxes: dict[str, float]
    objective: float
    on_reactions: set[str] = field(default_factory=set)  # scored reactions turned on (indicator)
    achieved_gap: float | None = None  # solver's final relative MIP gap (RAVEN's multi-run driver)
    status: str | None = None  # solver status of the accepted solve ('optimal', 'time_limit', ...)
    gap_met: bool = False  # the run schedule of a step ended at a gap that it accepts


def run_ftinit(
    model: cobra.Model,
    rxn_scores: Mapping[str, float] | None = None,
    *,
    essential_rxns: Iterable[str] | None = None,
    essential_directions: Mapping[str, int] | None = None,
    essential_force: Mapping[str, float] | None = None,
    allow_excretion: bool = False,
    rem_pos_rev: bool = False,
    ignore_mets: Iterable[str] = (),
    force_on: float = _FORCE_ON,
    force_on_ess: float = _FORCE_ON,
    big_m: float = _BIG_M,
    mip_gap: float | None = None,
    mip_gap_abs: float | None = None,
    time_limit: float | None = None,
    prove_abs_gap: float | None = None,
    resolve_ties: bool = False,
    rank_keys: Mapping[str, str] | None = None,
    _pin_fluxes: bool = True,
    metabolomics: Mapping[str, Iterable[str]] | None = None,
    prod_weight: float = 0.5,
    seed: int = _EXTRACT_SEED,
    threads: int = _EXTRACT_THREADS,
    feas_tol: float = _EXTRACT_TOL,
    opt_tol: float = _EXTRACT_TOL,
    int_feas_tol: float = _EXTRACT_TOL,
    presolve: int = _EXTRACT_PRESOLVE,
    backend: str | None = None,
) -> FtInitResult:
    """Run the single-step ftINIT MILP and return the extracted model.

    The module docstring describes the formulation. :func:`raven_toolbox.init.ftinit` calls this
    function once per step of its staged schedule.

    Parameters
    ----------
    model : cobra.Model
        The model to extract from. It is not changed.
    rxn_scores : Mapping[str, float] or None
        Reaction id to score. A reaction without a score has score 0 and is left free in the
        model, neither scored nor removable. The default None scores no reaction. A score that
        is NaN or infinite raises ``ValueError``.
    essential_rxns : Iterable[str] or None
        Reaction ids forced to carry flux, by default none. The flux is at least
        ``force_on_ess``, clamped to the reaction's capacity in the forced direction, that is
        ``ub`` forward and ``-lb`` reverse, and overridable per reaction via
        ``essential_force``.
    essential_directions : Mapping[str, int] or None
        Maps an essential reaction id to ``+1`` (forward) or ``-1`` (reverse) for the forced
        direction. An essential reaction without an entry is forced forward. A reaction whose
        bounds allow no flux in the forced direction raises ``ValueError``.
    essential_force : Mapping[str, float] or None
        Maps an essential reaction id to the flux magnitude it is forced to carry, in place of
        ``force_on_ess``. The default None uses ``force_on_ess`` for every essential reaction.
    allow_excretion : bool
        When True, the mass balance of each metabolite is relaxed from ``S·v = 0`` to
        ``S·v >= 0``. The default is False.
    rem_pos_rev : bool
        When True, a reversible reaction with a positive score gets score 0 and is handled as
        an unscored reaction, except that one which produces a metabolomics-detected metabolite
        still gets an indicator. The default is False.
    ignore_mets : Iterable[str]
        Metabolite names whose mass balance is dropped (RAVEN's per-step "simple metabolite"
        removal, for example H2O and H+). The default is empty.
    force_on : float
        Minimum absolute flux for a scored reaction to count as "on". The default is 0.1
        (RAVEN's ``forceOnLim``).
    force_on_ess : float
        Flux an essential reaction is forced to carry when ``essential_force`` has no entry for
        it. The default is 0.1.
    big_m : float
        Cap on the per-reaction big-M of a scored reaction. The default is 1000 (RAVEN's
        ``bigMCap``). The module docstring describes how the big-M is derived.
    mip_gap : float or None
        Relative MIP gap. The default None leaves the solver default (Gurobi: MIPGap≈1e-4).
        It is applied by the gurobi and highs backends, and a named series of :func:`raven_toolbox.init.ftinit`
        ignores it (every step has its own run schedule), so it acts on a step without a
        schedule. In a single step-0 solve of Human-GEM (one cell line; `INIT parameter
        calibration study
        <https://github.com/CompMetEng/raven-docs/blob/main/docs/parameter-tuning/studies/init-param-calibration.md>`_
        on raven-docs) the solve took 24 to 25 s for every ``mip_gap`` from 0.0002 to 0.1, and
        the Jaccard index of the reaction set against the one from ``mip_gap`` 0.0002 fell
        below 0.97 from ``mip_gap`` 0.03.
    mip_gap_abs : float or None
        Absolute gap that is made relative to the objective. The default None disables it.
        When set and ``prove_abs_gap`` is None, an estimate solve is added before the final
        solve (limited to ``max(1, min(time_limit // 10, 30))`` s when ``time_limit`` is set).
        If the estimate objective ``obj`` is non-zero (step-2 objectives are
        negative), the final solve uses the relative gap
        ``min(max(mip_gap or 0, mip_gap_abs / |obj|), 1)``, which is RAVEN's
        AbsMIPGap/|objVal|.
    time_limit : float or None
        Time limit in seconds for each solve. The default None sets no limit and the solve runs
        until the gap is met.
    prove_abs_gap : float or None
        When set, proves the solve to this fixed absolute objective gap (on Gurobi: ``MIPGap``
        0 and ``MIPGapAbs`` this value); ``mip_gap`` and ``mip_gap_abs`` do not apply then. The
        default None leaves the gap to ``mip_gap`` and ``mip_gap_abs``. The default escalation
        can stop at an objective below the proven optimum without a warning. The flux phases
        ``phase2c-minflux`` and ``phase2d-direction`` can reach the time limit, in which case
        the incumbent is adopted as an unproven tie-break. The docstring of
        :func:`raven_toolbox.init.ftinit` links the study that measures the effect of this
        setting.
    resolve_ties : bool
        Opt-in; the default False gives RAVEN's result. When True, the degeneracy of the MILP
        is resolved deterministically. After the score optimum is found, a lexicographic
        phase 2 holds the objective and minimises the number of kept negative-score reactions
        (phase 2a), then their summed id rank (phase 2b). The kept set is the sparsest optimum
        found, independent of the solver seed and version, where otherwise the solver returns
        an arbitrary tie-break. At genome scale the phase-2 solves can exhaust ``time_limit``;
        the incumbent is then an unproven tie-break and a warning is issued. The tie-break is
        skipped when the primary solve itself stops at ``time_limit``, because there is no
        proven optimum to hold. Phases 2a and 2b get half of ``time_limit`` each (rounded
        down, at least 1 s). After them, the reported ``fluxes`` are a least-total-flux
        solution for the selected on set (:func:`_min_abs_flux`) and, among those, the one with
        the least id-rank-weighted backward flux (:func:`_min_backward_flux`), each with the
        full ``time_limit``. When one of these two flux phases finds no solution, the fluxes of
        the phase before it are kept and a warning is issued. See :func:`_resolve_ties`.
    rank_keys : Mapping[str, str] or None
        Maps a reaction id to the key by which the id-rank phases of ``resolve_ties`` sort it
        (default: the id itself). :func:`raven_toolbox.init.ftinit` passes the smallest original
        reaction id of each merge group, so the order does not depend on which member names the
        merged reaction.
    metabolomics : Mapping[str, Iterable[str]] or None
        In the id space of this model (:func:`raven_toolbox.init.ftinit` resolves a list of
        metabolite names into this form once). It maps a detected-metabolite label to the set
        of reaction ids that produce it. The ``mon`` indicator of a metabolite (continuous,
        ``[0, 1]``) is capped by the sum of its producers' own indicators and contributes
        ``prod_weight`` to the objective when any producer is on. This rewards keeping (or
        bringing back) a reaction that the data scored badly, because it makes a detected
        metabolite producible. A producer with score 0 is added to the problem (it gets a
        continuous indicator and contributes nothing itself) so that ``mon`` has an indicator
        to reference. The indicator of a negative-score producer gets a flux floor (as a
        positive reaction already has), so "on" means that the reaction carries flux. A
        detected metabolite is dropped without a warning if any of its producers is in
        ``essential_rxns``, because it is produced regardless (RAVEN
        ``ftINITInternalAlg.m:106-111``). The bonus requires that a producer is "on" and does
        not verify that the metabolite is net-produced through it: a reaction that consumes
        the metabolite on net can earn the bonus if it carries flux in reverse (a documented
        trade-off of RAVEN; the mass balance of the rest of the network makes the "on" flag
        meaningful). The default None adds no metabolomics terms.
    prod_weight : float
        Reward per metabolite in the ``mon`` terms of ``metabolomics``. The default 0.5 is the
        default of RAVEN's ``ftINITInternalAlg`` when the argument is empty. It is unused when
        ``metabolomics`` is not given.
    seed : int
        Seed of the solver (default 1234). The MILP is degenerate, so the seed selects which of
        many equal-score optima the solver returns. Varying it measures the dependence of a
        result on the tie-break. The gurobi and highs backends apply it.
    threads : int
        Gurobi's ``Threads`` (default 1, RAVEN's value). More threads can shorten the solve, and
        with more than one thread two runs of the same input can return different reaction
        sets, because multi-threaded Gurobi chooses between equal optima non-deterministically.
        The number of threads does not select between equal optima in a controlled way, so it
        does not replace ``resolve_ties``. The `ftINIT reproducibility study
        <https://github.com/CompMetEng/raven-docs/blob/main/docs/parameter-tuning/studies/ftinit-determinism.md>`_
        on raven-docs measures the spread between seeds. The gurobi and highs backends apply it.
    feas_tol : float
        Gurobi's ``FeasibilityTol``. The default is 1e-9 (RAVEN's value and Gurobi's minimum;
        Gurobi's own default is 1e-6). See the note on tolerances below.
    opt_tol : float
        Gurobi's ``OptimalityTol``. The default is 1e-9 (Gurobi's own default is 1e-6).
    int_feas_tol : float
        Gurobi's ``IntFeasTol``. The default is 1e-9 (Gurobi's own default is 1e-5). An "off"
        binary can have a value up to ``int_feas_tol`` and still permit flux up to its
        reaction's big-M times ``int_feas_tol``, so a larger ``int_feas_tol`` loosens the
        on/off gate in proportion to that big-M.
    presolve : int
        Gurobi's ``Presolve`` (default 2, RAVEN's value). The other backends read it as on
        (non-zero) or off.
    backend : {"gurobi", "glpk", "highs"} or None
        The solver that solves the MILP, see :func:`raven_toolbox.utils.milp.solve_milp`. The
        default None is ``"gurobi"`` for a model on the gurobi interface and ``"highs"`` for every
        other model. The MILP is built on the interface of the backend, so a model on any interface
        can use each of them. The ``gurobi`` and ``highs`` backends apply
        every setting above. The ``glpk`` backend applies ``time_limit`` and ``presolve``; a
        setting that the backend does not apply has no effect.

    Notes
    -----
    ``feas_tol``, ``opt_tol``, ``int_feas_tol`` and ``presolve`` are RAVEN parity settings:
    they determine which optimal vertex the solver returns for the degenerate MILP and how
    binaries round at the 0.5 on/off cut. Changing them changes the optimum returned and the
    run time.

    The private parameter ``_pin_fluxes`` (default True) is set by
    :func:`raven_toolbox.init.ftinit`: it is False in the last step, whose fluxes no later
    step reads. ``resolve_ties`` then skips phases 2c and 2d, and the reported ``fluxes`` are
    those of phase 2b.
    """
    scores = dict(rxn_scores or {})
    _check_scores(scores)
    essential = set(essential_rxns or [])
    directions = dict(essential_directions or {})
    essential_force = dict(essential_force or {})
    ignore_met_names = set(ignore_mets)
    solver_name = default_backend(model.problem.Model()) if backend is None else backend
    prob = backend_interface(solver_name)  # the backend solves the MILP without copying it
    opt = prob.Model()
    if solver_name == "glpk":
        warnings.warn(
            "ftINIT is solving its MILP with GLPK, which rarely solves a genome-scale "
            "ftINIT MILP within time_limit, and the seed, threads, tolerance and MIP-gap "
            "settings are Gurobi and HiGHS parameters that GLPK ignores. Use "
            "the default backend (HiGHS) or set model.solver = 'gurobi'.",
            stacklevel=2,
        )
    # With presolve "auto" (GLPK's default), optlang solves again from scratch after
    # any non-optimal status, which doubles the cost of a solve that hit time_limit.
    if opt.configuration.presolve == "auto":
        opt.configuration.presolve = True

    # A detected metabolite already produced by an essential reaction needs no bonus
    # (it is produced regardless); dropping it here avoids an unused mon/constraint pair.
    met_producers = {name: set(ids) for name, ids in (metabolomics or {}).items()
                     if not (set(ids) & essential)}
    all_met_producers: set[str] = set().union(*met_producers.values()) if met_producers else set()

    variables: list = []
    constraints: list = []
    flux_terms: dict[str, list[tuple[Variable, float]]] = {}  # rxn id -> [(var, sign)]
    indicators: dict[str, tuple[Variable, float]] = {}  # rxn id -> (indicator var, score)
    free_or_essential: set[str] = set()               # kept regardless of an indicator

    def add_constraint(expr, **kw):
        constraints.append(prob.Constraint(expr, **kw))

    for rxn in model.reactions:
        rid = rxn.id
        lb, ub = rxn.lower_bound, rxn.upper_bound
        score = float(scores.get(rid, 0.0))
        if rem_pos_rev and score > 0 and lb < 0 < ub:
            score = 0.0  # staging step 1: positive reversibles dropped from the problem

        if rid in essential:
            # Forced to carry flux in its forced direction (default forward); respect a
            # stricter native bound if the model already forces more flux. The forced
            # magnitude may be set per reaction (RAVEN's min(0.99·|prev flux|, 0.1), so
            # a reaction is never forced above what it carried before).
            force = essential_force.get(rid, force_on_ess)
            forward = directions.get(rid, 1) >= 0
            if force > 0 and (ub if forward else -lb) <= 0:
                raise ValueError(f"The bounds ({lb:g}, {ub:g}) of the essential reaction {rid} "
                                 f"allow no {'forward' if forward else 'reverse'} flux")
            if forward:
                forced = min(force, ub)  # clamp to capacity so we never make lb > ub
                v = prob.Variable(f"v_{rid}", lb=max(forced, lb, 0.0), ub=ub)
            else:  # reverse: flux ≤ -force
                forced = min(force, -lb)
                v = prob.Variable(f"v_{rid}", lb=lb, ub=min(-forced, ub))
            variables.append(v)
            flux_terms[rid] = [(v, 1.0)]
            free_or_essential.add(rid)
            continue

        if score == 0.0 and rid not in all_met_producers:
            # free: carries flux for connectivity, not scored/removable
            v = prob.Variable(f"v_{rid}", lb=lb, ub=ub)
            variables.append(v)
            flux_terms[rid] = [(v, 1.0)]
            free_or_essential.add(rid)
            continue

        reversible = lb < 0 < ub
        m = _reaction_big_m(lb, ub, big_m, force_on)
        if reversible:
            vp = prob.Variable(f"vp_{rid}", lb=0.0, ub=ub)
            vn = prob.Variable(f"vn_{rid}", lb=0.0, ub=-lb)
            variables += [vp, vn]
            flux_terms[rid] = [(vp, 1.0), (vn, -1.0)]
            total = vp + vn  # |flux| (one of vp/vn pinned to 0 below), used by the gates
        else:  # single-direction: keep the model's own [lb, ub] (incl. any forced lb>0)
            v = prob.Variable(f"v_{rid}", lb=lb, ub=ub)
            variables.append(v)
            flux_terms[rid] = [(v, 1.0)]
            total = v if ub > 0 else -v  # magnitude for a single-direction reaction

        if score == 0.0:
            # A zero-score metabolite producer still gets an indicator below (purely so
            # that metabolite's mon term has something to reference), but it must stay
            # unconditionally kept regardless of what that indicator ends up doing --
            # RAVEN never deletes an exactly-zero-score reaction at all
            # (ftINITInternalAlg.m: "deletedRxns = (onoff<0.5) & (rxnScores~=0)"), and
            # nothing about becoming a candidate producer changes that.
            free_or_essential.add(rid)

        if score > 0 or rid in all_met_producers:
            # A zero-score metabolite producer is pulled in here too (score stays 0, so
            # it contributes nothing itself) purely so it has an indicator for that
            # metabolite's mon term to reference below (RAVEN: such a reaction "can
            # still be seen as positive, since it either does not matter ... or can
            # contribute to an increased score" -- ftINITInternalAlg.m:96-101).
            y = prob.Variable(f"y_{rid}", lb=0.0, ub=1.0)  # continuous indicator, no binary
            variables.append(y)
            indicators[rid] = (y, score)
            add_constraint(total - force_on * y, lb=0.0, name=f"on_{rid}")  # y=1 ⇒ |flux| ≥ force_on
            if reversible:  # one direction binary stops a fwd/back loop faking "on"
                b = prob.Variable(f"b_{rid}", type="binary")
                variables.append(b)
                add_constraint(vp - m * b, ub=0.0, name=f"dirp_{rid}")          # vp ≤ M·b
                add_constraint(vn + m * b, ub=m, name=f"dirn_{rid}")            # vn ≤ M·(1-b)
        else:  # score < 0
            x = prob.Variable(f"x_{rid}", type="binary")
            variables.append(x)
            indicators[rid] = (x, score)
            add_constraint(total - m * x, ub=0.0, name=f"off_{rid}")  # flux>0 ⇒ x=1
            if rid in all_met_producers:
                # The cap above only *permits* flux when x=1; a met-producer also needs
                # a *floor*, or its production bonus below could be earned without the
                # reaction ever actually carrying flux (ftINITInternalAlg.m:187-195).
                add_constraint(total - force_on * x, lb=0.0, name=f"metforce_{rid}")
                if reversible:
                    # Without this, vp and vn could both sit at a small positive value
                    # simultaneously -- a physically meaningless fwd+back "loop" that
                    # still clears the floor above without a genuine net direction.
                    # Positive reversibles already need this guard to stop the same
                    # trick faking "on"; a plain negative reversible never needed it
                    # (nothing rewards faking one), but a met-producer's indicator now
                    # feeds a real reward, so it needs the same guard too.
                    bm = prob.Variable(f"bm_{rid}", type="binary")
                    variables.append(bm)
                    add_constraint(vp - m * bm, ub=0.0, name=f"metdirp_{rid}")
                    add_constraint(vn + m * bm, ub=m, name=f"metdirn_{rid}")

    # One continuous mon ∈ [0, 1] per detected metabolite, capped by the sum of its
    # producers' own indicators (mon ≤ Σ producer indicators) and rewarded prod_weight
    # in the objective below -- the "any producer on" bonus (ftINITInternalAlg.m:177-195).
    # A metabolite with no producer that actually entered the problem (e.g. its only
    # producers were themselves score-0 and non-producing, or filtered out above) gets
    # no mon at all: with an empty sum the cap would pin mon at 0 anyway, so skipping it
    # is just avoiding a dead variable, not a behaviour change.
    met_bonus_terms = []
    for i, (name, ids) in enumerate(met_producers.items()):
        producer_inds = [indicators[rid][0] for rid in ids if rid in indicators]
        if not producer_inds:
            continue
        mon = prob.Variable(f"_mon_{i}", lb=0.0, ub=1.0)
        variables.append(mon)
        add_constraint(mon - add([mul([Real(1.0), ind]) for ind in producer_inds]),
                       ub=0.0, name=f"metprod_{i}")
        met_bonus_terms.append(mul([Real(prod_weight), mon]))
        _dbg(f"[ftinit] metabolomics: {name!r} <- {len(producer_inds)} producer(s)")

    # Steady state S·v {== 0 | >= 0}; ignored metabolites are left unbalanced.
    # NOTE (allow_excretion sign): we relax to S·v >= 0 (net production / excretion
    # allowed), matching the constraint's name and classic INIT (RAVEN runINIT). RAVEN's
    # *ftINIT* builder instead uses csense 'L' → S·v <= 0 (net consumption), which reads as
    # inconsistent with its own "allowExcretion" intent. We deliberately keep the
    # intent-faithful S·v >= 0: allow_excretion is unused in the default '1+1' schedule
    # (both steps have allow_met_secr=False) and only fires in '2+1'/'2+0' step 1, so this
    # does not affect the gene-essentiality pipeline. Revisit only if exact '2+1' parity
    # with RAVEN is required.
    # Build each metabolite's balance as a *flat* list of (coeff·sign)·var terms and sum
    # it with optlang.symbolics.add. Python's builtin sum re-canonicalises a growing
    # sympy expression at every step (O(n²)); for hub metabolites that appear in ~10³
    # reactions that is minutes per constraint. add() builds the sum in one pass.
    met_terms: dict = {m: [] for m in model.metabolites if m.name not in ignore_met_names}
    for rxn in model.reactions:
        terms = flux_terms[rxn.id]
        for met, coeff in rxn.metabolites.items():
            bucket = met_terms.get(met)
            if bucket is None:
                continue
            for var, sign in terms:
                bucket.append(mul([Real(coeff * sign), var]))
    for termlist in met_terms.values():
        if termlist:
            add_constraint(add(termlist), lb=0.0, ub=None if allow_excretion else 0.0)

    opt.add(variables + constraints)
    obj_expr = add([mul([Real(score), ind]) for ind, score in indicators.values()]
                   + met_bonus_terms)
    opt.objective = prob.Objective(obj_expr, direction="max")
    # Match RAVEN's optimizeProb defaults exactly, because the ftINIT MILP is highly degenerate
    # and the chosen incumbent (hence which reactions are kept) depends on these:
    #   * Threads=1: RAVEN forces single-threaded solving; multi-threaded Gurobi picks among
    #     equal optima non-deterministically and can even report the MILP infeasible (RAVEN
    #     issue #607). This is the dominant reproducibility lever.
    #   * Presolve=2, FeasibilityTol/OptimalityTol/IntFeasTol=1e-9: RAVEN's optimizeProb
    #     defaults (the ``presolve``/``feas_tol``/``opt_tol``/``int_feas_tol`` parameters);
    #     they steer which optimal vertex a degenerate MILP lands on and how binaries round
    #     at the 0.5 on/off cut.
    #   * Seed: fixed by default so tie-breaking is reproducible (see ``seed``).
    # Every solve states these settings, because only Gurobi keeps them between solves.
    base = MilpSettings(
        threads=threads, seed=seed, presolve=presolve, feasibility_tol=feas_tol,
        optimality_tol=opt_tol, int_feasibility_tol=int_feas_tol,
    )
    if prove_abs_gap is not None:
        # One solve proven to this fixed absolute gap (MIPGap 0, MIPGapAbs prove_abs_gap),
        # replacing the relative-gap escalation below. In the four-seed sweep on Human-GEM
        # (studies/ftinit-determinism.md), every primary solve for values from 2.0 to 0.05
        # ended optimal and reached the optimum, while the default escalation ended 4.0 to
        # 12.0 below it. In that sweep the flux phases of resolve_ties reached the time limit in
        # 3 of 4 seeds (phase2c-minflux) and 4 of 4 seeds (phase2d-direction).
        base = replace(base, mip_gap=0.0, mip_gap_abs=prove_abs_gap)
    elif mip_gap is not None:
        base = replace(base, mip_gap=mip_gap)

    def solve(**changes) -> MilpResult:
        return solve_milp(opt, replace(base, **changes), backend=solver_name)

    final_gap = base.mip_gap
    if prove_abs_gap is None and mip_gap_abs is not None:
        # RAVEN's multi-run gap strategy (ftINIT.m). The final staged step has a
        # near-zero objective (it mostly removes small negative-score reactions), so a
        # fixed *relative* gap becomes an almost-zero absolute gap the solver cannot
        # reach in the time limit: it stops with extra bypass reactions on, giving a
        # suboptimal model. A fixed *absolute* gap (Gurobi MIPGapAbs) is unsafe: on a
        # small-objective model the solver stops at the first garbage incumbent within
        # it. Instead: a quick estimate solve, then re-solve (same model) with a
        # *relative* gap scaled to the objective: max(mip_gap, mip_gap_abs/|obj|)
        # = RAVEN's AbsMIPGap/|objVal|, safe at any scale.
        estimate_limit = max(1, min(int(time_limit) // 10, 30)) if time_limit is not None else None
        estimate = solve(time_limit=estimate_limit)
        obj = abs(estimate.objective) if estimate.objective is not None else 0.0
        _dbg(f"[ftinit] estimate solve: obj={estimate.objective} status={estimate.status}")
        if obj > 0:
            final_gap = min(max(mip_gap or 0.0, mip_gap_abs / obj), 1.0)
            _dbg(f"[ftinit] eff_gap = max({mip_gap}, {mip_gap_abs}/{obj:.1f}) = {final_gap:.5f}")

    res = solve(time_limit=int(time_limit) if time_limit is not None else None,
                mip_gap=final_gap)
    _achieved = res.mip_gap
    _status = res.status
    _dbg(f"[ftinit] final solve: obj={res.objective} status={_status} "
         f"achieved_gap={_achieved}")
    # Accept a near-optimal incumbent (when a MIP gap / time limit is set), as RAVEN does,
    # but only if the solver actually holds one to read.
    if not _usable(res):
        raise OptimizationError(
            f"ftINIT MILP produced no usable solution (status: {res.status}); "
            "increase time_limit or loosen prove_abs_gap."
        )

    # Report the *primary* (score) objective; the tie-resolution phase replaces the
    # objective of the model, so keep this one.
    primary_obj = float(res.objective) if res.objective is not None else 0.0

    # RAVEN: a reaction is "on" iff its indicator ≥ 0.5 (positive indicators are
    # continuous and can land fractionally when a reaction can carry only tiny flux).
    def _read_solution(values):
        # A producer of a detected metabolite can have an indicator and score 0; such a reaction
        # is kept but not turned on (RAVEN: turnedOnRxns=(onoff2>=0.5)&(rxnScores~=0)).
        on = {rid for rid, (ind, score) in indicators.items()
              if score and values.get(ind.name, 0.0) >= 0.5}
        fluxes = {rid: sum(sign * values.get(var.name, 0.0) for var, sign in terms)
                  for rid, terms in flux_terms.items()}
        return on, fluxes

    on, fluxes = _read_solution(res.values)  # the primary optimum
    # tie resolution is best-effort: keep its result only if phase 2 actually converged.
    # It is skipped when the primary solve stopped at the time limit: phase 2 would pin
    # an unproven incumbent's objective, so it cannot select among true optima, and at
    # genome scale it then only spends its own time budget without finding a solution.
    keys = dict(rank_keys or {})

    def rank_key(rid: str) -> str:
        return keys.get(rid, rid)

    if resolve_ties and indicators and _status == "time_limit":
        _dbg("[ftinit] tie-break skipped: the primary solve stopped at the time limit")
    elif resolve_ties and indicators and (
            tied := _resolve_ties(opt, prob, obj_expr, indicators, primary_obj, time_limit,
                                  rank_key, solve, res)) is not None:
        on, fluxes = _read_solution(tied.values)
        # Like phases 2a/2b, only when there is a removable (negative-score) reaction.
        # Phases 2c and 2d change the fluxes, not the on set; the next ftINIT step reads them.
        held = (_min_abs_flux(opt, prob, indicators, flux_terms, time_limit, solve, tied)
                if _pin_fluxes and any(score < 0 for _, score in indicators.values())
                else None)
        if held is not None:
            abs_expr, total, free_sign, flux_res = held
            fluxes = _read_solution(flux_res.values)[1]
            direction_res = _min_backward_flux(opt, prob, flux_terms, abs_expr, total, free_sign,
                                               rank_key, time_limit, solve, flux_res)
            if direction_res is not None:
                fluxes = _read_solution(direction_res.values)[1]

    kept = free_or_essential | on
    deleted = [r.id for r in model.reactions if r.id not in kept]

    out = model.copy()
    out.remove_reactions(deleted, remove_orphans=True)
    return FtInitResult(out, sorted(kept), sorted(deleted), fluxes,
                        primary_obj, on_reactions=on,
                        achieved_gap=_achieved, status=_status)


def _usable(res: MilpResult) -> bool:
    """Whether ``res`` holds a solution to read.

    A MILP can finish at the time limit without an incumbent, so a ``time_limit`` status is
    accepted only together with an objective value. The objective value, not the variable
    values, marks a solution: a problem without variables has an empty set of values.
    """
    return res.status in ("optimal", "feasible", "time_limit") and res.objective is not None


def _resolve_ties(opt, prob, obj_expr, indicators, primary, time_limit, rank_key, solve,
                  primary_res) -> MilpResult | None:
    """Pin ftINIT's degenerate optimum to a single, reproducible solution (on ``opt``).

    Many reaction subsets reach the same score optimum of the ftINIT MILP, and the solver
    returns one of them. The choice is reproducible for a fixed solver build and seed, and can
    change with the Gurobi version, the platform or the seed.

    The function runs a lexicographic phase 2 that holds the score objective at its optimum
    with a floor constraint: first it minimises the count of kept removable reactions (the
    sparsest optimum), then, among the sparsest, their summed id rank (lower ids preferred;
    ``rank_key`` maps a reaction id to the key by which it is ranked). The result is a stable,
    near-unique optimum independent of seed and solver version when both phases converge;
    see the caveat below. ``opt`` is left holding the phase-2 solution, which the caller reads
    for the "on" set and fluxes; the reported objective stays the phase-1 ``primary`` value.

    Only the negative-score reactions carry a true 0/1 "keep" binary (the positive
    indicators are continuous and pinned near 1 by the score objective), so the two phases
    run over those. Their count and id sum are integers, so an absolute gap below 1 (0.4) proves
    the optimum of each phase. These phases resolve the
    choice among removable reactions, which is the seed-dependent degeneracy. The flux
    distribution, which the staged schedule reads for the forced directions and the
    ``ess_force`` clamp of the next step, is pinned afterwards by :func:`_min_abs_flux`.

    Caveat: the phases can exhaust ``time_limit``, in which case the incumbent adopted is an
    unproven tie-break. It does not guarantee a unique result. A warning is issued when this
    happens. The `ftINIT reproducibility study
    <https://github.com/CompMetEng/raven-docs/blob/main/docs/parameter-tuning/studies/ftinit-determinism.md>`_
    on raven-docs measures the spread between seeds with and without the tie-break.

    ``solve(**settings)`` solves ``opt`` with the settings of the primary solve and the given
    changes, and ``primary_res`` is the result of the primary solve.

    Returns the result of the last phase if phase 2 produced a usable solution (the caller then
    reads the resolved "on" set and fluxes from it), ``None`` if it did not converge to an
    incumbent (the caller keeps the phase-1 optimum). It never fails the extraction.
    """
    binaries = {rid: ind for rid, (ind, score) in indicators.items() if score < 0}
    if not binaries:  # only positive / free reactions: no removable tie to resolve
        return primary_res
    tol = max(abs(primary) * 1e-7, 1e-7)
    opt.add(prob.Constraint(obj_expr, lb=primary - tol, name="_canon_obj_floor"))
    count = add([mul([Real(1.0), ind]) for ind in binaries.values()])
    unproven: list[str] = []

    def _phase(objective, label: str) -> MilpResult | None:
        opt.objective = objective
        # The objective is an integer: an absolute gap below 1 proves it cheaply. The time limit
        # is a fraction of the primary solve's own budget, not the full amount again; see
        # _TIE_BREAK_TIME_FRACTION.
        phase_limit = (max(1, int(time_limit * _TIE_BREAK_TIME_FRACTION))
                       if time_limit is not None else None)
        r = solve(mip_gap=0.0, mip_gap_abs=0.4, time_limit=phase_limit)
        _dbg(f"[ftinit] tie-break {label}: status={r.status} obj={r.objective}")
        # A phase that ends at the time limit still holds an incumbent, and adopting it
        # means the tie-break is itself an arbitrary within-gap pick — the very thing this
        # function exists to remove. It is still adopted (it measurably reduces the spread)
        # but it is *recorded*, so "resolve_ties=True" cannot silently mean "tried, failed".
        if r.status == "time_limit":
            unproven.append(label)
        return r if _usable(r) else None

    # Phase 2a — parsimony: the fewest kept removable reactions.
    parsimony = _phase(prob.Objective(count, direction="min"), "phase2a-parsimony")
    if parsimony is None:
        return None
    # A timed-out phase can report a non-finite objective. ``inf + 0.5`` is still ``inf``,
    # which would make the cap below vacuous and silently switch the parsimony pin off, so
    # cap on the incumbent's actual count instead.
    kmin = parsimony.objective
    if kmin is None or not math.isfinite(kmin):
        kmin = float(sum(1 for ind in binaries.values()
                         if parsimony.values.get(ind.name, 0.0) >= 0.5))
        unproven.append("phase2a-objective-not-finite")
    # Phase 2b — among the sparsest, prefer lower reaction ids (deterministic tie-break).
    opt.add(prob.Constraint(count, ub=kmin + 0.5, name="_canon_count_cap"))
    ranks = {rid: i for i, rid in enumerate(sorted(binaries, key=rank_key))}
    idsum = add([mul([Real(float(1 + ranks[rid])), ind]) for rid, ind in binaries.items()])
    idrank = _phase(prob.Objective(idsum, direction="min"), "phase2b-idrank")
    if idrank is not None and unproven:
        warnings.warn(
            f"ftINIT tie resolution did not converge ({', '.join(unproven)}): the "
            "selection among equally score-optimal solutions is itself an unproven "
            "incumbent, so resolve_ties=True has reduced but not removed the "
            "run-to-run spread. Raise time_limit for a proven tie-break. See the "
            "ftINIT reproducibility study on raven-docs "
            "(docs/parameter-tuning/studies/ftinit-determinism.md).",
            stacklevel=3,
        )
    return idrank


def _min_abs_flux(opt, prob, indicators, flux_terms, time_limit, solve, previous):
    """Phase 2c of ``resolve_ties``: the least total absolute flux for the tie-broken on set.

    Phases 2a and 2b fix which reactions are on and leave the flux distribution free, and the
    staged schedule reads that distribution: the next step forces a reversible reaction in
    the direction of its flux and at ``min(0.99·|flux|, force_on)``. This phase holds the
    on/off state of every indicator (a binary at its value; a continuous indicator that is
    on keeps at least its value, one that is off at most its value) and minimises
    ``Σ|v|`` over all reactions. The flux read-out then comes from a minimal-flux solution
    and not from the vertex the solver happened to reach. The directions of reversible scored
    reactions stay free, so the phase is a MILP; it stops at a relative or absolute gap of
    1e-6, with the full ``time_limit`` as its budget (as RAVEN's phase 2c).

    ``previous`` is the result of the preceding solve, which holds the indicator values to
    keep, and ``solve(**settings)`` solves ``opt``, as in :func:`_resolve_ties`.

    Returns ``(abs_expr, total, free_sign, result)`` if it produced a usable solution (the
    caller then reads its fluxes from ``result``): the ``Σ|v|`` expression, its value, the ids
    of the reactions whose flux can take either sign and the solve result. Returns ``None`` otherwise, with a
    ``phase2c-minflux`` warning (the caller keeps the phase-2b fluxes). It never fails the
    extraction; a phase ending at the time limit is adopted with a warning.
    """
    values = [(ind, previous.values.get(ind.name, 0.0)) for ind, _ in indicators.values()]
    for ind, val in values:
        if ind.type == "binary":
            ind.set_bounds(round(val), round(val))
        elif val >= 0.5:
            ind.lb = min(max(val, 0.0), 1.0)
        else:
            ind.ub = min(max(val, 0.0), 1.0)
    abs_terms, extra, free_sign = [], [], []
    for rid, terms in flux_terms.items():
        if len(terms) == 1 and terms[0][0].lb is not None and terms[0][0].lb >= 0:
            abs_terms.append(mul([Real(terms[0][1]), terms[0][0]]))
        elif len(terms) == 1 and terms[0][0].ub is not None and terms[0][0].ub <= 0:
            abs_terms.append(mul([Real(-terms[0][1]), terms[0][0]]))
        else:
            net = add([mul([Real(sign), var]) for var, sign in terms])
            t = prob.Variable(f"_abs_{rid}", lb=0.0)
            extra += [t, prob.Constraint(t - net, lb=0.0, name=f"_absp_{rid}"),
                      prob.Constraint(t + net, lb=0.0, name=f"_absn_{rid}")]
            abs_terms.append(t)
            free_sign.append(rid)
    opt.add(extra)
    abs_expr = add(abs_terms)
    opt.objective = prob.Objective(abs_expr, direction="min")
    res = solve(mip_gap=1e-6, mip_gap_abs=1e-6,
                time_limit=max(1, int(time_limit)) if time_limit is not None else None)
    _dbg(f"[ftinit] tie-break phase2c-minflux: status={res.status} obj={res.objective}")
    if res.status == "time_limit":
        warnings.warn(
            "ftINIT minimal-flux phase (resolve_ties) stopped at the time limit: the flux "
            "distribution, and hence the next step's forced directions, is an unproven "
            "incumbent. Raise time_limit for a proven minimal-flux solution.",
            stacklevel=3,
        )
    if _usable(res):
        return abs_expr, float(res.objective), free_sign, res
    warnings.warn(
        "ftINIT minimal-flux phase (resolve_ties) found no solution (phase2c-minflux): "
        "the fluxes, and hence the next step's forced directions, stay those of the "
        "tie-broken on/off state.",
        stacklevel=3,
    )
    return None


def _min_backward_flux(opt, prob, flux_terms, abs_expr, total, free_sign, rank_key,
                       time_limit, solve, previous) -> MilpResult | None:
    """Phase 2d of ``resolve_ties``: fix the directions left open by the minimal total flux.

    Phase 2c can leave the direction of a flux free when two directions carry the same total
    flux, for example a pair of reversible reactions that close a loop in either direction.
    This phase keeps the on/off state of phase 2c, holds ``Σ|v|`` at most at its phase-2c
    value plus ``max(1e-7·Σ|v|, 1e-6)``, and minimises ``Σ w·max(0, -v)`` over the reactions
    whose flux can take either sign. The weight is the reaction's id rank from the end:
    sorted by ``rank_key``, the first of ``n`` reactions gets ``n`` and the last ``1``, so a
    reaction with a lower id prefers its forward direction. On Gurobi the phase-2c solution is
    the MIP start, because the tight cap on ``Σ|v|`` limits the first solutions that the
    solver's heuristics can find. The phase stops at a relative or absolute gap of 1e-6, with
    the full ``time_limit`` as its budget.

    ``previous`` is the result of phase 2c and ``solve(**settings)`` solves ``opt``, as in
    :func:`_resolve_ties`.

    Returns the result if it produced a usable solution (the caller then reads its fluxes),
    ``None`` otherwise (the caller keeps the phase-2c fluxes), with a
    ``phase2d-direction`` warning when the solve found nothing. It never fails the
    extraction; a phase ending at the time limit is adopted with a warning.
    """
    if not free_sign:
        return None
    start = previous.values if previous.backend == "gurobi" else {}
    tol = max(abs(total) * 1e-7, 1e-6)
    n = len(free_sign)
    weight = {rid: float(n - i) for i, rid in enumerate(sorted(free_sign, key=rank_key))}
    extra, bwd_terms = [prob.Constraint(abs_expr, ub=total + tol, name="_minflux_cap")], []
    for rid in free_sign:
        net = add([mul([Real(sign), var]) for var, sign in flux_terms[rid]])
        b = prob.Variable(f"_bwd_{rid}", lb=0.0)
        extra += [b, prob.Constraint(b + net, lb=0.0, name=f"_bwdc_{rid}")]
        bwd_terms.append(mul([Real(weight[rid]), b]))
    opt.add(extra)
    opt.objective = prob.Objective(add(bwd_terms), direction="min")
    if start:
        opt.update()
        grb = opt.problem
        grb.update()
        for name, val in start.items():
            grb.getVarByName(name).Start = val
        for rid in free_sign:
            net = sum(sign * start[var.name] for var, sign in flux_terms[rid])
            grb.getVarByName(f"_bwd_{rid}").Start = max(0.0, -net)
    res = solve(mip_gap=1e-6, mip_gap_abs=1e-6,
                time_limit=max(1, int(time_limit)) if time_limit is not None else None)
    _dbg(f"[ftinit] tie-break phase2d-direction: status={res.status} obj={res.objective}")
    if res.status == "time_limit":
        warnings.warn(
            "ftINIT direction phase (resolve_ties) stopped at the time limit: the "
            "directions of fluxes that carry the same total flux either way, and hence the "
            "next step's forced directions, are an unproven incumbent. Raise time_limit "
            "for a proven solution.",
            stacklevel=3,
        )
    if not _usable(res):
        warnings.warn(
            "ftINIT direction phase (resolve_ties) found no solution (phase2d-direction): "
            "the fluxes stay those of the minimal-flux phase.",
            stacklevel=3,
        )
        return None
    return res


def _nudge_scores(rxn_scores: Mapping[str, float]) -> dict[str, float]:
    """Set scores near zero to -0.1 or 0.1 (RAVEN ``ftINIT.m:160-161``).

    Scores in ``(-0.1, 0]`` become ``-0.1`` and scores in ``(0, 0.1)`` become ``0.1``, because
    near-zero scores cause numerical problems in the MILP. Exactly-zero scores become ``-0.1``
    (scored, removable) here; ignore-masked reactions are set back to 0 afterwards by
    :func:`group_rxn_scores`.
    """
    nudged: dict[str, float] = {}
    for rid, s in rxn_scores.items():
        if -0.1 < s <= 0:
            s = -0.1
        elif 0 < s < 0.1:
            s = 0.1
        nudged[rid] = s
    return nudged


def _metabolomics_producers(prep, metabolomics: Iterable[str]) -> dict[str, set[str]]:
    """Map each detected metabolite name to its producer reactions in the (merged) id space of
    ``prep.min_model``.

    A producer is any ``prep.ref_model`` reaction with a positive stoichiometric
    coefficient for a metabolite of that name, or any reversible reaction with a
    negative one (a producer when run in reverse). The bounds of the reaction have to allow the
    direction, as in RAVEN's ``ftINIT``. Matching is by metabolite name (case-insensitive), not id,
    and unions across every metabolite that shares the name (for example the same compound in
    several compartments), which is also RAVEN's rule. A merged reaction counts as a producer
    if any of its original members is one.

    Warns (does not raise) for a name that matches no metabolite at all. A name that matches
    a metabolite with no producer gives no warning.
    """
    ref = prep.ref_model
    by_name: dict[str, list] = {}
    for m in ref.metabolites:
        by_name.setdefault(m.name.upper(), []).append(m)

    group_of = prep.group_of
    members_of_group: dict[int, list[str]] = {}
    for rid, gid in zip(prep.orig_rxn_ids, prep.group_ids, strict=True):
        if gid:
            members_of_group.setdefault(gid, []).append(rid)

    result: dict[str, set[str]] = {}
    for name in metabolomics:
        mets = by_name.get(name.upper())
        if not mets:
            warnings.warn(
                f"metabolomics metabolite {name!r} matched no metabolite in this "
                "template by name; it will have no effect on this build.",
                stacklevel=2,
            )
            continue
        producer_orig_ids: set[str] = set()
        for met in mets:
            for rxn in met.reactions:
                coeff = rxn.get_coefficient(met.id)
                if (coeff > 0 and rxn.upper_bound > 0) or (coeff < 0 and rxn.lower_bound < 0):
                    producer_orig_ids.add(rxn.id)
        matched: set[str] = set()
        for r in prep.min_model.reactions:
            gid = group_of.get(r.id, 0)
            members = members_of_group.get(gid, [r.id]) if gid else [r.id]
            if not producer_orig_ids.isdisjoint(members):
                matched.add(r.id)
        result[name] = matched
    return result


def _solve_step(
    min_model, scores, step, *, essential, directions, ess_force, force_on, big_m,
    mip_gap, mip_gap_abs, time_limit, prove_abs_gap=None, resolve_ties=False,
    rank_keys=None, pin_fluxes=True, metabolomics=None, prod_weight=0.5,
    seed=_EXTRACT_SEED, threads=_EXTRACT_THREADS,
    feas_tol=_EXTRACT_TOL, opt_tol=_EXTRACT_TOL, int_feas_tol=_EXTRACT_TOL,
    presolve=_EXTRACT_PRESOLVE, backend=None,
) -> FtInitResult:
    """Solve one ftINIT step, following RAVEN's multi-run gap-escalation schedule.

    RAVEN (``ftINIT.m:227-283``) runs a step up to ``len(step.milp_runs)`` times: run 1 at
    a flat relative gap, and each later run at ``max(run mip_gap, abs_gap/|obj|)`` (capped at
    1), which is the absolute gap made relative and is safe when the objective of the step is
    near zero. The runs stop as soon as the achieved gap of the previous run meets the target
    of the next (looser) run. A caller ``time_limit`` caps the time limit of each run. With no
    schedule (``step.milp_runs`` empty, as in an ad-hoc step) the step is a single solve at the
    caller's gap. With ``prove_abs_gap`` the step is a single solve proven to that absolute
    gap.

    A run without a usable solution (the first run of the last step has 5 s) is followed by the
    next run; the error of the last run is raised when no run has a solution. ``gap_met`` of the
    result says whether the schedule accepts the gap that was reached. RAVEN raises an error
    otherwise; here the solution is returned and :func:`ftinit` warns.
    """
    def _run(mg, mga, tl, prove=None):
        return run_ftinit(
            min_model, scores, essential_rxns=essential, essential_directions=directions,
            essential_force=ess_force, allow_excretion=step.allow_met_secr,
            rem_pos_rev=step.pos_rev_off, ignore_mets=step.mets_to_ignore,
            force_on=force_on, force_on_ess=force_on, big_m=big_m,
            mip_gap=mg, mip_gap_abs=mga, time_limit=tl,
            prove_abs_gap=prove, resolve_ties=resolve_ties, rank_keys=rank_keys,
            _pin_fluxes=pin_fluxes,
            metabolomics=metabolomics, prod_weight=prod_weight,
            seed=seed, threads=threads, feas_tol=feas_tol, opt_tol=opt_tol,
            int_feas_tol=int_feas_tol, presolve=presolve, backend=backend,
        )

    if prove_abs_gap is not None:
        # One solve per step proven to a fixed absolute gap, bypassing RAVEN's loose
        # relative escalation — whose final near-zero-objective run otherwise accepts an
        # arbitrary within-gap incumbent. Trades runtime for a well-defined optimum (pairs
        # naturally with ``resolve_ties``).
        return _run(None, None, time_limit, prove=prove_abs_gap)

    if not step.milp_runs:
        return _run(mip_gap, mip_gap_abs, time_limit)

    res: FtInitResult | None = None
    error: OptimizationError | None = None
    for i, run in enumerate(step.milp_runs):
        target = run["mip_gap"]
        tl = run["time_limit"] if time_limit is None else min(run["time_limit"], time_limit)
        if res is not None:
            # RAVEN: near-zero objective → abs_gap/|obj| blows up → accept any incumbent.
            target = (min(max(run["mip_gap"], run["abs_gap"] / abs(res.objective)), 1.0)
                      if res.objective else 1.0)
            if _gap_within(res, target):
                return replace(res, gap_met=True)
        try:
            res = _run(target, None, tl)
        except OptimizationError as err:
            error = err
            _dbg(f"[ftinit] run {i + 1} of the step has no solution: {err}")
    if res is None:
        assert error is not None  # milp_runs is non-empty here
        raise error
    return replace(res, gap_met=_gap_within(res, target))


def _gap_within(res: FtInitResult, target: float) -> bool:
    """Whether ``res`` is within the relative gap ``target``; a backend that reports no gap
    (GLPK) meets it with an optimal status."""
    if res.achieved_gap is None:
        return res.status == "optimal"
    return res.achieved_gap <= target


def ftinit(
    prep,
    tissue: str | None = None,
    celltype: str | None = None,
    hpa: HPAData | None = None,
    *,
    transcr: TranscrData | HPARnaData | None = None,
    rxn_scores: Mapping[str, float] | None = None,
    gene_scores: Mapping[str, float] | None = None,
    remove_genes: bool = True,
    use_scores_for_tasks: bool = True,
    no_gene_score: float = -2.0,
    isozyme_scoring: str = "max",
    complex_scoring: str = "min",
    multiple_cell_scoring: str = "max",
    hpa_level_scores: Mapping[str, float] | None = None,
    data_precedence: str = "gene",
    series: str = "1+1",
    steps=None,
    fill_gaps: bool = True,
    metabolomics: Iterable[str] | None = None,
    prod_weight: float = 5.0,
    force_on: float = _FORCE_ON,
    big_m: float = _BIG_M,
    mip_gap: float | None = None,
    mip_gap_abs: float | None = 10.0,
    time_limit: float | None = None,
    prove_abs_gap: float | None = None,
    resolve_ties: bool = False,
    seed: int = _EXTRACT_SEED,
    threads: int = _EXTRACT_THREADS,
    feas_tol: float = _EXTRACT_TOL,
    opt_tol: float = _EXTRACT_TOL,
    int_feas_tol: float = _EXTRACT_TOL,
    presolve: int = _EXTRACT_PRESOLVE,
    backend: str | None = None,
    verbose: bool = False,
) -> cobra.Model:
    """Run the full ftINIT pipeline on ``prep`` and return the context-specific model.

    Like RAVEN's ``ftINIT(prepData, tissue, celltype, hpaData, 'transcrData', ...)``, the scores
    come from ``hpa``, ``transcr`` or both for ``tissue`` (and ``celltype``) on the reference
    model, by :func:`score_for_init`. Alternatively pass ``rxn_scores`` and no data. Each step
    regroups the scores under its ``ignore_mask``, fixes the reactions turned on by earlier
    steps as essential (in their flux direction) when the step uses ``'essential'``, and
    solves :func:`run_ftinit` on the merged model. Reactions never turned on (and not essential
    or left-in) are removed from the reference model; exchange reactions are always kept (RAVEN
    re-adds them). Merged reactions that cancel out, such as an isolated loop, are not in the MILP:
    they are kept when the sum of their scores is not negative, a reaction that the last step
    ignores counting as 0, as in RAVEN.

    If ``fill_gaps`` and ``prep`` carries tasks, reactions are added back to make the tasks
    feasible (:func:`raven_toolbox.init.fill_tasks`); tasks with ``should_fail`` are skipped and
    a task that cannot be gap-filled stays infeasible, with a warning. When ``remove_genes`` is
    true and gene scores exist (given as ``gene_scores`` or derived from the data),
    negative-scoring genes are pruned from the GPRs at the end
    (:func:`raven_toolbox.init.remove_low_score_genes`). The pruning aggregates with its own
    defaults (``"max"`` for isozymes, ``"min"`` for complexes), whatever ``isozyme_scoring`` and
    ``complex_scoring`` are; RAVEN ``ftINIT`` calls ``removeLowScoreGenes`` without options too.

    An essential reaction is forced to carry ``min(0.99·|carried flux|, force_on)`` in the
    forced direction, with ``force_on`` (default 0.1). The carried flux of every reaction
    starts at ``force_on`` and is replaced by the flux of each step after it is solved. This
    holds for the permanent (prep) essentials too. The per-reaction ``essential_force`` of
    :func:`run_ftinit` sets the forced magnitude.

    Parameters
    ----------
    prep : raven_toolbox.init.PrepData
        The preprocessed template model.
    tissue : str or None
        Tissue to score for, matched case-insensitively. It is required when scoring from
        ``hpa`` or ``transcr`` and unused with ``rxn_scores``. A ``ValueError`` is raised when
        it is None and ``rxn_scores`` is None.
    celltype : str or None
        Cell type to score for within ``tissue``, matched case-insensitively. The default None
        does not restrict the cell type.
    hpa : HPAData or None
        Protein-level data. It is passed to :func:`score_for_init`. A ``ValueError`` is raised
        when ``rxn_scores`` is given together with ``hpa`` or ``transcr``.
    transcr : TranscrData or HPARnaData or None
        Expression data. It is passed to :func:`score_for_init`.
    rxn_scores : Mapping[str, float] or None
        Original reaction id to score. When given, no scoring from data takes place, and
        ``gene_scores`` gives the gene scores for the final pruning.
    gene_scores : Mapping[str, float] or None
        Gene scores for the final pruning. They are used only when ``rxn_scores`` is given;
        otherwise the gene scores come from :func:`score_for_init`.
    remove_genes : bool
        When True (default) and gene scores exist, low-score genes are pruned from the GPRs.
    use_scores_for_tasks : bool
        When True (default), the cost of the reactions added for the tasks is set from the
        reaction scores. When False, :func:`raven_toolbox.init.fill_tasks` gets no scores.
    no_gene_score : float
        Score of a reaction without gene scores. The default is -2.0. It is passed to
        :func:`score_for_init`.
    isozyme_scoring : str
        How the scores of OR alternatives in a GPR are combined: ``"min"``, ``"max"``,
        ``"median"`` or ``"average"``. The default is ``"max"``. It is passed to
        :func:`score_for_init`.
    complex_scoring : str
        How the scores of AND subunits in a GPR are combined, with the same values as
        ``isozyme_scoring``. The default is ``"min"``.
    multiple_cell_scoring : str
        How the data of several cell types or samples that match ``tissue`` are combined:
        ``"max"`` or ``"average"``. The default is ``"max"``.
    hpa_level_scores : Mapping[str, float] or None
        Maps an HPA expression level name to its score, compared case-insensitively. The default
        None uses RAVEN's ``hpaLevelScores``.
    data_precedence : str
        ``"gene"`` (default) lets an HPA gene score replace an expression score of the same
        gene. ``"reaction"`` scores a reaction from HPA alone if any of its genes has an HPA
        score and from expression otherwise.
    series : str
        Names the staged schedule to run (see :func:`get_init_steps` for what each option
        changes). The default is ``'1+1'``. It is unused when ``steps`` is given.
    steps : list of InitStep or None
        A custom schedule, used in place of the one that ``series`` names. The default None
        uses ``get_init_steps(series)``.
    fill_gaps : bool
        When True (default) and ``prep`` carries tasks, reactions are added back to make the
        tasks feasible. Tasks with ``should_fail`` are skipped, and a task that cannot be
        gap-filled stays infeasible and gives a warning.
    metabolomics : Iterable[str] or None
        A list of detected metabolite names (case-insensitive, ``prep.ref_model`` metabolite
        names, matched and unioned across every metabolite sharing that name, for example the
        same compound in several compartments). Each is resolved once, before the step loop,
        into its producer reactions (translated through the merge groups, because the linear
        merge collapses them into combined reactions) and rewarded ``prod_weight`` in the
        objective of every step when any producer is on. The ``metabolomics`` entry of
        :func:`run_ftinit` gives the MILP mechanics and its one caveat (the bonus checks that a
        producer is "on", not that the metabolite is net-produced through it). A name that
        matches no metabolite in ``prep.ref_model`` gives a warning. Ported from RAVEN 3's
        ``ftINITInternalAlg``. The default None adds no metabolomics terms.
    prod_weight : float
        Reward per detected metabolite in the objective of every step. The default is 5.0, the
        value that RAVEN's ``ftINIT`` uses. It is unused when ``metabolomics`` is not given.
    force_on : float
        The flux that a reaction needs to count as "on", and the initial carried flux of every
        reaction. The default is 0.1.
    big_m : float
        Cap on the big-M of each scored reaction, which is otherwise its flux capacity. The
        default is 1000 (RAVEN's ``bigMCap``). See :func:`run_ftinit` and the module docstring.
    mip_gap : float or None
        Relative MIP gap for a step without a run schedule. A step with a schedule (every named
        series, including ``full``) uses the gaps of its own runs (``full``: one run at 0.0004
        and 10000 s). The default None leaves the solver default.
    mip_gap_abs : float or None
        Absolute gap, made relative to the objective, for a step without a run schedule; the
        default is 10.0. A step with a schedule uses the gaps of its own runs. On genome-scale
        models, the gaps and the time limit determine whether the MILP is tractable; the `INIT
        parameter calibration study
        <https://github.com/CompMetEng/raven-docs/blob/main/docs/parameter-tuning/studies/init-param-calibration.md>`_
        on raven-docs gives the calibration table. Neither gap applies when ``prove_abs_gap``
        is set.
    time_limit : float or None
        Caps the time limit of each run of every step, scheduled or not, in seconds. The
        default None applies the time limit of each scheduled run, or no limit for a step
        without a schedule. With ``prove_abs_gap`` set, the schedule is not read and the single
        solve of each step gets this value, so None sets no limit. The gap-fill of the tasks
        uses RAVEN's fixed per-task limit and ignores it.
    prove_abs_gap : float or None
        Opt-in; the default None gives RAVEN's behaviour. When set, replaces the loose
        relative-gap escalation with a single solve per step proven to this fixed absolute
        gap, so the kept-set objective is optimal at any scale and not an arbitrary within-gap
        incumbent. It changes which optimum is returned and not its score; the alternative
        optima are equally consistent with the expression data. A larger value stops the
        solve at a larger distance from the proven optimum. The flux phases of ``resolve_ties``
        can reach ``time_limit`` and are then adopted as unproven incumbents. The `ftINIT
        reproducibility study
        <https://github.com/CompMetEng/raven-docs/blob/main/docs/parameter-tuning/studies/ftinit-determinism.md>`_
        on raven-docs sweeps this setting and reports the run times.
    resolve_ties : bool
        Opt-in; the default False gives RAVEN's behaviour. It reduces the arbitrariness of the
        tie-break in the degenerate MILP and gives a more parsimonious and more reproducible
        extracted model. It changes which optimum is returned and not its score. It adds a
        lexicographic phase 2 that selects the sparsest (then lowest-id) optimum, so the solver
        does not make the degenerate choice. It applies to each extraction step and to the task
        gap-fill. In each extraction step it then takes the fluxes from the least-total-flux
        solution for that on set, so the directions and forced magnitudes that the next step
        reads from them do not depend on the solver's vertex either; among those, it prefers
        the forward direction of the lower-ranked reaction, a merged reaction being ranked by
        the member with the smallest original id. The last step, whose fluxes no step reads,
        skips these flux phases. A step whose primary solve stops at ``time_limit`` keeps its
        primary solution without any of these phases.
    seed : int
        Seed of the solver (default 1234), forwarded to every step. RAVEN's ``ftINIT`` uses 1 in
        the first run of a step and 1234 in the later ones.
    threads : int
        Gurobi's ``Threads`` (default 1, RAVEN's value), forwarded to every step. More than one
        thread makes the result depend on thread timing.
    feas_tol : float
        Gurobi's ``FeasibilityTol`` (default 1e-9, RAVEN's value), forwarded to every step.
    opt_tol : float
        Gurobi's ``OptimalityTol`` (default 1e-9, RAVEN's value), forwarded to every step.
    int_feas_tol : float
        Gurobi's ``IntFeasTol`` (default 1e-9, RAVEN's value), forwarded to every step.
    presolve : int
        Gurobi's ``Presolve`` (default 2, RAVEN's value), forwarded to every step. Other values
        of the tolerances and of ``presolve`` change the optimum returned and the run time.
    backend : {"gurobi", "glpk", "highs"} or None
        The solver that solves the MILP of every step, forwarded to :func:`run_ftinit`. The
        default None follows the optlang interface of the model.
    verbose : bool
        When True, prints one line per staged step and is forwarded to :func:`fill_tasks` for
        per-task gap-fill progress (as RAVEN ``ftINIT``'s console report). The default is False.

    Notes
    -----
    The stability of the extraction under small input changes is a separate property that
    neither ``seed`` nor ``threads`` determines. The `ftINIT reproducibility study
    <https://github.com/CompMetEng/raven-docs/blob/main/docs/parameter-tuning/studies/ftinit-determinism.md>`_
    on raven-docs measures the spread between seeds and the run time for the default
    escalation, for ``resolve_ties`` and for ``resolve_ties`` with ``prove_abs_gap``. The
    tie-break phases of ``resolve_ties`` can exhaust ``time_limit``; the result is then an
    unproven tie-break, not a unique optimum, and a warning is issued.

    When models are compared before and after a curation, an edit applied to the template
    (followed by a new extraction) and the same edit applied to the extracted model are
    different controls: the new extraction contains the re-selection noise of the MILP in
    addition to the effect of the edit, while the edit applied to the extracted model changes
    only the reactions that it touches.
    """
    if rxn_scores is not None:
        if hpa is not None or transcr is not None:
            raise ValueError("pass either rxn_scores or hpa/transcr, not both")
    else:
        if tissue is None:
            raise ValueError("tissue is required when scoring from hpa/transcr")
        rxn_scores, gene_scores = score_for_init(
            prep.ref_model, hpa, transcr, tissue, celltype, no_gene_score=no_gene_score,
            isozyme_scoring=isozyme_scoring, complex_scoring=complex_scoring,
            multiple_cell_scoring=multiple_cell_scoring, hpa_level_scores=hpa_level_scores,
            data_precedence=data_precedence)
    steps = steps if steps is not None else get_init_steps(series)
    min_model, group_of = prep.min_model, prep.group_of
    met_producers = (_metabolomics_producers(prep, metabolomics)
                     if metabolomics is not None else None)

    _check_scores(rxn_scores)
    # RAVEN nudges tiny reaction scores off zero once, before per-step grouping.
    rxn_scores = _nudge_scores(rxn_scores)

    to_zero: set[str] = set()          # reactions without a score in the last step
    turned_on: dict[str, float] = {}   # merged reaction id -> flux (accumulated)
    left_in: set[str] = set()          # merged reactions with score 0 in the last step
    # RAVEN seeds every reaction's "carried flux" at force_on (0.1) and updates it after
    # each step; an essential reaction is forced at min(0.99·|carried flux|, force_on), so
    # it is never forced above what it last carried (ftINIT.m:172,248) — this applies to
    # the permanent (prep) essentials too, not only reactions turned on by a prior step.
    flux_of: dict[str, float] = {r.id: force_on for r in min_model.reactions}
    # resolve_ties ranks a merged reaction by its group's smallest original id, which does
    # not depend on which member names the merged reaction.
    smallest: dict[int, str] = {}
    for rid, gid in zip(prep.orig_rxn_ids, prep.group_ids, strict=True):
        if gid and (gid not in smallest or rid < smallest[gid]):
            smallest[gid] = rid
    rank_keys = {r.id: smallest[group_of[r.id]] for r in min_model.reactions
                 if group_of.get(r.id, 0)}
    n_steps = len(steps)
    for i, step in enumerate(steps):
        if verbose:
            print(f"[ftinit] step {i + 1}/{n_steps}", flush=True)
        to_zero = prep.masks.ignored(step.ignore_mask)
        scores = group_rxn_scores(min_model, rxn_scores, prep.orig_rxn_ids,
                                  prep.group_ids, to_zero)
        essential = set(prep.essential_rxns)  # pre-oriented forward (default direction)
        directions: dict[str, int] = {}
        if step.how_to_use_prev == "essential":
            for rid, flux in turned_on.items():
                essential.add(rid)
                directions[rid] = 1 if flux >= 0 else -1
        ess_force = {rid: min(abs(flux_of.get(rid, force_on)) * 0.99, force_on)
                     for rid in essential}
        res = _solve_step(
            min_model, scores, step, essential=essential, directions=directions,
            ess_force=ess_force, force_on=force_on, big_m=big_m,
            mip_gap=mip_gap, mip_gap_abs=mip_gap_abs, time_limit=time_limit,
            prove_abs_gap=prove_abs_gap, resolve_ties=resolve_ties, rank_keys=rank_keys,
            # The fluxes of a step set the forced directions of the next one, so the last
            # step skips the flux phases of resolve_ties.
            pin_fluxes=i < n_steps - 1,
            metabolomics=met_producers, prod_weight=prod_weight,
            seed=seed, threads=threads, feas_tol=feas_tol, opt_tol=opt_tol,
            int_feas_tol=int_feas_tol, presolve=presolve, backend=backend,
        )
        if res.status == "time_limit" and not res.gap_met:
            # The step reached its time limit before its gap, so the kept set is the incumbent
            # that the search held and not a proven optimum. RAVEN raises an error here.
            warnings.warn(
                f"ftINIT step {i + 1} hit its time limit with an unproven "
                f"MIP gap ({res.achieved_gap}); its kept reactions are an arbitrary "
                "incumbent among the near-optimal solutions and may differ across "
                "solver builds. Raise time_limit, or use resolve_ties=True to pin the "
                "selection. See the ftINIT reproducibility study on raven-docs "
                "(docs/parameter-tuning/studies/ftinit-determinism.md).",
                stacklevel=2,
            )
        for rid in res.on_reactions:
            turned_on[rid] = res.fluxes[rid]
        flux_of.update(res.fluxes)  # carry this step's fluxes into the next
        left_in = {rid for rid, s in scores.items() if s == 0.0}

    # Merged reactions to keep: turned on + permanently essential + left-in (score 0).
    kept_min = set(turned_on) | set(prep.essential_rxns) | left_in
    deleted_min = [r.id for r in min_model.reactions if r.id not in kept_min]

    # Map deleted merged reactions back to all originals in their groups.
    removed_groups = {group_of[rid] for rid in deleted_min if group_of[rid] != 0}
    to_remove = {o for o in prep.orig_rxn_ids if group_of[o] and group_of[o] in removed_groups}
    to_remove |= {rid for rid in deleted_min if group_of[rid] == 0}  # unmerged
    # A group that forms an isolated loop cancels out in the merge, so the MILP does not decide on
    # it. It is removed when the sum of its scores in the last step is negative.
    in_min_model = {group_of[r.id] for r in min_model.reactions}
    loops: dict[int, list[str]] = {}
    for rid, gid in zip(prep.orig_rxn_ids, prep.group_ids, strict=True):
        if gid and gid not in in_min_model:
            loops.setdefault(gid, []).append(rid)
    for loop in loops.values():
        if sum(rxn_scores.get(rid, 0.0) for rid in loop if rid not in to_zero) < 0:
            to_remove.update(loop)
    # Keep the surviving originals plus all exchange reactions (always re-added).
    final_kept = (set(prep.orig_rxn_ids) - to_remove) | prep.masks.exchange

    # ref_model carries the template's bounds and directions, so the output does too.
    out = prep.ref_model.copy()
    out.remove_reactions([r.id for r in out.reactions if r.id not in final_kept])

    if fill_gaps and prep.tasks:  # add reactions back so every task is feasible
        if verbose:
            print(f"[ftinit] gap-filling {len(prep.tasks)} task(s)", flush=True)
        # The gap-fill MILP is its own problem (RAVEN ftINITFillGaps); it uses RAVEN's
        # fixed per-task 300 s limit and seed, not the main extraction's time_limit.
        # mutate_in_place=True: `out` is this function's own disposable copy of
        # prep.ref_model, not exposed anywhere else, so fill_tasks gap-filling it directly
        # skips a second full copy of the same (genome-scale) model.
        out = fill_tasks(out, prep.ref_model, prep.tasks, rxn_scores=rxn_scores if use_scores_for_tasks else None,
                         resolve_ties=resolve_ties, mutate_in_place=True,
                         verbose=verbose).model
    # The metabolites that the tasks use stay in the model without a reaction, as in RAVEN, so that
    # check_tasks finds them.
    out.remove_metabolites([m for m in out.metabolites
                            if not m.reactions and m.id not in prep.essential_mets_for_tasks])
    # removeReactions(..., true, true) also drops every gene that has no reaction left, also
    # one that had none in the reference model (prep_init_model with simplify=False keeps those).
    for gene in [g for g in out.genes if not g.reactions]:
        out.genes.remove(gene)
    if remove_genes and gene_scores is not None:   # prune negative-scoring genes from the GPRs
        out, _ = remove_low_score_genes(out, gene_scores)
    return out
