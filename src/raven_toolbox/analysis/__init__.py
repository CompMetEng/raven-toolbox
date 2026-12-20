"""Analyses not in cobrapy's core.

* :func:`reporter_metabolites`: Reporter Metabolites (around-metabolite gene-score test).
* :func:`fseof`: Flux Scanning based on Enforced Objective Flux.
* :func:`random_sampling`: flux sampling with CRHMC (default; compiled solver library, ACHR if it
  is not available), ACHR or CHRR MCMC, or the random-objective vertex method, selected via ``method=``.
* :func:`sample_crhmc`: constrained Riemannian Hamiltonian Monte Carlo sampling of the flux space.
* :func:`walk_fluxes` and :class:`FluxWalker`: interactive flux-network navigation.
* :func:`get_min_nr_fluxes`: minimum-cardinality flux distribution (big-M MILP).
* :func:`compare_fluxes`: reactions whose flux changed between two conditions.
* :func:`trace_flux_path`: highest-flux-fraction path between two reactions.
* :func:`get_flux_z` and :func:`analyze_sampling`: significance of flux and expression changes
  between two sampled conditions.
"""
import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from raven_toolbox.analysis.crhmc import CRHMCInfo, sample_crhmc
    from raven_toolbox.analysis.differential_sampling import analyze_sampling, get_flux_z
    from raven_toolbox.analysis.flux_comparison import CompareFluxesResult, compare_fluxes
    from raven_toolbox.analysis.flux_path import (
        TraceFluxPathResult,
        print_flux_path,
        trace_flux_path,
    )
    from raven_toolbox.analysis.flux_sampling import (
        FluxSamplingResult,
        max_volume_ellipsoid,
    )
    from raven_toolbox.analysis.flux_scanning import FSEOFResult, fseof
    from raven_toolbox.analysis.min_flux_count import MinNrFluxesResult, get_min_nr_fluxes
    from raven_toolbox.analysis.reporter import ReporterResult, reporter_metabolites
    from raven_toolbox.analysis.sampling import (
        RandomSamplingResult,
        find_good_reactions,
        random_sampling,
    )
    from raven_toolbox.analysis.walk import (
        FluxWalker,
        MetaboliteGroup,
        NeighborReaction,
        walk_fluxes,
    )

# The submodules are imported when a name is first used: a process that only needs a part of the package
# (a sampler worker) does not import cobra, pandas and all the analyses.
_LAZY = {
    "CRHMCInfo": "raven_toolbox.analysis.crhmc",
    "CompareFluxesResult": "raven_toolbox.analysis.flux_comparison",
    "FSEOFResult": "raven_toolbox.analysis.flux_scanning",
    "FluxSamplingResult": "raven_toolbox.analysis.flux_sampling",
    "FluxWalker": "raven_toolbox.analysis.walk",
    "MetaboliteGroup": "raven_toolbox.analysis.walk",
    "MinNrFluxesResult": "raven_toolbox.analysis.min_flux_count",
    "NeighborReaction": "raven_toolbox.analysis.walk",
    "RandomSamplingResult": "raven_toolbox.analysis.sampling",
    "ReporterResult": "raven_toolbox.analysis.reporter",
    "TraceFluxPathResult": "raven_toolbox.analysis.flux_path",
    "analyze_sampling": "raven_toolbox.analysis.differential_sampling",
    "compare_fluxes": "raven_toolbox.analysis.flux_comparison",
    "find_good_reactions": "raven_toolbox.analysis.sampling",
    "fseof": "raven_toolbox.analysis.flux_scanning",
    "get_flux_z": "raven_toolbox.analysis.differential_sampling",
    "get_min_nr_fluxes": "raven_toolbox.analysis.min_flux_count",
    "max_volume_ellipsoid": "raven_toolbox.analysis.flux_sampling",
    "print_flux_path": "raven_toolbox.analysis.flux_path",
    "random_sampling": "raven_toolbox.analysis.sampling",
    "reporter_metabolites": "raven_toolbox.analysis.reporter",
    "sample_crhmc": "raven_toolbox.analysis.crhmc",
    "trace_flux_path": "raven_toolbox.analysis.flux_path",
    "walk_fluxes": "raven_toolbox.analysis.walk",
}


def __getattr__(name: str) -> Any:
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))


__all__ = [
    "CRHMCInfo",
    "CompareFluxesResult",
    "FSEOFResult",
    "FluxSamplingResult",
    "FluxWalker",
    "MetaboliteGroup",
    "MinNrFluxesResult",
    "NeighborReaction",
    "RandomSamplingResult",
    "ReporterResult",
    "TraceFluxPathResult",
    "analyze_sampling",
    "compare_fluxes",
    "find_good_reactions",
    "fseof",
    "get_flux_z",
    "get_min_nr_fluxes",
    "max_volume_ellipsoid",
    "print_flux_path",
    "random_sampling",
    "reporter_metabolites",
    "sample_crhmc",
    "trace_flux_path",
    "walk_fluxes",
]
