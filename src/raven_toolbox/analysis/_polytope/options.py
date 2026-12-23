"""Options of the sampler (``default_options.m``)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

__all__ = ["Options", "default_options"]


@dataclass
class DynamicStepSizeOptions:
    max_consecutive_bad_step: int = 10
    target_ode_step: int = 10
    shrink_factor: float = 1.1
    min_step_size: float = 0.001
    warm_up_step: float = 10  # in effective steps


@dataclass
class MixingTimeEstimatorOptions:
    # the mixing time is estimated when the average accepted step is
    # initial_step * step_multiplier ** k for k = 1, 2, ...
    initial_step: float = 20  # in effective steps
    step_multiplier: float = 2


@dataclass
class MemoryStorageOptions:
    max_records_per_independent_sample: int = 20
    memory_limit: float = 4 * 1024 * 1024 * 1024  # roughly 4 GB per chain group, not accurate
    thin_output: bool = True


@dataclass
class PresolveOptions:
    run_simplify: bool = True
    ipm_max_iter: int = 200
    ipm_dual_tol: float = 1e-12
    ipm_distance_tol: float = 1e-12  # a constraint is tight if the distance to it is below this
    split_dense_cols: int = 30
    remove_fixed_variables_tol: float = 1e-12


@dataclass
class Options:
    """Options of :func:`~raven_toolbox.analysis._polytope.sampler.sample`, with the defaults of the MATLAB package."""

    seed: int | None = None
    n_workers: int = 1

    # linear system
    n_sketch: int = 0
    solver_threshold: float = 1e-2
    extra_hessian: float = 1e-20
    simd_len: int = 4
    threads: int = 1  # threads of the double-double lanes (OpenMP build only, at most simd_len)
    solver_build: str = "auto"

    # ODE
    max_ode_step: int = 30
    implicit_tol: float = 1e-5

    # termination
    max_time: float = 28800.0
    broadcast_interval: float = 0.5  # seconds between the updates that workers send each other
    max_step: float = math.inf

    # HMC
    effective_step_size: float = 1.0
    inital_step_size: float = 0.2
    freeze_mcmc_after_samples: float = math.inf
    n_remove_initial_samples: int = 10  # draws removed from the start

    # modules, in the order of their steps
    module: tuple[str, ...] = (
        "MixingTimeEstimator", "MemoryStorage", "DynamicRegularizer", "DynamicStepSize", "DynamicWeight",
    )
    dynamic_step_size: DynamicStepSizeOptions = field(default_factory=DynamicStepSizeOptions)
    mixing_time_estimator: MixingTimeEstimatorOptions = field(default_factory=MixingTimeEstimatorOptions)
    memory_storage: MemoryStorageOptions = field(default_factory=MemoryStorageOptions)
    presolve: PresolveOptions = field(default_factory=PresolveOptions)

    # debugging
    raw_output: bool = False  # chains in the coordinates of the sampler, without thinning


def default_options() -> Options:
    """The options of the MATLAB package, with the changes made for RAVEN."""
    return Options()
