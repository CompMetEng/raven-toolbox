"""Fit stoichiometric parameters (for example maintenance ATP); port of RAVEN's
``fitParameters``.

Fits one or more unknown coefficients in the stoichiometric matrix (for example a
maintenance ATP cost) by nonlinear least squares. For each experimental data point,
a set of reactions is fixed to measured flux values, the model is re-solved, and the
resulting flux at another set of reactions is compared with its measured values. The
fitted parameters minimise the residual sum of squares over all data points.

RAVEN's ``plotFitting`` has no counterpart. The returned ``resulting_fluxes`` hold
the predicted fluxes for plotting against the measurements.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cobra
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from raven_toolbox.utils.solver import optimize_model

__all__ = ["ParameterPosition", "FitParametersResult", "fit_parameters"]


@dataclass(frozen=True)
class ParameterPosition:
    """The model coefficients that one fitted parameter sets.

    Attributes
    ----------
    entries:
        ``(reaction_id, metabolite_id)`` pairs whose coefficient is set from this
        parameter.
    negative:
        Per entry, whether the coefficient is ``-parameter`` (consumption) or
        ``+parameter`` (production). Same length and order as ``entries``.
    """

    entries: tuple[tuple[str, str], ...]
    negative: tuple[bool, ...]

    def __post_init__(self) -> None:
        if len(self.entries) != len(self.negative):
            raise ValueError("entries and negative must have the same length.")


@dataclass
class FitParametersResult:
    """Result of a :func:`fit_parameters` call.

    Parameters
    ----------
    parameters:
        Fitted parameter magnitudes, same order as ``parameter_positions``.
        Always non-negative; the sign of each coefficient comes from
        :attr:`ParameterPosition.negative`.
    fitness_score:
        The residual sum of squares at the fitted parameters.
    success:
        Whether the optimiser reports convergence
        (``scipy.optimize.OptimizeResult.success``). RAVEN's ``exitFlag``
        (the ``fminsearch`` codes 1, 0 and -1) has no counterpart.
    model:
        Copy of the input model with the fitted parameters applied.
    resulting_fluxes:
        Flux of the fitted model at ``rxns_to_fit``, one row per data point and
        one column per reaction in ``rxns_to_fit`` order.
    """

    parameters: np.ndarray
    fitness_score: float
    success: bool
    model: cobra.Model
    resulting_fluxes: pd.DataFrame


def _apply_parameters(
    model: cobra.Model,
    parameters: np.ndarray,
    parameter_positions: Sequence[ParameterPosition],
) -> None:
    for value, position in zip(parameters, parameter_positions, strict=True):
        for (rxn_id, met_id), is_negative in zip(position.entries, position.negative, strict=True):
            rxn = model.reactions.get_by_id(rxn_id)
            met = model.metabolites.get_by_id(met_id)
            target = -value if is_negative else value
            current = rxn.metabolites.get(met, 0.0)
            rxn.add_metabolites({met: target - current}, combine=True)


def _evaluate(
    parameters: np.ndarray,
    fitted: cobra.Model,
    x_rxns: Sequence[str],
    x_values: np.ndarray,
    rxns_to_fit: Sequence[str],
    values_to_fit: np.ndarray,
    parameter_positions: Sequence[ParameterPosition],
    fit_to_ratio: bool,
) -> tuple[float, np.ndarray]:
    """Residual sum of squares and fluxes of ``fitted`` with the parameters set in place.

    The sum is infinite, and the fluxes of the data point are NaN, when the model has no optimal
    solution at a data point.
    """
    _apply_parameters(fitted, np.abs(parameters), parameter_positions)

    n_points = x_values.shape[0]
    resulting_fluxes = np.empty((n_points, len(rxns_to_fit)))
    rss = 0.0
    for i in range(n_points):
        with fitted:
            for rxn_id, v in zip(x_rxns, x_values[i], strict=True):
                fitted.reactions.get_by_id(rxn_id).bounds = (float(v), float(v))
            solution = optimize_model(fitted)
            fit_flux = solution.fluxes.loc[list(rxns_to_fit)].to_numpy()
        if solution.status != "optimal":
            resulting_fluxes[i] = np.nan
            rss = np.inf
            continue
        resulting_fluxes[i] = fit_flux
        measured = values_to_fit[i]
        residual = fit_flux - measured
        if fit_to_ratio:
            residual /= np.where(measured == 0, 1.0, measured)
        rss += float(np.nansum(residual**2))

    return rss, resulting_fluxes


def fit_parameters(
    model: cobra.Model,
    x_rxns: Sequence[str],
    x_values: np.ndarray,
    rxns_to_fit: Sequence[str],
    values_to_fit: np.ndarray,
    parameter_positions: Sequence[ParameterPosition],
    *,
    fit_to_ratio: bool = True,
    initial_guess: Sequence[float] | None = None,
) -> FitParametersResult:
    """Fit stoichiometric parameters against experimental flux data.

    Parameters
    ----------
    model:
        Model to fit against. It is not modified; the fitted model is returned
        in the result.
    x_rxns:
        Ids of the reactions whose lower and upper bounds are fixed to a measured
        value at each data point.
    x_values:
        Measured values for ``x_rxns``, shaped as the number of data points by ``len(x_rxns)``,
        columns in ``x_rxns`` order.
    rxns_to_fit:
        Ids of the reactions whose predicted flux is compared against
        measurements.
    values_to_fit:
        Measured values for ``rxns_to_fit``, shaped *data points ×
        len(rxns_to_fit)*, columns in ``rxns_to_fit`` order. NaN marks a value that was
        not measured, which is left out.
    parameter_positions:
        One :class:`ParameterPosition` per fitted parameter.
    fit_to_ratio:
        When True (default), the residual is the predicted flux divided by the
        measured value minus 1; a measured value of 0 has no ratio, and the
        residual is the predicted flux. When False, it is the predicted minus the
        measured flux.
    initial_guess:
        Starting value for each parameter (default 1 for every parameter).

    Returns
    -------
    FitParametersResult

    Raises
    ------
    ValueError
        If a reaction is not in the model, or if the model has no optimal solution at one of the
        data points with the initial guess. Later parameter values without a solution count as an
        infinitely bad fit.
    """
    missing_x = [r for r in x_rxns if r not in model.reactions]
    if missing_x:
        raise ValueError(f"x_rxns not found in the model: {missing_x}")
    missing_fit = [r for r in rxns_to_fit if r not in model.reactions]
    if missing_fit:
        raise ValueError(f"rxns_to_fit not found in the model: {missing_fit}")

    x_values = np.atleast_2d(np.asarray(x_values, dtype=float))
    values_to_fit = np.atleast_2d(np.asarray(values_to_fit, dtype=float))
    guess = np.ones(len(parameter_positions)) if initial_guess is None else np.asarray(initial_guess, dtype=float)

    fitted_model = model.copy()

    def evaluate(params: np.ndarray) -> tuple[float, np.ndarray]:
        return _evaluate(params, fitted_model, x_rxns, x_values, rxns_to_fit, values_to_fit,
                         parameter_positions, fit_to_ratio)

    _, initial_fluxes = evaluate(guess)
    unsolved = np.flatnonzero(np.isnan(initial_fluxes).any(axis=1)).tolist()
    if unsolved:
        raise ValueError(
            f"The model has no optimal solution with the initial guess {guess.tolist()} at the data "
            f"points {unsolved}. Give another initial_guess or check the bounds of the model."
        )
    with np.errstate(invalid="ignore"):  # the difference of two infinite sums
        opt = minimize(lambda params: evaluate(params)[0], guess, method="Nelder-Mead")
    parameters = np.abs(opt.x)
    fitness_score, resulting_fluxes = evaluate(parameters)

    return FitParametersResult(
        parameters=parameters,
        fitness_score=fitness_score,
        success=bool(opt.success),
        model=fitted_model,
        resulting_fluxes=pd.DataFrame(resulting_fluxes, columns=list(rxns_to_fit)),
    )
