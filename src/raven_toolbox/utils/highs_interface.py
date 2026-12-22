"""An optlang interface to the HiGHS solver (through ``highspy``).

optlang has interfaces to GLPK, Gurobi, CPLEX and others, and one to scipy's ``linprog``, but none that
runs HiGHS directly. This module provides one, so a cobra model can be solved with HiGHS at the speed of
a native solver: constraints are rows of the HiGHS model (a range ``lb <= row <= ub`` is one row),
a change of a bound or a coefficient is a change of the HiGHS model, and the basis of the last solve is
kept, so a series of solves of a changing model (flux variability, essentiality) starts from it.

The interface solves linear problems and mixed-integer linear problems. Quadratic objectives and
indicator constraints are not supported.

Use it by name once :func:`raven_toolbox.utils.solver.set_default_solver` or
:func:`register_highs_interface` has run::

    cobra.Configuration().solver = "highs"
    model.solver = "highs"

The module follows the structure of optlang's other interfaces, so the classes
:class:`Variable`, :class:`Constraint`, :class:`Objective`, :class:`Configuration` and :class:`Model`
can be used on their own, as ``optlang.glpk_interface`` is.
"""
from __future__ import annotations

import os

import numpy as np
from optlang import interface, symbolics
from optlang.expression_parsing import parse_optimization_expression

try:
    import highspy
except ImportError as error:  # pragma: no cover - highspy is a required dependency
    raise ImportError("The HiGHS interface needs the package highspy (pip install highspy).") from error

__all__ = ["Variable", "Constraint", "Objective", "Configuration", "Model", "register_highs_interface"]

INF = float(highspy.kHighsInf)

_STATUS_NAMES = {
    "kOptimal": interface.OPTIMAL,
    "kModelEmpty": interface.OPTIMAL,
    "kInfeasible": interface.INFEASIBLE,
    "kUnbounded": interface.UNBOUNDED,
    "kUnboundedOrInfeasible": interface.INFEASIBLE_OR_UNBOUNDED,
    "kTimeLimit": interface.TIME_LIMIT,
    "kIterationLimit": interface.ITERATION_LIMIT,
    "kInterrupt": interface.ABORTED,
    "kSolutionLimit": interface.SUBOPTIMAL,
    "kObjectiveBound": interface.SUBOPTIMAL,
    "kObjectiveTarget": interface.SUBOPTIMAL,
}

_IMPRECISE = "imprecise"  # an optimum that violates the bounds by more than the tolerance
_NO_VERDICT = frozenset({interface.ITERATION_LIMIT, interface.UNDEFINED, _IMPRECISE})


def _status_of(model_status) -> str:
    for name, status in _STATUS_NAMES.items():
        if model_status == getattr(highspy.HighsModelStatus, name, None):
            return status
    return interface.UNDEFINED


def _lower(value) -> float:
    return -INF if value is None else float(value)


def _upper(value) -> float:
    return INF if value is None else float(value)


def _stop_highs_threads() -> None:
    """Shut the worker threads of HiGHS down; the next solve starts them again."""
    highspy.Highs.resetGlobalScheduler(True)


# cobra forks worker processes for flux variability analysis; forking while HiGHS threads run can
# deadlock the child, so the threads are stopped just before every fork
if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_stop_highs_threads)

_CHOOSE_SIMPLEX = 0  # values of the HiGHS option simplex_strategy
_PRIMAL_SIMPLEX = 4
_NO_LIMIT = highspy.kHighsIInf


def _iteration_limit(rows: int, continued: bool) -> int:
    """Iterations after which the simplex method of a linear program is stopped.

    A solve that continues from a basis is then started again from scratch, and one from scratch is
    given to the interior-point method. In the search for reactions without loops in Human-GEM, 2 of
    9287 solves from scratch reach that limit; the others take at most 2.2 iterations per row.

    Of the flux variability analysis of the reversible reactions, 1 of 3274 continued solves of
    yeast-GEM and 57 of 11054 of Human-GEM take more iterations than the model has rows. Some of
    those on Human-GEM do not end within 200000 iterations; from scratch each takes less than 2 seconds.
    """
    return max(1000, rows) * (1 if continued else 10)


class Problem:
    """A ``highspy.Highs`` model with the name-to-index maps that optlang needs.

    The indices of columns and rows are those of HiGHS, which renumbers them after a deletion; the
    maps are updated to match.
    """

    def __init__(self):
        self.highs = highspy.Highs()
        self.highs.setOptionValue("output_flag", False)
        self._var_names: list[str] = []
        self._con_names: list[str] = []
        self._var_index: dict[str, int] = {}
        self._con_index: dict[str, int] = {}
        self._objective: dict[str, float] = {}
        self._offset = 0.0
        self._direction = "max"
        self._integer: set[str] = set()
        self._status = None
        self._solution = None
        self._objective_value = None
        self._matrix = None  # row indices, column indices and values of the coefficients
        self._primal_lost = True  # whether the basis can have lost primal and dual feasibility
        self._dual_lost = True
        self.presolve_auto = True  # presolve only a solve that starts from scratch
        self.options: set[str] = set()  # names of the options set with set_option
        self.highs.changeObjectiveSense(highspy.ObjSense.kMaximize)

    # solution handling --------------------------------------------------------------------------

    def set_option(self, name, value):
        """Set a HiGHS option; a new thread count first resets the scheduler HiGHS shares."""
        if name == "threads":
            highspy.Highs.resetGlobalScheduler(True)
        if self.highs.setOptionValue(name, value) != highspy.HighsStatus.kOk:
            raise ValueError(f"HiGHS does not accept {name} = {value}")
        self.options.add(name)

    def forget_solves(self):
        """Move the problem to a new HiGHS object, so that the next solve starts from scratch.

        ``Highs.clearSolver`` removes the basis but not all state: some later solves still ended in
        another optimum (yeast-GEM).
        """
        fresh = highspy.Highs()
        fresh.passOptions(self.highs.getOptions())
        fresh.passModel(self.highs.getModel())
        self.highs = fresh
        self._invalidate()

    def mip_gap(self):
        """Relative gap of the last solve of a MILP, else None."""
        info = self.highs.getInfo()
        return float(info.mip_gap) if self._integer and np.isfinite(info.mip_gap) else None

    def _invalidate(self):
        """Forget the solution after a change other than the cost vector."""
        self._primal_lost = True
        self._reset_solution()

    def _reset_solution(self):
        self._status = None
        self._solution = None
        self._objective_value = None

    def _run(self):
        """Run HiGHS and return the status.

        An optimum that exceeds the feasibility tolerance in the units of the model is
        ``_IMPRECISE``. HiGHS applies the tolerance to the scaled problem: in yeast-GEM, whose cells
        need heme at 1e-6 mmol/gDW, the deletion of a heme gene left the growth unchanged with a
        violation of 8e-8. The basis can also become inaccurate over a series of solves: in a flux
        variability analysis of iJO1366, HiGHS reported no violation where the values of the
        variables violated the constraints by 3e-3.
        """
        h = self.highs
        if h.run() == highspy.HighsStatus.kError and h.getOptionValue("threads")[1]:
            # HiGHS refuses a thread count that differs from that of the scheduler, which all
            # models share
            highspy.Highs.resetGlobalScheduler(True)
            h.run()
        status = _status_of(h.getModelStatus())
        if status == interface.OPTIMAL and not self._integer:
            tolerance = h.getOptionValue("primal_feasibility_tolerance")[1]
            if h.getInfo().max_primal_infeasibility > tolerance or self._residual() > tolerance:
                return _IMPRECISE
        return status

    def _residual(self) -> float:
        """Largest difference between a row value of HiGHS and the coefficients times the variables.

        A relative rounding error of 1e-12 is not counted.
        """
        if not self._con_names or not self._var_names:
            return 0.0
        if self._matrix is None:
            matrix = self.highs.getLp().a_matrix_
            starts, inner = np.array(matrix.start_), np.array(matrix.index_, dtype=np.intp)
            outer = np.repeat(np.arange(len(starts) - 1), np.diff(starts))
            by_row = matrix.format_ == highspy.MatrixFormat.kRowwise
            self._matrix = (outer, inner, np.array(matrix.value_)) if by_row else (inner, outer, np.array(matrix.value_))
        rows, columns, values = self._matrix
        solution = self.highs.getSolution()
        terms = values * np.array(solution.col_value)[columns]
        n = len(self._con_names)
        difference = np.abs(np.bincount(rows, terms, n) - np.array(solution.row_value))
        return float((difference - 1e-12 * np.bincount(rows, np.abs(terms), n)).max())

    def _run_from_scratch(self, presolve):
        """Run HiGHS without a basis and with a value for its option ``presolve``."""
        h = self.highs
        h.clearSolver()
        h.setOptionValue("simplex_iteration_limit", _iteration_limit(h.getNumRow(), False))
        h.setOptionValue("simplex_strategy", _CHOOSE_SIMPLEX)
        h.setOptionValue("presolve", presolve)
        return self._run()

    def optimize(self):
        h = self.highs
        self._reset_solution()
        # After a change of the cost vector alone the basis is still primal feasible, and primal
        # simplex continues from it (flux variability analysis); the dual simplex declared many of
        # those solves infeasible and was several times slower (yeast-GEM). Any other change, and
        # the first solve, leave the choice to HiGHS, which is faster from scratch (Human-GEM).
        only_cost_changed = not self._primal_lost and h.getBasis().valid
        if self._primal_lost and self._dual_lost and not self._integer:
            # HiGHS 1.16.1 can crash when it continues from a basis that is neither primal nor dual
            # feasible (loop removal in Human-GEM). After an optimum and a change of the bounds alone,
            # as in a deletion, continuing is about 25 times faster than starting from scratch.
            h.clearSolver()
        continued = h.getBasis().valid
        h.setOptionValue("simplex_strategy", _PRIMAL_SIMPLEX if only_cost_changed else _CHOOSE_SIMPLEX)
        h.setOptionValue("simplex_iteration_limit",
                         _NO_LIMIT if self._integer else _iteration_limit(h.getNumRow(), continued))
        if self.presolve_auto:
            # a presolved solve discards the basis, so it only pays when there is none to continue from
            h.setOptionValue("presolve", "off" if only_cost_changed else "choose")
        status = self._run()
        # Solve again from scratch, and then without presolve: on an enzyme-constrained model
        # (ecYeastGEM), a presolved solve can end without a verdict where one without presolve does not.
        # A model that sets presolve starts with that setting.
        setting = h.getOptionValue("presolve")[1]
        presolves = ["choose", "off"] if self.presolve_auto else [setting, "choose" if setting == "off" else "off"]
        imprecise = [] if continued or status != _IMPRECISE else presolves[:1]
        # the primal simplex can also end as infeasible
        failed = _NO_VERDICT | {interface.INFEASIBLE} if only_cost_changed else _NO_VERDICT
        for presolve in presolves if continued else presolves[1:]:
            if status not in failed or self._integer:
                break
            status = self._run_from_scratch(presolve)
            if status == _IMPRECISE:
                imprecise.append(presolve)
            failed = _NO_VERDICT
        second_opinion = not self._integer and status in (
            interface.INFEASIBLE, interface.UNDEFINED, interface.ITERATION_LIMIT)
        if second_opinion:
            # a second opinion from the interior-point method, which does not depend on the basis
            simplex, solver = status, h.getOptionValue("solver")[1]
            h.setOptionValue("solver", "ipm")
            try:
                status = self._run()
            finally:
                h.setOptionValue("solver", solver)
            if status in (interface.UNDEFINED, interface.ITERATION_LIMIT):
                if simplex == interface.INFEASIBLE:
                    status = simplex
                elif imprecise:
                    status = self._run_from_scratch(imprecise[0])
        if not self.presolve_auto:
            h.setOptionValue("presolve", setting)
        if status == _IMPRECISE:
            status = interface.OPTIMAL  # no solve gave a more precise one
        self._status = status
        # An unbounded problem leaves a primal feasible basis, an infeasible one a dual feasible basis.
        # HiGHS 1.16.1 can crash when the simplex method continues from the basis that the
        # interior-point method leaves (loop removal in Human-GEM), so that one is not used.
        self._primal_lost = second_opinion or status not in (interface.OPTIMAL, interface.UNBOUNDED)
        self._dual_lost = second_opinion or status not in (interface.OPTIMAL, interface.INFEASIBLE)
        n_col, n_row = h.getNumCol(), h.getNumRow()
        nan_cols, nan_rows = np.full(n_col, np.nan), np.full(n_row, np.nan)
        if n_col == 0 and n_row == 0:
            self._solution = (np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0))
            self._objective_value = self._offset if status == interface.OPTIMAL else float("nan")
            return status
        feasible = status == interface.OPTIMAL or (
            status != interface.INFEASIBLE and h.getInfo().primal_solution_status == highspy.kSolutionStatusFeasible
        )
        if not feasible:
            # cobra reads the values of every solve, also one without an optimum
            self._solution = (nan_cols, nan_cols.copy(), nan_rows, nan_rows.copy())
            self._objective_value = float("nan")
            return status
        solution = h.getSolution()

        def column(values, size):
            array = np.asarray(values, dtype=float)
            return array if array.size == size else np.full(size, np.nan)  # no duals for a MILP

        self._solution = (
            column(solution.col_value, n_col),
            column(solution.col_dual, n_col),
            column(solution.row_value, n_row),
            column(solution.row_dual, n_row),
        )
        self._objective_value = float(h.getInfo().objective_function_value)
        return status

    @property
    def status(self):
        if self._status is None:
            raise RuntimeError("Problem has not been optimized yet")
        return self._status

    @property
    def objective_value(self):
        if self._objective_value is None:
            return None
        return self._objective_value

    def primal(self, name):
        return None if self._solution is None else float(self._solution[0][self._var_index[name]])

    def reduced_cost(self, name):
        return None if self._solution is None else float(self._solution[1][self._var_index[name]])

    def row_value(self, name):
        return None if self._solution is None else float(self._solution[2][self._con_index[name]])

    def row_dual(self, name):
        return None if self._solution is None else float(self._solution[3][self._con_index[name]])

    # columns -------------------------------------------------------------------------------------

    def add_variables(self, variables):
        """Append the columns of optlang variables (bounds and integrality as they are set)."""
        n = len(variables)
        if n == 0:
            return
        lower = np.array([_lower(v.lb) for v in variables], dtype=float)
        upper = np.array([_upper(v.ub) for v in variables], dtype=float)
        start = len(self._var_names)
        self.highs.addCols(
            n,
            np.zeros(n),
            lower,
            upper,
            0,
            np.zeros(n, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros(0),
        )
        for i, variable in enumerate(variables):
            self._var_names.append(variable.name)
            self._var_index[variable.name] = start + i
            if variable.type != "continuous":
                self._set_integrality(variable.name, True)
        self._matrix = None
        self._invalidate()

    def remove_variables(self, names):
        indices = sorted(self._var_index[name] for name in names)
        if not indices:
            return
        self.highs.deleteCols(len(indices), np.array(indices, dtype=np.int32))
        removed = set(names)
        self._var_names = [n for n in self._var_names if n not in removed]
        for name in removed:
            del self._var_index[name]
            self._objective.pop(name, None)
            self._integer.discard(name)
        self._reindex(self._var_names, self._var_index, indices[0])
        self._matrix = None
        self._invalidate()

    def set_variable_bounds(self, name, lb, ub):
        self.highs.changeColBounds(self._var_index[name], _lower(lb), _upper(ub))
        self._invalidate()

    def _set_integrality(self, name, integer):
        kind = highspy.HighsVarType.kInteger if integer else highspy.HighsVarType.kContinuous
        self.highs.changeColIntegrality(self._var_index[name], kind)
        (self._integer.add if integer else self._integer.discard)(name)

    def set_variable_type(self, name, type_):
        self._set_integrality(name, type_ != "continuous")
        self._invalidate()

    def change_var_name(self, old, new):
        index = self._var_index.pop(old)
        self._var_index[new] = index
        self._var_names[index] = new
        if old in self._objective:
            self._objective[new] = self._objective.pop(old)
        if old in self._integer:
            self._integer.discard(old)
            self._integer.add(new)

    # rows ----------------------------------------------------------------------------------------

    def add_rows(self, constraints, coefficient_dicts):
        """Append rows; ``coefficient_dicts[i]`` maps variable names to the coefficients of row i."""
        n = len(constraints)
        if n == 0:
            return
        lower = np.array([_lower(c.lb) for c in constraints], dtype=float)
        upper = np.array([_upper(c.ub) for c in constraints], dtype=float)
        starts = np.zeros(n, dtype=np.int32)
        indices: list[int] = []
        values: list[float] = []
        position = 0
        for i, coefficients in enumerate(coefficient_dicts):
            starts[i] = position
            for name, coefficient in coefficients.items():
                if coefficient != 0:
                    indices.append(self._var_index[name])
                    values.append(float(coefficient))
                    position += 1
        start = len(self._con_names)
        self.highs.addRows(n, lower, upper, len(indices), starts, np.array(indices, dtype=np.int32), np.array(values))
        for i, constraint in enumerate(constraints):
            self._con_names.append(constraint.name)
            self._con_index[constraint.name] = start + i
        self._matrix = None
        self._invalidate()

    def rows(self):
        """The coefficients as ``{constraint name: {variable name: coefficient}}``."""
        rows: dict[str, dict[str, float]] = {name: {} for name in self._con_names}
        matrix = self.highs.getLp().a_matrix_
        starts, indices, values = matrix.start_, matrix.index_, matrix.value_
        by_row = matrix.format_ == highspy.MatrixFormat.kRowwise
        outer, inner = (self._con_names, self._var_names) if by_row else (self._var_names, self._con_names)
        for i, name in enumerate(outer):
            for k in range(starts[i], starts[i + 1]):
                other = inner[indices[k]]
                constraint, variable = (name, other) if by_row else (other, name)
                rows[constraint][variable] = values[k]
        return rows

    def remove_constraints(self, names):
        indices = sorted(self._con_index[name] for name in names)
        if not indices:
            return
        self.highs.deleteRows(len(indices), np.array(indices, dtype=np.int32))
        removed = set(names)
        self._con_names = [n for n in self._con_names if n not in removed]
        for name in removed:
            del self._con_index[name]
        self._reindex(self._con_names, self._con_index, indices[0])
        self._matrix = None
        self._invalidate()

    def set_constraint_bounds(self, name, lb, ub):
        self.highs.changeRowBounds(self._con_index[name], _lower(lb), _upper(ub))
        self._invalidate()

    def set_coefficients(self, name, coefficients):
        row = self._con_index[name]
        for variable, coefficient in coefficients.items():
            self.highs.changeCoeff(row, self._var_index[variable], float(coefficient))
        self._dual_lost = True
        self._matrix = None
        self._invalidate()

    def change_constraint_name(self, old, new):
        index = self._con_index.pop(old)
        self._con_index[new] = index
        self._con_names[index] = new

    @staticmethod
    def _reindex(names, index, start):
        for position in range(start, len(names)):
            index[names[position]] = position

    # objective -----------------------------------------------------------------------------------

    def set_objective(self, coefficients, offset, direction):
        """Replace the objective (cost vector, offset and direction)."""
        h = self.highs
        if self._objective:
            old = [self._var_index[n] for n in self._objective if n in self._var_index]
            if old:
                h.changeColsCost(len(old), np.array(old, dtype=np.int32), np.zeros(len(old)))
        self._objective = {n: float(c) for n, c in coefficients.items() if c != 0}
        if self._objective:
            idx = np.array([self._var_index[n] for n in self._objective], dtype=np.int32)
            h.changeColsCost(len(idx), idx, np.array(list(self._objective.values())))
        self.set_offset(offset)
        self.set_direction(direction)
        self._dual_lost = True
        self._reset_solution()

    def update_objective(self, coefficients):
        """Set the cost of some columns, keeping the others."""
        if not coefficients:
            return
        names = list(coefficients)
        idx = np.array([self._var_index[n] for n in names], dtype=np.int32)
        values = np.array([float(coefficients[n]) for n in names])
        self.highs.changeColsCost(len(idx), idx, values)
        for name, value in zip(names, values, strict=True):
            if value != 0:
                self._objective[name] = float(value)
            else:
                self._objective.pop(name, None)
        self._dual_lost = True
        self._reset_solution()

    def set_offset(self, offset):
        self._offset = float(offset or 0)
        self.highs.changeObjectiveOffset(self._offset)

    def set_direction(self, direction):
        # cobra assigns the direction after a solve; keep the solution when it is the same
        if direction == self._direction:
            return
        self._direction = direction
        sense = highspy.ObjSense.kMaximize if direction == "max" else highspy.ObjSense.kMinimize
        self.highs.changeObjectiveSense(sense)
        self._dual_lost = True
        self._reset_solution()


def _sum(terms) -> object:
    """The sum of optlang terms; optlang's ``add`` fails for a single term."""
    terms = list(terms)
    if not terms:
        return symbolics.Zero
    return terms[0] if len(terms) == 1 else symbolics.add(*terms)


def _linear_coefficients(expression) -> dict:
    """The coefficients of a linear optlang expression as ``{symbol: float}``."""
    if expression.is_Add:
        items = expression.as_coefficients_dict().items()
        return {variable: float(coefficient) for variable, coefficient in items if variable.is_Symbol}
    if expression.is_Atom and expression.is_Symbol:
        return {expression: 1.0}
    if expression.is_Mul and len(expression.args) <= 2:
        args = expression.args
        return {args[1]: float(args[0])}
    if expression.is_Number:
        return {}
    raise ValueError("Invalid expression: " + str(expression))


class Variable(interface.Variable):
    """An optlang variable on a HiGHS column."""

    @interface.Variable.lb.setter
    def lb(self, value):
        interface.Variable.lb.fset(self, value)
        if self.problem is not None:
            self.problem._apply_variable_bounds(self)

    @interface.Variable.ub.setter
    def ub(self, value):
        interface.Variable.ub.fset(self, value)
        if self.problem is not None:
            self.problem._apply_variable_bounds(self)

    def set_bounds(self, lb, ub):
        super().set_bounds(lb, ub)
        if self.problem is not None:
            self.problem._apply_variable_bounds(self)

    @interface.Variable.type.setter
    def type(self, value):
        super(Variable, Variable).type.fset(self, value)
        if getattr(self, "problem", None) is not None:
            self.problem._apply_variable_bounds(self)
            if self.name in self.problem.problem._var_index:
                self.problem.problem.set_variable_type(self.name, value)

    def _get_primal(self):
        return self.problem.problem.primal(self.name)

    @property
    def dual(self):
        if getattr(self, "problem", None) is not None:
            return self.problem.problem.reduced_cost(self.name)
        return None

    @interface.Variable.name.setter
    def name(self, value):
        old = getattr(self, "_name", None)
        if getattr(self, "problem", None) is not None and old in self.problem.problem._var_index and old != value:
            self.problem.problem.change_var_name(old, value)
        super(Variable, Variable).name.fset(self, value)


class Constraint(interface.Constraint):
    """An optlang constraint on a HiGHS row; a range constraint is one row."""

    _INDICATOR_CONSTRAINT_SUPPORT = False

    def __init__(self, expression, sloppy=False, *args, **kwargs):
        super().__init__(expression, *args, sloppy=sloppy, **kwargs)
        if not sloppy and not self.is_Linear:
            raise ValueError(f"The HiGHS interface only supports linear constraints. {self} is not linear.")

    @property
    def primal(self):
        if getattr(self, "problem", None) is not None:
            return self.problem.problem.row_value(self.name)
        return None

    @property
    def dual(self):
        if getattr(self, "problem", None) is not None:
            return self.problem.problem.row_dual(self.name)
        return None

    @interface.Constraint.lb.setter
    def lb(self, value):
        self._check_valid_lower_bound(value)
        self._lb = value
        if getattr(self, "problem", None) is not None and self.name in self.problem.problem._con_index:
            self.problem.problem.set_constraint_bounds(self.name, self._lb, self._ub)

    @interface.Constraint.ub.setter
    def ub(self, value):
        self._check_valid_upper_bound(value)
        self._ub = value
        if getattr(self, "problem", None) is not None and self.name in self.problem.problem._con_index:
            self.problem.problem.set_constraint_bounds(self.name, self._lb, self._ub)

    @interface.Constraint.name.setter
    def name(self, value):
        old = getattr(self, "_name", None)
        if getattr(self, "problem", None) is not None and old in self.problem.problem._con_index and old != value:
            self.problem.problem.change_constraint_name(old, value)
        super(Constraint, Constraint).name.fset(self, value)

    def _change_expression(self, coefficients):
        # Rewriting the expression of water or protons, with thousands of terms, for each changed
        # reaction is slow, so the changes are kept until the expression is read.
        self.__dict__.setdefault("_changes", {}).update(coefficients)

    def _get_expression(self):
        changes = self.__dict__.pop("_changes", None)
        if changes:
            current = _linear_coefficients(self._expression)
            current.update(changes)
            # optlang cannot clone an expression with the terms 0 that zero coefficients would leave.
            self._expression = _sum(v * k for k, v in current.items() if v)
        return self._expression

    def coefficient_dict(self, names=True):
        coefficients = _linear_coefficients(self.expression)
        if names:
            return {variable.name: coefficient for variable, coefficient in coefficients.items()}
        return coefficients

    def set_linear_coefficients(self, coefficients):
        if self.problem is None:
            raise Exception("Can't change coefficients if constraint is not associated with a model.")
        self.problem.update()
        self._change_expression(coefficients)
        for variable, value in coefficients.items():
            linked = self.problem._variables_to_constraints_mapping.setdefault(variable.name, set())
            (linked.add if value else linked.discard)(self.name)
        self.problem.problem.set_coefficients(self.name, {k.name: v for k, v in coefficients.items()})

    def get_linear_coefficients(self, variables):
        if self.problem is None:
            raise Exception("Can't get coefficients from solver if constraint is not in a model")
        self.problem.update()
        current = self.coefficient_dict(names=False)
        return {v: current.get(v, 0) for v in variables}


class Objective(interface.Objective):
    """The linear objective of a HiGHS model."""

    def __init__(self, expression, sloppy=False, **kwargs):
        super().__init__(expression, sloppy=sloppy, **kwargs)
        if not (sloppy or self.is_Linear):
            raise ValueError(f"The HiGHS interface only supports linear objectives. {self} is not linear.")

    def _get_expression(self):
        if self.problem is not None:
            problem = self.problem.problem
            terms = {
                self.problem._variables[name]: coefficient
                for name, coefficient in problem._objective.items()
                if name in self.problem._variables
            }
            self._expression = _sum(v * k for k, v in terms.items()) + problem._offset
        return self._expression

    @property
    def value(self):
        if getattr(self, "problem", None) is not None:
            return self.problem.problem.objective_value
        return None

    @interface.Objective.direction.setter
    def direction(self, value):
        super(Objective, self.__class__).direction.fset(self, value)
        if getattr(self, "problem", None) is not None:
            self.problem.problem.set_direction(value)

    def coefficient_dict(self):
        expression = self.expression
        if expression.is_Add:
            items = {v: c for v, c in expression.as_coefficients_dict().items() if v.is_Symbol}
        elif expression.is_Atom and expression.is_Symbol:
            items = {expression: 1}
        elif expression.is_Mul and len(expression.args) <= 2 and expression.args[1].is_Symbol:
            items = {expression.args[1]: float(expression.args[0])}
        elif expression.is_Number:
            items = {}
        else:
            raise ValueError("Invalid expression: " + str(expression))
        return {variable.name: float(coefficient) for variable, coefficient in items.items()}

    def set_linear_coefficients(self, coefficients):
        if self.problem is None:
            raise Exception("Can't change coefficients if objective is not associated with a model.")
        self.problem.update()
        self.problem.problem.update_objective({variable.name: coefficient for variable, coefficient in coefficients.items()})

    def get_linear_coefficients(self, variables):
        if self.problem is None:
            raise Exception("Can't get coefficients from solver if objective is not in a model")
        self.problem.update()
        objective = self.problem.problem._objective
        return {v: float(objective.get(v.name, 0)) for v in variables}


class Configuration(interface.MathematicalProgrammingConfiguration):
    """Verbosity, time limit, presolve and tolerances of HiGHS."""

    def __init__(self, problem=None, verbosity=0, timeout=None, presolve="auto", tolerances=None, *args, **kwargs):
        super().__init__(problem, *args, **kwargs)
        self._verbosity = 0
        self._presolve = "auto"
        if problem is not None:
            self.verbosity = verbosity
            self.timeout = timeout
            self.presolve = presolve
            for key, value in (tolerances or {}).items():
                setattr(self.tolerances, key, value)

    def _option(self, name, value):
        if self.problem is not None:
            self.problem.problem.highs.setOptionValue(name, value)

    def _get_option(self, name, default):
        if self.problem is None:
            return default
        status, value = self.problem.problem.highs.getOptionValue(name)
        return value

    @property
    def verbosity(self):
        return self._verbosity

    @verbosity.setter
    def verbosity(self, value):
        self._verbosity = value
        self._option("output_flag", bool(value))
        self._option("log_to_console", bool(value))

    @property
    def timeout(self):
        limit = self._get_option("time_limit", INF)
        return None if limit >= INF else limit

    @timeout.setter
    def timeout(self, value):
        self._option("time_limit", INF if value is None else float(value))

    @property
    def presolve(self):
        return self._presolve

    @presolve.setter
    def presolve(self, value):
        if value == "auto":
            # presolve a solve that starts from scratch, not one that continues from a basis
            setting = "choose"
        elif value in (True, False):
            setting = "on" if value else "off"
        else:
            raise ValueError("presolve must be True, False or 'auto'")
        self._presolve = value
        if self.problem is not None:
            self.problem.problem.presolve_auto = value == "auto"
        self._option("presolve", setting)

    def _tolerance_functions(self):
        def accessor(option):
            return (lambda: self._get_option(option, None), lambda value: self._option(option, float(value)))

        return {
            "feasibility": (
                lambda: self._get_option("primal_feasibility_tolerance", 1e-7),
                lambda value: (
                    self._option("primal_feasibility_tolerance", float(value)),
                    self._option("dual_feasibility_tolerance", float(value)),
                ),
            ),
            "optimality": accessor("dual_feasibility_tolerance"),
            "integrality": accessor("mip_feasibility_tolerance"),
        }


class Model(interface.Model):
    """An optlang model that solves with HiGHS."""

    def _initialize_problem(self):
        self.problem = Problem()

    def _initialize_model_from_problem(self, problem):
        raise NotImplementedError("A HiGHS model cannot be built from a highspy problem; add variables and constraints.")

    def _initialize_configuration(self):
        self.configuration = Configuration(problem=self)

    # copying ----------------------------------------------------------------------------------------

    def __getstate__(self):
        """The model as names, numbers and the configuration, for ``copy`` and ``pickle``.

        The state of optlang has every expression as text and leaves out the configuration, and with
        it the tolerances.
        """
        self.update()
        config = self.configuration
        return {
            "name": self.name,
            "variables": [(v.name, v.lb, v.ub, v.type) for v in self._variables],
            "constraints": [(c.name, c.lb, c.ub) for c in self._constraints],
            "coefficients": self.problem.rows(),
            "objective": (self.objective.name, self.problem._objective, self.problem._offset, self.objective.direction),
            "configuration": {"verbosity": config.verbosity, "timeout": config.timeout, "presolve": config.presolve,
                              "tolerances": config.tolerances.to_dict()},
            "options": {name: self.problem.highs.getOptionValue(name)[1] for name in self.problem.options},
        }

    def __setstate__(self, state):
        self.__init__(name=state["name"])
        self.add([Variable(name, lb=lb, ub=ub, type=type_) for name, lb, ub, type_ in state["variables"]])
        self.update()
        constraints = [Constraint(symbolics.Zero, name=name, lb=lb, ub=ub, sloppy=True)
                       for name, lb, ub in state["constraints"]]
        rows = [state["coefficients"].get(constraint.name, {}) for constraint in constraints]
        for constraint, row in zip(constraints, rows, strict=True):
            self._constraints.append(constraint)
            constraint._problem = self
            constraint._change_expression({self._variables[name]: value for name, value in row.items()})
            for name in row:
                self._variables_to_constraints_mapping[name].add(constraint.name)
        self.problem.add_rows(constraints, rows)
        name, coefficients, offset, direction = state["objective"]
        self.objective = Objective(symbolics.Zero, name=name, direction=direction, sloppy=True)
        self.problem.update_objective(coefficients)
        self.problem.set_offset(offset)
        self.configuration = Configuration(problem=self, **state["configuration"])
        for name, value in state["options"].items():
            self.problem.set_option(name, value)

    # variables --------------------------------------------------------------------------------------

    def _apply_variable_bounds(self, variable):
        # a variable that was created with problem=model and is not added yet gets its bounds when it is
        if variable.name in self.problem._var_index:
            self.problem.set_variable_bounds(variable.name, variable.lb, variable.ub)

    def _add_variables(self, variables):
        super()._add_variables(variables)
        self.problem.add_variables(variables)

    def _remove_variables(self, variables):
        names = [variable.name for variable in variables]
        for variable in variables:
            if variable.name not in self._variables:
                raise LookupError(f"Variable {variable.name} not in solver")
        affected = set()
        for variable in variables:
            affected.update(self._variables_to_constraints_mapping.pop(variable.name, ()))
            variable.problem = None
            del self._variables[variable.name]
        removed = dict.fromkeys(variables, 0)
        for name in affected:
            self._constraints[name]._change_expression(removed)
        # the objective rebuilds its expression from the problem when it is read
        self.problem.remove_variables(names)

    # constraints ------------------------------------------------------------------------------------

    def _add_constraints(self, constraints, sloppy=False):
        if sloppy is False:
            for constraint in constraints:
                if not constraint.is_Linear:
                    raise ValueError("The HiGHS interface only supports linear constraints.")
                if constraint.indicator_variable is not None:
                    raise ValueError("The HiGHS interface does not support indicator constraints.")
        super()._add_constraints(constraints, sloppy=sloppy)
        self.problem.add_rows(constraints, [constraint.coefficient_dict() for constraint in constraints])

    def _remove_constraints(self, constraints):
        names = [constraint.name for constraint in constraints]
        # optlang removes a variable by editing the constraints that the mapping lists for it, so the
        # mapping must not list a constraint that is gone
        for constraint in constraints:
            for variable in constraint.variables:
                self._variables_to_constraints_mapping.get(variable.name, set()).discard(constraint.name)
        super()._remove_constraints(constraints)
        self.problem.remove_constraints(names)

    # objective --------------------------------------------------------------------------------------

    @interface.Model.objective.setter
    def objective(self, value):
        super(Model, Model).objective.fset(self, value)
        value.problem = None
        offset, coefficients, quadratic = parse_optimization_expression(value)
        if quadratic:
            raise ValueError("The HiGHS interface only supports linear objectives.")
        self.problem.set_objective({v.name: c for v, c in coefficients.items()}, offset, value.direction)
        value.problem = self

    # solving ----------------------------------------------------------------------------------------

    def optimize(self):
        """Solve the problem and return its status.

        With ``configuration.presolve = "auto"``, optlang repeats every solve without an optimum with
        presolve. Here :meth:`Problem.optimize` repeats the solves that end without a verdict.
        """
        self.update()
        self._status = self._optimize()
        return self._status

    def _optimize(self):
        return self.problem.optimize()

    def _get_primal_values(self):
        problem = self.problem
        if problem._solution is None:
            return [None] * len(problem._var_names)
        return problem._solution[0].tolist()

    def _get_reduced_costs(self):
        problem = self.problem
        if problem._solution is None:
            return [None] * len(problem._var_names)
        return problem._solution[1].tolist()

    def _get_constraint_values(self):
        problem = self.problem
        if problem._solution is None:
            return [None] * len(problem._con_names)
        return problem._solution[2].tolist()

    def _get_shadow_prices(self):
        problem = self.problem
        if problem._solution is None:
            return [None] * len(problem._con_names)
        return problem._solution[3].tolist()

    def _get_variables_names(self):
        self.update()
        return list(self.problem._var_names)

    def _get_constraint_names(self):
        self.update()
        return list(self.problem._con_names)

    @property
    def is_integer(self):
        self.update()
        return bool(self.problem._integer)


def register_highs_interface() -> None:
    """Make ``"highs"`` a solver name of cobra (``model.solver = "highs"``)."""
    import sys

    import cobra.util.solver as cobra_solver

    module = sys.modules[__name__]
    cobra_solver.solvers["highs"] = module
    try:
        from cobra.core import configuration

        configuration.SOLVERS["highs"] = module
    except (ImportError, AttributeError):  # pragma: no cover - older cobra
        pass
