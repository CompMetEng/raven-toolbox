"""raven_toolbox: Python counterpart of the RAVEN Toolbox, built on cobrapy.

raven_toolbox uses cobrapy for simulation, standard analyses, SBML I/O, and model
manipulation, and adds the RAVEN-specific functionality: de novo
reconstruction (KEGG and homology), context-specific modelling (tINIT and ftINIT),
metabolic task validation, connectivity gap-filling, omics integration (HPA),
sub-cellular localisation, N-model comparison, and the RAVEN-style I/O formats.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("raven-toolbox")
except PackageNotFoundError:  # running from a source tree without an install
    __version__ = "0.0.0+unknown"


def _defaults_for_cobra() -> None:
    """Set the default solver, tolerance and number of processes of cobra once cobra is imported.

    The solver is Gurobi if it works and HiGHS otherwise; the tolerance is 1e-9; the processes are limited to the CPUs
    that this process may use. Importing raven_toolbox does not import cobra, so the defaults are
    set when cobra is loaded: now if it is loaded already, otherwise right after its import
    finishes. See :func:`raven_toolbox.utils.solver.set_default_solver`,
    :func:`raven_toolbox.utils.solver.set_default_tolerance` and
    :func:`raven_toolbox.utils.parallel.limit_default_processes`.
    """
    import importlib.abc
    import importlib.util
    import sys

    def apply() -> None:
        from raven_toolbox.utils.parallel import limit_default_processes
        from raven_toolbox.utils.solver import set_default_solver, set_default_tolerance

        set_default_solver()
        set_default_tolerance()
        limit_default_processes()

    if "cobra" in sys.modules:
        apply()
        return

    class _CobraFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != "cobra":
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec("cobra")
            if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
                return spec
            loader = spec.loader
            exec_module = loader.exec_module

            def run(module):
                exec_module(module)
                apply()

            loader.exec_module = run
            return spec

    sys.meta_path.insert(0, _CobraFinder())


_defaults_for_cobra()
