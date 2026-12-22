"""The number of CPUs that worker processes and threads can use."""
from __future__ import annotations

import os


def available_cpus() -> int:
    """Number of CPUs this process may run on, at least 1.

    A batch scheduler or a container gives a process part of the CPUs of a machine. This is the
    count that MATLAB's ``feature('numcores')`` reports as assigned by the operating system.
    """
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return max(1, os.cpu_count() or 1)


def limit_default_processes() -> None:
    """Limit ``cobra.Configuration().processes`` to :func:`available_cpus`.

    cobra starts one process per CPU of the machine except one, for example in flux variability
    analysis. A number that was set by the user stays as it is.
    """
    import cobra

    config = cobra.Configuration()
    if config.processes == max(1, (os.cpu_count() or 1) - 1):
        config.processes = min(config.processes, available_cpus())
