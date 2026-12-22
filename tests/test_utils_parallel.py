"""Tests for the number of CPUs that raven_toolbox and cobra use by default."""
import os
import subprocess
import sys

import cobra
import pytest

from raven_toolbox.utils import parallel


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="no CPU affinity on this system")
@pytest.mark.parametrize("order", ["raven_toolbox, cobra", "cobra, raven_toolbox"])
def test_cobra_starts_no_more_processes_than_the_cpus_of_the_process(order):
    """A batch job with one CPU of a large machine runs flux variability analysis in one process."""
    code = (
        "import os; os.sched_setaffinity(0, {min(os.sched_getaffinity(0))}); "
        f"import {order}; print(cobra.Configuration().processes)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split()[-1] == "1"


def test_a_number_of_processes_set_by_the_user_is_kept(monkeypatch):
    monkeypatch.setattr(parallel.os, "cpu_count", lambda: 64)
    monkeypatch.setattr(parallel, "available_cpus", lambda: 4)
    config = cobra.Configuration()
    before = config.processes
    try:
        config.processes = 8
        parallel.limit_default_processes()
        assert config.processes == 8
        config.processes = 63
        parallel.limit_default_processes()
        assert config.processes == 4
    finally:
        config.processes = before
