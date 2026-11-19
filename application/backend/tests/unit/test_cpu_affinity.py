from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import utils.cpu_affinity

pytestmark = pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="CPU affinity is Linux-only")

# Runs in a process of its own, so the test runner's affinity is left alone. The second thread exists before the
# call, like the thread pools libraries start when they load.
_SCRIPT = """
import json, os, sys, threading
from pathlib import Path
from utils.cpu_affinity import leave_isolated_cpus

started, finish, seen = threading.Event(), threading.Event(), []

def earlier_thread():
    started.set()
    finish.wait()
    seen.append(sorted(os.sched_getaffinity(0)))

thread = threading.Thread(target=earlier_thread)
thread.start()
started.wait()
leave_isolated_cpus(Path(sys.argv[1]))
finish.set()
thread.join()
print(json.dumps({"main": sorted(os.sched_getaffinity(0)), "earlier_thread": seen[0]}))
"""


def _affinity_after_leaving(isolated_cpus: Path) -> dict[str, list[int]]:
    source = Path(utils.cpu_affinity.__file__).parents[1]
    result = subprocess.run(
        [sys.executable, "-c", _SCRIPT, str(isolated_cpus)],
        env={**os.environ, "PYTHONPATH": str(source)},
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout.splitlines()[-1])


def test_every_thread_leaves_the_isolated_cpus(tmp_path: Path) -> None:
    allowed = sorted(os.sched_getaffinity(0))
    if len(allowed) < 2:
        pytest.skip("needs two CPUs")
    isolated = tmp_path / "isolated"
    isolated.write_text(f"{allowed[-1]}-{allowed[-1] + 3}\n")  # the kernel's format, such as 24-27

    affinity = _affinity_after_leaving(isolated)

    assert affinity == {"main": allowed[:-1], "earlier_thread": allowed[:-1]}


@pytest.mark.parametrize(
    "isolated", ["every allowed CPU", "\n", None], ids=["all-isolated", "none-isolated", "no-list"]
)
def test_affinity_is_kept_when_there_is_nowhere_else_to_run_or_nothing_to_leave(
    tmp_path: Path, isolated: str | None
) -> None:
    allowed = sorted(os.sched_getaffinity(0))
    path = tmp_path / "isolated"
    if isolated is not None:
        path.write_text(",".join(map(str, allowed)) + "\n" if isolated == "every allowed CPU" else isolated)

    assert _affinity_after_leaving(path) == {"main": allowed, "earlier_thread": allowed}
