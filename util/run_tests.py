#!/usr/bin/env python3
"""Run any subset of juniper-data's tests locally, with the commands CI runs.

Project:     Juniper
Sub-Project: juniper-data
Application: util (developer tooling: local test runs)
Author:      Paul Calnon (authored via Claude Code)
Version:     0.1.0
License:     MIT License
Created:     2026-11-30
Status:      permanent utility
Related:     ``juniper_ci_tools.run_tests`` in juniper-ci-tools 0.10.1 (the engine this declares a spec for; its
             canonical home is juniper-ml's ``juniper-ci-tools/`` tree); .github/workflows/ci.yml and
             scheduled-tests.yml (the jobs it reads); juniper_data/tests/unit/test_run_tests.py (this spec against the
             real workflows and the docs; the engine's own suite is juniper-ml's
             juniper-ci-tools/tests/test_run_tests.py); docs/REFERENCE.md § Running Tests Locally (the operator
             documentation)

Why this exists
---------------
CI tests this package in the jobs of ``ci.yml``: ``unit-tests`` runs pytest on ``juniper_data/tests/unit`` (``-m "unit
and not slow"``) with coverage, then a coverage floor (``coverage report --fail-under=${COVERAGE_FAIL_UNDER}``, set in
the workflow's ``env:``) and a per-file coverage gate; ``integration-tests`` runs ``-m "integration and not slow"`` on
``juniper_data/tests/integration``; ``security`` re-runs ``test_gitleaks_config.py`` with a variable that turns its skip
into a failure; ``slow-tests`` runs ``-m slow`` on a schedule or by hand, and fails on pytest's exit 5.
``scheduled-tests.yml`` runs the slow, integration and performance markers nightly. ``pytest``, AGENTS.md's command,
filters by neither marker and checks neither coverage gate, and ``make coverage`` reproduces only ``unit-tests``. This
script runs any subset of those jobs as CI runs them, reading the commands from the workflows on every run, so its
lanes cannot drift from CI's.

What is juniper-data's own
--------------------------
Everything that runs is the engine's: ``juniper_ci_tools.run_tests`` (the ``--help`` epilog and docs/REFERENCE.md
say how it selects, runs and reports). This file declares only what the engine cannot read from the workflows, as
its ``RepoSpec``:

- every workflow job that runs pytest is a lane named by its job id (``unit-tests``; ``unit`` works too, the
  ``-tests`` suffix stripped), and the ``python3 -m unittest`` steps of the pull-request workflows would form the
  ``unittest`` lane (none today: every test here is pytest's);
- ``OPT_IN``: the one lane ``all`` leaves out although a pull request's CI gates on it, and why. ``slow-tests`` needs
  no entry: its ``if:`` runs it only on a schedule or by hand, so the engine leaves it out of ``all`` by itself;
- the ``--help`` text, which juniper_data/tests/unit/test_run_tests.py pins against docs/REFERENCE.md.

The engine ships in juniper-ci-tools 0.10.1 (``ENGINE_REQUIREMENT``), which the ``[test]`` extra installs: ``pip
install -e ".[test]"``. 0.10.0 cannot read ``slow-tests``' exit-code capture, so this script refuses it too. Without
an engine in that range it prints the command that installs one and exits 3, the engine's UNAVAILABLE (nothing failed,
and nothing could run).
"""

from __future__ import annotations

import re
import shlex
import sys
from typing import NoReturn

# The juniper-ci-tools releases this spec is written for: the [test] extra, and every workflow job that installs it
# (through .[all]) and then juniper-ci-tools again, ask for exactly this (juniper_data/tests/unit/test_run_tests.py
# checks both).
ENGINE_REQUIREMENT = "juniper-ci-tools>=0.10.1,<0.12.0"


def _unavailable(why: str) -> NoReturn:
    sys.stderr.write(f"run_tests.py: {why}\n")
    sys.stderr.write(f"  install it: {shlex.join([sys.executable, '-m', 'pip', 'install', ENGINE_REQUIREMENT])}\n")
    sys.stderr.write('  (pip install -e ".[test]" installs it, with everything the lanes need)\n')
    raise SystemExit(3)  # the engine's EXIT_UNAVAILABLE: nothing failed, and nothing could run


try:
    from juniper_ci_tools import run_tests as rt
except ImportError as exc:  # juniper-ci-tools is missing, or older than 0.10 (no run_tests module)
    _unavailable(f"the test runner's engine, juniper_ci_tools.run_tests, cannot be imported ({exc})")


def _release(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", text)[:3])


# A 0.10.0 engine imports, then refuses slow-tests' `rc=0` / `|| rc=$?` step (exit 2): say which engine is needed
# instead, and exit 3, as for a missing one.
_FLOOR, _CEILING = re.fullmatch(r"juniper-ci-tools>=([\d.]+),<([\d.]+)", ENGINE_REQUIREMENT).groups()
if not _release(_FLOOR) <= _release(getattr(rt, "ENGINE_VERSION", "")) < _release(_CEILING):
    _unavailable(f"this spec needs {ENGINE_REQUIREMENT}; the installed engine, juniper_ci_tools.run_tests, is {getattr(rt, 'ENGINE_VERSION', 'unknown')}")

# The lanes a pull request's CI gates on that `all` leaves out, and why. security re-runs a test file the unit-tests lane
# also runs, with a variable that turns its skip into a failure, and needs a tool this repo's [test] extra does not
# install. A name here that is no lane is a usage error, so this table cannot outlive a renamed job.
OPT_IN = {
    "security": "needs the gitleaks binary on PATH (or GITLEAKS_BIN): GITLEAKS_PARITY_REQUIRED makes its skip a failure",
}

_DESCRIPTION = """\
Run any subset of juniper-data's tests locally, with the commands CI runs.

The lanes come from the workflows on every run: each job that runs pytest is one (ci.yml's
unit-tests, integration-tests, security and slow-tests; scheduled-tests.yml's
slow-or-integration-tests), with its test steps as CI runs them: its pytest options, its exit
rules and its coverage gates. Every selected job runs (CI stops at the first failure), each step in
its own process group, and the results go to one log per step plus summary.json under the primary
checkout's tmp/."""

_EPILOG = """\
selectors (any number; default: all):
  all                       every lane a pull request's CI gates on that the [test] extra can run:
                            unit-tests and integration-tests
  <lane>                    one CI job, as CI runs it, by its job id or without -tests:
                            unit-tests (unit): -m "unit and not slow" on juniper_data/tests/unit
                            with coverage, then the coverage floor and the per-file coverage gate;
                            integration-tests (integration): -m "integration and not slow" on
                            juniper_data/tests/integration
  optional                  every lane `all` leaves out, each when named: security (needs the
                            gitleaks binary on PATH or in GITLEAKS_BIN), CI's re-run of
                            test_gitleaks_config.py with the variable that makes its skip a
                            failure; slow-tests (slow: -m slow, which CI runs only on a schedule or
                            by hand; exit 5 fails it, as in CI) and slow-or-integration-tests
                            (scheduled-tests.yml, which CI runs nightly, never on a pull request)
  <test file>               a file under juniper_data/tests/unit or juniper_data/tests/integration,
                            by path, name or stem: juniper_data/tests/unit/test_split.py,
                            test_split.py, test_split or split: its lane's pytest on it alone, with
                            the coverage gates off
  '<glob>'                  every test file whose name matches: '*equities*'
  <file>::<Class>[::<test>]  one class or test of a file;
                            juniper_data.tests.unit.test_split.TestX.test_y works too
  juniper_data/tests/unit   the unit-tests lane, by its test directory (and
                            juniper_data/tests/integration the integration-tests lane)
  unittest                  every suite a workflow runs with `python3 -m unittest` (none today)
  --changed adds the lanes and test files a change touches; --failed adds the failures of the last
  run.

examples:
  python3 util/run_tests.py                            everything, -j auto, past failures
  python3 util/run_tests.py unit                       the unit tests with both coverage gates
  python3 util/run_tests.py split -- -x -vv            one test file, pytest stops at a failure
  python3 util/run_tests.py juniper_data/tests/unit/test_split.py::TestSplitData
  python3 util/run_tests.py unit -k spiral             the unit tests matching "spiral" (gates off)
  python3 util/run_tests.py --python "$VIRTUAL_ENV/bin/python" all
  python3 util/run_tests.py security                   needs the gitleaks binary (or GITLEAKS_BIN)
  python3 util/run_tests.py --changed                  what the branch touches (vs origin/main)
  python3 util/run_tests.py --failed                   the failures of the last run, again
  python3 util/run_tests.py --list optional            what a selector selects; runs nothing

exit codes:
  0    every selected job passed (a job that failed alongside others and passed alone counts,
       and is listed)
  1    at least one job failed or timed out
  2    usage or configuration error: an unknown selector, a workflow it cannot parse
  3    nothing failed, but at least one selected job could not run (UNAVAILABLE), or the
       engine is missing or outside ENGINE_REQUIREMENT
  5    no test ran: -k matched nothing in any selected job
  130  interrupted; summary.json holds the jobs that finished

Logs: the primary checkout's tmp/run-tests/<checkout name>/<UTC stamp>/ (one log per step,
summary.json, summary.txt; never pruned). Full documentation: docs/REFERENCE.md,
§ Running Tests Locally."""

SPEC = rt.RepoSpec(
    project="juniper-data",
    script=__file__,
    lanes=(rt.unittest_lane(), rt.job_lanes()),
    opt_in=OPT_IN,
    strip_suffix="-tests",
    docs="docs/REFERENCE.md, 'Running Tests Locally'",
    description=_DESCRIPTION,
    epilog=_EPILOG,
)


if __name__ == "__main__":
    raise SystemExit(rt.main(SPEC))
