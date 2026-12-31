"""The service starts with a Sentry DSN set, on the installed juniper-observability and sentry-sdk.

R15 of juniper-ml's R-OBS-SC-2 follow-ups. ``api/app.py``'s lifespan calls ``configure_sentry``, which
calls the real ``sentry_sdk.init``. The other Sentry tests here (``test_phase1d_security.py``'s SEC-10
class) replace ``sentry_sdk`` with a stand-in that has no ``VERSION``, which juniper-observability reads
as 2.x, so they pass whatever pair is installed. Two pairs raise ``TypeError`` at startup once a DSN is
set:

- juniper-observability 0.4.2 on any sentry-sdk 3.x: it passes ``send_default_pii`` and three more
  options that 3.0.0 removed;
- juniper-observability 0.4.3 on sentry-sdk below 2.35.0: ``Unknown option 'enable_logs'``.

The floors in ``pyproject.toml`` (``juniper-observability>=0.4.3``, ``sentry-sdk[fastapi]>=2.35.0,<4``)
keep both out. This test starts the app for real, so it fails on either pair.

It runs in a child interpreter because ``sentry_sdk.init`` installs its integrations for the whole
process: FastAPI's and Starlette's patch those classes, which every later test in the session would
inherit. The DSN names port 9 on the loopback address, where nothing listens, so anything the SDK sends
is refused and reaches no Sentry project. The child's DSN variables are blank, so nothing in the
developer's environment can point it at a real one, and ``SENTRY_AGENT_HINTS=0`` stops sentry-sdk
2.77.0 and 3.0.1 printing their setup advice when a coding agent runs the suite.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_DSN = "http://public@127.0.0.1:9/1"
_DSN_VARIABLES = (
    "SENTRY_DSN",
    "SENTRY_SDK_DSN",
    "JUNIPER_DATA_SENTRY_DSN",
    "JUNIPER_CASCOR_SENTRY_DSN",
    "JUNIPER_CANOPY_SENTRY_DSN",
    "CANOPY_SENTRY_DSN",
)
_REPORT_MARKER = "SENTRY-INIT-REPORT "
_REPO_ROOT = Path(__file__).resolve().parents[3]

# Starts the app the way the service does (``create_app`` + its lifespan), with a DSN set, then reports
# the client the lifespan's ``configure_sentry`` left. ``require_auth=False`` keeps an exported
# ``JUNIPER_DATA_REQUIRE_AUTH`` from failing the auth-posture check, which this test is not about.
_CHILD = """
import json
import sys

import sentry_sdk
from fastapi.testclient import TestClient

from juniper_data import __version__
from juniper_data.api.app import create_app
from juniper_data.api.settings import Settings

dsn, storage_path, send_pii = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
settings = Settings(sentry_dsn=dsn, sentry_send_pii=send_pii, storage_path=storage_path, require_auth=False)
with TestClient(create_app(settings=settings)):
    client = sentry_sdk.get_client()
    report = {
        "active": client.is_active(),
        "dsn": client.options.get("dsn"),
        "release": client.options.get("release"),
        "expected_release": "juniper-data@" + __version__,
        "sentry_sdk": sentry_sdk.VERSION,
    }
client.close(timeout=0)
print(MARKER + json.dumps(report), flush=True)
""".replace("MARKER", repr(_REPORT_MARKER))


@pytest.mark.skipif(importlib.util.find_spec("sentry_sdk") is None, reason="sentry-sdk is not installed (the observability extra)")
@pytest.mark.parametrize("send_pii", [False, True], ids=["send-pii-off", "send-pii-on"])
def test_app_starts_with_a_sentry_dsn_on_the_installed_sentry_sdk(send_pii: bool, tmp_path: Path) -> None:
    env = {**os.environ, **dict.fromkeys(_DSN_VARIABLES, ""), "SENTRY_AGENT_HINTS": "0"}
    argv = [sys.executable, "-c", _CHILD, _DSN, str(tmp_path / "datasets"), "1" if send_pii else "0"]
    proc = subprocess.run(argv, cwd=_REPO_ROOT, env=env, capture_output=True, text=True, timeout=45, check=False)
    assert proc.returncode == 0, f"the app did not start with a Sentry DSN set (exit {proc.returncode}); the child's stderr ends:\n{proc.stderr[-4000:]}"
    reports = [line.removeprefix(_REPORT_MARKER) for line in proc.stdout.splitlines() if line.startswith(_REPORT_MARKER)]
    assert len(reports) == 1, f"expected one report line, got stdout:\n{proc.stdout[-4000:]}"
    report = json.loads(reports[0])
    assert report["active"] is True, report
    assert report["dsn"] == _DSN, report
    assert report["release"] == report["expected_release"], report
