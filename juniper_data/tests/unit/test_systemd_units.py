"""The systemd units' logging contract (LR-04 and LR-C4 of juniper-ml's logging requirements).

The user unit logs to the journal; the system template unit appends stdout to /var/log/juniper. Both
run in 12-factor mode, and the directory custom mode would use is one the sandbox lets them write.
"""

import re
import shutil
import subprocess  # nosec B404 - runs systemd-analyze with a fixed argv
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"
SERVICE = "juniper-data"
PREFIXES = ["JUNIPER_DATA"]
USER_UNIT = SCRIPTS / f"{SERVICE}.service"
SYSTEM_UNIT = SCRIPTS / f"{SERVICE}@.service"
UNITS = [USER_UNIT, SYSTEM_UNIT]
SYSTEMD_ANALYZE = shutil.which("systemd-analyze")
LOG_FILE = f"append:/var/log/juniper/{SERVICE}.log"


def _values(unit: Path, key: str) -> list[str]:
    return [line.partition("=")[2] for line in unit.read_text(encoding="utf-8").splitlines() if line.startswith(f"{key}=")]


def _env(unit: Path) -> dict[str, str]:
    return dict(entry.split("=", 1) for entry in _values(unit, "Environment"))


@pytest.mark.parametrize("unit", UNITS, ids=lambda unit: unit.name)
@pytest.mark.parametrize("prefix", PREFIXES)
def test_unit_runs_12factor_and_its_log_directory_is_writable(unit, prefix):
    env = _env(unit)
    assert env[f"{prefix}_LOG_MODE"] == "12factor"
    writable = [Path(path.lstrip("-")) for path in _values(unit, "ReadWritePaths")]
    directory = Path(env[f"{prefix}_LOG_DIR"])
    assert any(directory.is_relative_to(path) for path in writable), f"{directory} is outside ReadWritePaths={writable}"


def test_user_unit_leaves_its_output_to_the_journal():
    assert _values(USER_UNIT, "StandardOutput") == _values(USER_UNIT, "StandardError") == []


def test_system_unit_appends_both_streams_under_its_logs_directory():
    assert _values(SYSTEM_UNIT, "StandardOutput") == _values(SYSTEM_UNIT, "StandardError") == [LOG_FILE]
    assert _values(SYSTEM_UNIT, "LogsDirectory") == ["juniper"]
    # systemd opens the file before it creates LogsDirectory: without this step the first start fails (209/STDOUT).
    assert re.search(r"^#\s+sudo install -d .* /var/log/juniper$", SYSTEM_UNIT.read_text(encoding="utf-8"), re.MULTILINE)


def test_system_unit_install_creates_the_directory_a_new_clone_lacks():
    # A ReadWritePaths entry without "-" has to exist: systemd otherwise fails the start with 226/NAMESPACE.
    assert "/home/%i/Development/python/Juniper/juniper-data/data" in _values(SYSTEM_UNIT, "ReadWritePaths")
    assert re.search(r"^#\s+sudo -u alice mkdir -p \S+/juniper-data/data$", SYSTEM_UNIT.read_text(encoding="utf-8"), re.MULTILINE)


def test_system_unit_runs_as_its_instance_and_not_from_roots_home():
    assert _values(SYSTEM_UNIT, "User") == ["%i"]
    assert "%h" not in SYSTEM_UNIT.read_text(encoding="utf-8")


@pytest.mark.skipif(SYSTEMD_ANALYZE is None, reason="systemd-analyze is not installed")
@pytest.mark.parametrize("unit", UNITS, ids=lambda unit: unit.name)
def test_systemd_accepts_the_unit(unit, tmp_path):
    # The conda environment ExecStart names exists only on a deployment host; any executable will do here.
    text, count = re.subn(r"(?m)^ExecStart=\S+", f"ExecStart={sys.executable}", unit.read_text(encoding="utf-8"))
    assert count == 1
    copy = tmp_path / unit.name
    copy.write_text(text, encoding="utf-8")
    scope = ["--user"] if unit == USER_UNIT else []
    result = subprocess.run([SYSTEMD_ANALYZE, *scope, "verify", "--man=no", str(copy)], capture_output=True, text=True, check=False)  # nosec B603
    # An unknown key is a warning with status 0, and the host's own units may warn too: read the lines about this one.
    complaints = [line for line in result.stderr.splitlines() if SERVICE in line]
    assert (result.returncode, complaints) == (0, []), result.stderr
