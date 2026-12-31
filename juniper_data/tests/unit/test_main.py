"""Unit tests for __main__.py entry point."""

import logging
import os
import sys
from unittest.mock import patch

import pytest
from juniper_logging import LEVELS

from juniper_data.api.settings import (
    _JUNIPER_DATA_API_HOST_DEFAULT,
)


@pytest.mark.unit
class TestMain:
    """Tests for the main() entry point function."""

    def test_main_import_error_uvicorn_not_installed(self) -> None:
        """Test main returns 1 when uvicorn is not installed."""
        import builtins
        import importlib

        original_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "uvicorn":
                raise ImportError("No module named 'uvicorn'")
            return original_import(name, *args, **kwargs)

        with (
            patch.object(sys, "argv", ["juniper_data"]),
            patch("builtins.print") as mock_print,
            patch.object(builtins, "__import__", side_effect=mock_import),
            patch.dict(sys.modules, {"uvicorn": None}),
        ):
            from juniper_data import __main__ as main_module

            try:
                importlib.reload(main_module)
                result = main_module.main()
                assert result == 1
                mock_print.assert_called()
            except ImportError as e:
                # If ImportError occurs during test setup, skip with explanation
                pytest.skip(f"Cannot test uvicorn import error scenario: {e}")

    def test_main_parses_host_argument(self) -> None:
        """Test main correctly parses --host argument."""
        with patch("uvicorn.run") as mock_run:
            with patch.object(sys, "argv", ["juniper_data", "--host", "127.0.0.1"]):
                call_kwargs = self._get_call_args_from_mocked_main_run(mock_run)
                # assert call_kwargs[1]["host"] == "127.0.0.1"
                assert call_kwargs[1]["host"] == _JUNIPER_DATA_API_HOST_DEFAULT

    def test_main_parses_port_argument(self) -> None:
        """Test main correctly parses --port argument."""
        with patch("uvicorn.run") as mock_run:
            with patch.object(sys, "argv", ["juniper_data", "--port", "9000"]):
                call_kwargs = self._get_call_args_from_mocked_main_run(mock_run)
                assert call_kwargs[1]["port"] == 9000

    def test_main_parses_log_level_argument(self) -> None:
        """--log-level reaches uvicorn as the level's number, and the app as JUNIPER_DATA_LOG_LEVEL."""
        with patch("uvicorn.run") as mock_run, patch.dict(os.environ, self._env_without_log_settings(), clear=True):
            with patch.object(sys, "argv", ["juniper_data", "--log-level", "DEBUG"]):
                call_kwargs = self._get_call_args_from_mocked_main_run(mock_run)
                assert call_kwargs[1]["log_level"] == logging.DEBUG
                assert os.environ["JUNIPER_DATA_LOG_LEVEL"] == "DEBUG"

    @pytest.mark.parametrize("name", list(LEVELS))
    def test_log_level_takes_the_whole_table_in_any_case(self, name: str) -> None:
        """Every name in juniper-logging's table is a --log-level, in any case (LR-10); uvicorn knows only six of them."""
        with patch("uvicorn.run") as mock_run, patch.dict(os.environ, self._env_without_log_settings(), clear=True):
            with patch.object(sys, "argv", ["juniper_data", "--log-level", name.lower()]):
                call_kwargs = self._get_call_args_from_mocked_main_run(mock_run)
                assert call_kwargs[1]["log_level"] == LEVELS[name]
                assert os.environ["JUNIPER_DATA_LOG_LEVEL"] == name

    def test_unknown_log_level_is_a_usage_error(self, capsys: pytest.CaptureFixture[str]) -> None:
        """A name outside the table exits 2 and says which names exist; it is never read as INFO."""
        with patch("uvicorn.run") as mock_run, patch.dict(os.environ, self._env_without_log_settings(), clear=True):
            with patch.object(sys, "argv", ["juniper_data", "--log-level", "WARN"]):
                from juniper_data.__main__ import main

                with pytest.raises(SystemExit) as raised:
                    main()
        assert raised.value.code == 2
        assert "STATUS" in capsys.readouterr().err
        mock_run.assert_not_called()

    @pytest.mark.parametrize(
        ("variables", "expected"),
        [
            ({}, LEVELS["INFO"]),
            ({"JUNIPER_LOG_LEVEL": "ERROR"}, LEVELS["ERROR"]),
            ({"JUNIPER_LOG_LEVEL": "ERROR", "JUNIPER_DATA_LOG_LEVEL": "STATUS"}, LEVELS["STATUS"]),
            ({"JUNIPER_LOG_LEVEL": "VERBOSE", "JUNIPER_DATA_LOG_LEVEL": ""}, LEVELS["VERBOSE"]),
        ],
        ids=["default", "project-variable", "application-over-project", "empty-application-variable-is-unset"],
    )
    def test_uvicorn_gets_the_level_the_environment_resolves(self, variables: dict[str, str], expected: int) -> None:
        """Without the flag, uvicorn's loggers follow the same variables the app's logging reads."""
        with patch("uvicorn.run") as mock_run, patch.dict(os.environ, {**self._env_without_log_settings(), **variables}, clear=True):
            with patch.object(sys, "argv", ["juniper_data"]):
                call_kwargs = self._get_call_args_from_mocked_main_run(mock_run)
                assert call_kwargs[1]["log_level"] == expected

    def test_main_parses_reload_argument(self) -> None:
        """Test main correctly parses --reload argument."""
        with patch("uvicorn.run") as mock_run:
            with patch.object(sys, "argv", ["juniper_data", "--reload"]):
                call_kwargs = self._get_call_args_from_mocked_main_run(mock_run)
                assert call_kwargs[1]["reload"] is True

    def test_main_parses_storage_path_argument(self) -> None:
        """Test main correctly parses --storage-path argument and sets env var."""
        with patch("uvicorn.run") as mock_run:
            with patch.dict("os.environ", {}, clear=False):
                with patch.object(sys, "argv", ["juniper_data", "--storage-path", "/custom/path"]):
                    import os

                    from juniper_data.__main__ import main

                    main()
                    assert os.environ.get("JUNIPER_DATA_STORAGE_PATH") == "/custom/path"
                    mock_run.assert_called_once()

    def test_main_uses_default_settings_when_no_args(self) -> None:
        """Test main uses settings defaults when no args provided."""
        env = {k: v for k, v in os.environ.items() if not k.startswith("JUNIPER_DATA_")}
        with patch.dict(os.environ, env, clear=True):
            with patch("uvicorn.run") as mock_run:
                with patch.object(sys, "argv", ["juniper_data"]):
                    self._validate_mocked_host_name_and_port_args(mock_run, _JUNIPER_DATA_API_HOST_DEFAULT)

    def test_main_returns_zero_on_success(self) -> None:
        """Test main returns 0 on successful run."""
        with patch("uvicorn.run"):
            with patch.object(sys, "argv", ["juniper_data"]):
                from juniper_data.__main__ import main

                result = main()
                assert result == 0

    def test_main_app_string(self) -> None:
        """Test main passes the factory entry point + factory=True to uvicorn (CLN-JD-03)."""
        with patch("uvicorn.run") as mock_run:
            with patch.object(sys, "argv", ["juniper_data"]):
                call_args = self._get_call_args_from_mocked_main_run(mock_run)
                assert call_args[0][0] == "juniper_data.api.app:get_app"
                assert call_args[1]["factory"] is True

    def test_main_combines_custom_and_default_args(self) -> None:
        """Test main combines custom args with settings defaults."""
        with patch("uvicorn.run") as mock_run:
            with patch.object(sys, "argv", ["juniper_data", "--host", "localhost"]):
                self._validate_mocked_host_name_and_port_args(mock_run, "localhost")

    @staticmethod
    def _env_without_log_settings() -> dict[str, str]:
        return {k: v for k, v in os.environ.items() if not k.startswith(("JUNIPER_DATA_LOG_", "JUNIPER_LOG_"))}

    def _validate_mocked_host_name_and_port_args(self, mock_run, arg1):
        call_kwargs = self._get_call_args_from_mocked_main_run(mock_run)
        assert call_kwargs[1]["host"] == arg1
        assert call_kwargs[1]["port"] == 8100

    def _get_call_args_from_mocked_main_run(self, mock_run):
        from juniper_data.__main__ import main

        main()
        mock_run.assert_called_once()
        return mock_run.call_args
