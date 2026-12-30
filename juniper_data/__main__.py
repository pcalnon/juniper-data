"""Entry point for running the JuniperData API with uvicorn."""

import argparse
import os
import sys


def main() -> int:
    """Run the JuniperData API server."""
    try:
        import uvicorn
    except ImportError:
        print("Error: uvicorn not installed. Install with: pip install 'juniper-data[api]'")
        return 1

    from juniper_logging import INFO, LEVELS, level_number, resolve

    from juniper_data.api.settings import Settings

    def _level_name(value: str) -> str:
        try:
            level_number(value)
        except ValueError as exc:  # a usage error, exit status 2, that lists the table
            raise argparse.ArgumentTypeError(str(exc)) from exc
        return value.strip().upper()

    parser = argparse.ArgumentParser(
        description="Run the JuniperData API server",
        prog="python -m juniper_data",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Host to bind to (default: from settings, which default to 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Port to bind to (default: from settings or 8100)",
    )
    parser.add_argument(
        "--storage-path",
        type=str,
        default=None,
        help="Path to dataset storage directory",
    )
    parser.add_argument(
        "--log-level",
        type=_level_name,
        default=None,
        metavar="LEVEL",
        help=f"Logging level, any case: {', '.join(LEVELS)} (default: JUNIPER_DATA_LOG_LEVEL, then JUNIPER_LOG_LEVEL, then INFO)",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for development",
    )

    args = parser.parse_args()

    settings = Settings()

    host = args.host if args.host is not None else settings.host
    port = args.port if args.port is not None else settings.port
    if args.storage_path is not None:
        os.environ["JUNIPER_DATA_STORAGE_PATH"] = args.storage_path
    if args.log_level is not None:
        # The app is built by a factory, in a child process under --reload, so the flag travels as the
        # application's variable: the app's Settings reads it and hands it to configure_logging.
        os.environ["JUNIPER_DATA_LOG_LEVEL"] = args.log_level

    # uvicorn's own loggers get the level the app's logging resolves (flag, JUNIPER_DATA_LOG_LEVEL,
    # JUNIPER_LOG_LEVEL, INFO), as a number: uvicorn knows only six of the table's names.
    log_level = resolve("level", app="data", object_value=args.log_level or settings.log_level, project_constant=INFO, parse=level_number).value

    uvicorn.run(
        "juniper_data.api.app:get_app",
        factory=True,
        host=host,
        port=port,
        log_level=log_level,
        reload=args.reload,
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
