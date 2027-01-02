# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **`scripts/juniper-data@.service`, a systemd system unit** (PR 4.3 of juniper-ml's
  `notes/JUNIPER_2026-12-26_JUNIPER-ECOSYSTEM_LOGGING-IMPLEMENTATION-PLAN.md`; LR-04, LR-C4). It appends stdout and stderr
  to `/var/log/juniper/juniper-data.log`; the instance is the account it runs as. Create `/var/log/juniper` first, as its header
  shows: systemd opens the file before it creates `LogsDirectory`. `test_systemd_units.py` checks both units with
  `systemd-analyze verify`.

### Changed

- **`scripts/juniper-data.service` names its log mode, `JUNIPER_DATA_LOG_MODE=12factor`**, so its records go to the journal whatever
  juniper-logging would pick. It also sets `JUNIPER_DATA_LOG_DIR` to the checkout's `logs/`, which its sandbox can write, for
  a `.env` that asks for `custom`, and starts when `logs/` does not exist. Copy the unit again to get this.

### Fixed

- **`scripts/juniper-data@.service`'s install steps create `data/`.** A new clone has none, the unit's `ReadWritePaths` names it, and
  systemd then fails the start with status 226/NAMESPACE. Found by starting the unit under systemd 259 in a container; with
  the directory there it runs and logs to `/var/log/juniper/juniper-data.log`.
- **`POST /v1/datasets` can no longer save inside a conditional `PATCH`'s window.** 0.17.0 made every
  route that edits or deletes a dataset take `update_tags`' two locks, but a create did not:
  `save_versioned` never took the cross-process file lock, and took `_version_lock` only for a named
  dataset. So a create could land between a conditional `PATCH .../tags`' passed check and its write, and
  the `PATCH` then wrote its stale copy over it. Two creates of one id also both saved, so the later one
  replaced a create already answered `201`.
  - `POST /v1/datasets` and batch-create now check again, under both locks, that the dataset is absent. A
    create that finds it there writes nothing and answers with the stored dataset, as a cache hit does.
  - **A create holds the locks only to commit.** On LocalFS it compresses and writes its artifact to a
    temporary file first, outside the locks (`stage_save`). A store that stages nothing (every store but
    LocalFS) saves whole under them.
  - **Scope.** The guarantee holds across processes on one host with LocalFS, and within one process with
    the Redis and Postgres stores. It does not hold for `CachedDatasetStore`, whose cache fills write
    without either lock; the service wires LocalFS.
  - **The cost.** `_version_lock` is process-global: a delete, each dataset of a batch-tags and a create's
    commit each hold it, and every other lock taker in the process waits that long. For a named create that
    includes the listing that allocates its version, which reads every dataset's metadata unless it is
    cached.
- **A read no longer stalls the service while a writer holds the store's lock.** Every
  `GET /v1/datasets/{dataset_id}` and artifact download records an access, and `record_access` ran on the
  event loop, waiting for `_version_lock` and the file lock. A named create held `_version_lock` for its
  whole save, so a read during one stalled every request, `/v1/health` included, for seconds with a large
  dataset. A read now hands its access to a thread of its own and answers without waiting.
  - Reads of a dataset that arrive while its access is waiting are counted together, in one write.
  - `GET /{dataset_id}/access` waits for the accesses already handed over, so it counts every read answered
    before it. A recording that fails is logged by type only.
- **LocalFS locks sixteen fixed stripes, `locks/{0..f}.lock`, not one file per dataset id.** The per-id
  files were created on first use and never removed, so every write request naming an absent id left one
  behind, and on a volume out of inodes `DELETE`, batch delete and expired-dataset cleanup answered `500`
  for a dataset that had no lock file yet.
  - Taking a lock needs no free inode. A lock whose stripe cannot be created or opened takes the
    storage root itself, so a full volume can still be cleaned up after an upgrade, and `locks/` left by a
    run as another user stops nothing.
  - `locks/` and its stripes are opened without following a symlink. **Anything at `locks` that is not a
    real directory stops the store from opening.**
  - Two processes share a stripe for one dataset in sixteen, so a second process holding a stripe delays
    this process's lock takers on that stripe until it lets go.
  - **Upgrading: run one version against a storage directory at a time.** The per-id lock files an earlier
    version left are removed when the store opens, and a process still running that version locks those
    files, not the stripes, so the two do not exclude each other.
- **A stored file that leads out of the storage root is a generic `500`, not the caller's `400`.** It is
  logged by type only. `/filter` used to return the error's text, which names the dataset id, as its `400`
  detail; it now decodes its cursor before calling the store, so no store error's text reaches a detail.
  - Two routes answer the batch as usual: batch delete lists such an id in `not_found`, and batch-create
    reports the item failed, still logging the error with its traceback.
  - The artifact route still serves a dataset whose metadata file leads out of the root, without a
    validator, and no longer records an access for it. The attempt failed on every download, and asyncio
    logged a traceback carrying the dataset id.
  - A metadata file that does not parse is still answered `400`: a known issue.

### Security

- **`GET /v1/health/ready` no longer returns the storage path** (security audit finding SEC-F35). The route answers
  without authentication. The storage dependency's `message` is now `<n> datasets`, or `storage path not found or not a
  directory` with the 503, and that case logs the path at WARNING. Status codes and the body's keys are unchanged.

## [0.19.1] - 2026-12-30

### Security

- **`GET /v1/health/live` no longer returns an exception's text** (security audit finding SEC-F35; CodeQL
  `py/stack-trace-exposure`). The route answers without authentication, and its 503 body carried `str(exc)`: for a
  missing storage directory, the configured path. The body now says `storage path is not a directory`, or, when the
  tick raises, `liveness tick raised an exception; see the service log`. The path and the exception go to the log.
  Status codes and the body's keys are unchanged.
- **`juniper-data[api]` floors `juniper-logging>=0.2.1`** (was `>=0.1.1`; security audit finding SEC-F35, CodeQL
  `py/log-injection`), and the image runs it. In 12-factor mode, the default in a container, the service's text console
  wrote a carriage return, U+2028 or one of seven other line breaks in a logged string as it was, so a caller could
  write what reads as a second record; only a line feed was escaped. juniper-logging 0.2.1 escapes all ten.
  - The floor brings juniper-logging 0.2.0's one change too: an unset mode is `12factor` under systemd only when
    `JOURNAL_STREAM` names the process's own stdout or stderr. `scripts/juniper-data.service` logs to the journal, so it
    stays `12factor`, as containers do. A process that only inherited `INVOCATION_ID` (an IDE terminal, an agent
    session, a `nohup` launch) is now `custom` and also writes `data.<pid>.log`; `JUNIPER_DATA_LOG_MODE=12factor` keeps
    it to stdout.
  - pip moves `juniper-observability` to 0.5.1 with it, and `juniper-service-core` 0.9.0 to 0.9.1: the versions before
    them cap `juniper-logging<0.2.0`.
  - `requirements.lock` moves those three pins and no other: `juniper-logging` 0.1.2 -> 0.2.1,
    `juniper-observability` 0.5.0 -> 0.5.1 and `juniper-service-core` 0.9.0 -> 0.9.1.

## [0.19.0] - 2026-12-30

### Changed

- **Logging runs on juniper-logging, through juniper-observability 0.5.0** (PR 3.2 of juniper-ml's logging plan,
  `notes/JUNIPER_2026-12-26_JUNIPER-ECOSYSTEM_LOGGING-IMPLEMENTATION-PLAN.md`; LR-01, LR-02, LR-10, LR-37).
  - **Two modes**, chosen by `JUNIPER_DATA_LOG_MODE` or `JUNIPER_LOG_MODE`. `12factor` writes every record as one
    line to **stdout** and opens no file. `custom` writes the process's own file, `data.<pid>.log`, under
    `JUNIPER_DATA_LOG_DIR` (default `$XDG_STATE_HOME/juniper/data/logs`), and the console. Unset, the mode is
    `12factor` in a container, under Kubernetes or under systemd, and `custom` elsewhere.
  - **BREAKING for a log reader**: records went to stderr in the line `<asctime> [<LEVEL>] <logger>: <message>`.
    They now go to stdout (and, in custom mode, a file) in juniper-logging's line, with an ISO 8601 UTC timestamp in
    milliseconds. A run outside a container now also writes a log file.
  - **The whole level table**: TRACE, VERBOSE, DEBUG, INFO, STATUS, AUDIT, WARNING, ERROR, CRITICAL and FATAL, in any
    case, for `--log-level` and `JUNIPER_DATA_LOG_LEVEL`. **An unknown level or format stops startup**, where it was
    read as INFO or text: `Settings` refuses it, and `--log-level` exits 2 and lists the table.
  - **`JUNIPER_LOG_LEVEL` and `JUNIPER_LOG_FORMAT` now reach the service.** `Settings.log_level` and `log_format`
    default to `None` (were `"INFO"` and `"text"`), so an unset value no longer outranks the project-wide variables.
    The order is `--log-level` or a `Settings` argument, `JUNIPER_DATA_LOG_<PARAM>`, `JUNIPER_LOG_<PARAM>`, then
    juniper-logging's default.
  - **`--log-level` now sets the service's level.** It reached only uvicorn's loggers before; it is exported as
    `JUNIPER_DATA_LOG_LEVEL` for the app the factory builds. uvicorn receives the resolved level as a number, so
    `--log-level VERBOSE` and `FATAL` no longer fail in uvicorn with `KeyError`.
  - **The image no longer sets `JUNIPER_DATA_LOG_LEVEL=INFO`**, which outranked `JUNIPER_LOG_LEVEL`. Its level is
    still INFO unless a variable names another.
  - `juniper-data[api]` requires `juniper-observability>=0.5.0,<0.6.0` (was `>=0.4.3`), `juniper-logging>=0.1.1,<0.3.0`
    (new, direct) and `juniper-service-core>=0.7.2,<0.10.0` (was `<0.9.0`).
  - **The image's lock** moved, regenerated by the lockfile workflow on this change: `juniper-observability` 0.4.4 ->
    0.5.0 and `juniper-service-core` 0.7.2 -> 0.9.0, with two new pins, `juniper-logging` 0.1.2 and
    `juniper-config-tools` 0.1.2. Nine more pins move by a minor or patch version: `fastapi` 0.168.3 -> 0.170.4,
    `numpy` 2.5.5 -> 2.6.0, `curl-cffi` 0.17.1 -> 0.18.0, `anyio` 4.16.0 -> 4.17.0, `annotated-types` 0.8.0 -> 0.9.0,
    `httpx2` and `httpcore2` 2.18.1 -> 2.18.4, `peewee` 4.5.3 -> 4.5.5 and `python-dotenv` 1.2.4 -> 1.2.5.

### Removed

- **`conf/logging_config.yaml`, `conf/logging_config-CANOPY.yaml` and `conf/logging_config-CASCOR.yaml`** (LR-37).
  No code read them. Four bash conf files (`conf/get_code_stats.conf`, `get_file_lines.conf`,
  `get_module_filenames.conf`, `get_file_todo.conf`) named the first in a variable nothing used; those lines are gone.
  The bash logging files (`conf/logging.conf`, `logging_functions.conf`, `logging_colors.conf`) are read by the
  `util/` scripts and stay.

### Tests

- **The precedence table runs against the source tree and the built wheel** (LR-33, LR-73):
  `juniper_data/tests/unit/test_logging_precedence.py` takes `juniper_logging.testing.precedence_cases`, applies the
  four layers that have a route into juniper-data (a `Settings` argument, `JUNIPER_DATA_LOG_LEVEL`,
  `JUNIPER_LOG_LEVEL`, juniper-logging's default) through the app's real lifespan, and CI's Build Package job runs it
  against the wheel it built. juniper-data has no logger class, logging config file or level constant, so the other
  four layers have no route.

## [0.18.1] - 2026-12-24

### Changed

- **`juniper-data[api]` installs beside juniper-cascor 0.15.0: the `juniper-service-core` range is `>=0.7.2,<0.9.0`**
  (was `>=0.7.2,<0.8.0`; juniper-data#577). juniper-cascor 0.15.0 requires `juniper-service-core>=0.8.0,<0.9.0`, so
  pip refused `juniper-data[api]` 0.18.0 and cascor 0.15.0 in one environment.
  - juniper-data imports only `enforce_auth_posture` from service-core, and no juniper-data code changed after 0.18.0.
    With service-core 0.8.0 installed, CI's unit selection gives 2729 passed and 14 skipped, and its integration
    selection 74 passed (Python 3.13).
  - The floor and `requirements.lock` stay at 0.7.2, so the image does not change service-core.
- **The image's dependency lock moved**: 23 of the 61 pins of `requirements.lock`, through #566, #571 and #574. The
  major version is `pyarrow` 26.0.1 -> 27.0.0. The service stack: `fastapi` 0.165.0 -> 0.168.3, `starlette` 1.10.0 ->
  1.11.2, `uvicorn` 0.55.0 -> 0.58.0, `uvloop` 0.23.0 -> 0.24.0, `pydantic-settings` 2.16.3 -> 2.16.4, `sentry-sdk`
  3.0.2 -> 3.1.0 and `prometheus-client` 0.26.0 -> 0.27.0. The data stack: `huggingface-hub` 2.5.0 -> 2.8.0, `yfinance`
  1.8.0 -> 1.9.0 and `curl-cffi` 0.17.0 -> 0.17.1. The other twelve pins move by a minor or patch version.

### Fixed

- **The CI/CD docs no longer say the Dependabot secret store lacks `CODECOV_TOKEN`** (#569, finding D18-21 of the
  0.18.0 release-day review). It has held the token since 2026-11-04 (11:18:44 UTC), so a run that Dependabot
  triggers uploads coverage with it: run 47920551710 (2026-12-07) logged `Secret source: Dependabot` and
  `Token set from input`. `docs/ci_cd/CICD_MANUAL.md` (0.4.12), `docs/ci_cd/CICD_REFERENCE.md`'s `CODECOV_TOKEN` row
  (0.4.12) and `docs/REFERENCE.md` (0.4.16) now say both stores hold it, and from when.

## [0.18.0] - 2026-12-05

### Changed

- **A correction to 0.17.0's notes: #437 changed a contract, and they did not mark it breaking** (P3 D-07,
  Overtoad ruling 2026-11-06). Since 0.17.0, `equities_seq` is a `regression` generator at `generator_version`
  6.0.0, so an artifact minted at 6.0.0 stores `null` for `n_classes` and `class_distribution`, which a 5.0.0
  artifact filled in. A client that reads either field from an `equities_seq` artifact minted by 0.17.0 or later
  gets `null`; one minted earlier keeps its values under its own `dataset_id`. `CHANGELOG.md`'s `[0.17.0]` entry
  for #437 now carries the BREAKING tag; the 0.17.0 Release body and its artifacts are unchanged.
- **BREAKING (default): the equities generators record every symbol they lose, refuse a lost requested one by
  default, guard the return targets, and say whether the price response carried the action
  columns** (W5.7 of juniper-ml
  `notes/JUNIPER_2026-10-03_JUNIPER-RECURRENCE_EQUITIES-END-TO-END-AUDIT-AND-DEVELOPMENT-PLAN.md`:
  F-P5, F-P6, F-P8; the motivating case is
  `notes/JUNIPER_2026-10-04_JUNIPER-RECURRENCE_EQUITIES-CV-BLOWUP-INVESTIGATION.md` §1.1, two mints
  of one `dataset_id` 85 s apart, the second lacking the action columns and served as complete).
  - **The default changes.** A request that names its symbols and loses some of them now gets **422**, where
    0.17.1 minted a silently partial dataset; one that gets no usable data for any of them still gets the older
    `No data could be retrieved` (400). A caller that relied on the silent shrink sends `allow_truncation: true`
    (or the deployment sets `JUNIPER_DATA_EQUITIES_ALLOW_TRUNCATION`) and reads `data_quality.dropped_symbols`.
  - **Lost symbols (F-P5).** Both generators let the universe shrink in silence: a ticker whose
    download raised was logged and skipped, one that returned nothing was logged at INFO and
    skipped, and the artifact was indistinguishable from a complete one. The conditioning loop is
    now one shared `EquitiesGenerator._condition_universe`, which records each lost ticker with its
    reason, and `_apply_incomplete_policy` treats a lost **requested** symbol like an unrescued
    fundamental: **422** `IncompleteDataError` under the shut gate (`rows_affected` 0; the message
    offers `allow_truncation` only, since no rows exist for `incomplete_rows` to accept or drop),
    minted without it and recorded under **`data_quality.dropped_symbols`** (symbol → reason) with a
    WARNING under the open gate. A lost ticker of the default universe is recorded, never refused.
    For `equities_seq` a ticker that conditions to too few rows for one window is a loss too,
    classified before the policy; it keeps its `ticker_vocab` slot with zero windows, so the code
    allocation — and every existing `dataset_id`'s arrays — are unchanged.
  - **The close guard (F-P6).** `return` / `log_return` over a zero, negative or non-finite
    `close` / `next_close` produced ±Inf / NaN in `y_reg`, caught only by the recurrence reader
    after the artifact was minted and cached. `_check_return_target_inputs` refuses per ticker,
    before the target is computed, with a **400** `ValueError` naming the symbol, the row count
    and the first offending session. `next_close` is not guarded (a zero price is a value there).
  - **The action columns (F-P8).** `_condition_one` zero-filled `dividend` / `split_ratio` when the
    response lacked them, with no log line, under the comment "absent means none happened".
    yfinance adds both columns, zero-filled, under `actions=True`, so an absent column is an
    anomalous response (or a cache file written from one). The zero-fill is unchanged; the
    generator now logs it at WARNING and records **`data_quality.actions_present`** (symbol → bool,
    every symbol in the arrays). It cannot tell an incomplete response from "no actions in range",
    so this is recorded, never refused: refusal is a request-level choice. The `equities_seq`
    module docstring and `docs/REFERENCE.md` § Equities Data Quality Annotation document that
    **`dataset_id` is request-addressed** and the meta `checksum` is the content fingerprint.
  - `build_data_quality_meta` gains `dropped` / `actions_present` and returns `None` only when every
    category is clean; the block gains `dropped_symbols` and `actions_present` (both always present
    when the block exists). The `symbols` field description states the rule.
  - **`generator_version` is not bumped** (`equities` 5.0.0, `equities_seq` 6.0.0), as for W1.8: a
    refused request mints nothing, and every request that still mints emits the arrays it emitted
    before. An artifact whose `data_quality` has no `actions_present` key predates this change.
  - Pins: `juniper_data/tests/unit/test_equities_producer_guards.py` (new, 35 tests). The OHLCV
    fixtures of the equities test modules now carry `Dividends` / `Stock Splits` columns — the
    real shape of a yfinance response — so a fixture without them is the anomaly under test;
    `test_absent_action_columns_mean_zero_not_missing` asserts the annotation, and the four
    skip-branch tests (`test_unknown_symbol_skipped_not_fatal`,
    `test_generate_skips_ticker_whose_download_raises`, `test_generate_handles_ticker_with_no_data`,
    `test_generate_skips_ticker_shorter_than_lookback`) open the gate and assert the record.
  - Applied by juniper-ml `util/ad-hoc/2026-10-19_apply_w5_7_producer_guards.py`.
- **The CI/CD and product docs record the `@claude` checkout pin, what `Documentation Links` runs, the Gitleaks
  ruleset, and all 16 generators with their sequence windowing.** Four Cursor fleet drafts (juniper-data#509, #510,
  #511, #515) from juniper-ml's 2026-11-06 flood-4 census, carried as one change on `main` at `28078558`, with 70 of
  their claims re-checked against `main` and the pinned upstream sources. Each touched doc's stamp is bumped once.
  - `@claude` on an open pull request (#509): claude-code-action v1.0.265 checks out the head SHA it loaded, and fails
    with `was updated after the trigger` when the branch moved at or after the mention.
    `docs/ci_cd/CICD_REFERENCE.md` § Open pull request checkout, plus troubleshooting in the manual and quick start.
  - `Documentation Links` is four commands, and pre-commit runs only the first (#510): the link check, then
    `juniper-lint-workflow-paths`, `juniper-lint-agents-md-version` and `juniper-lint-agents-md-header`
    (`juniper-ci-tools` 0.9.1). `agents-md-touch-up.yml` verifies the date and never commits.
  - The Gitleaks ruleset, the 8.24.3 engine pin and each event's scan range (#511): `CICD_MANUAL.md` § Gitleaks
    ruleset and `CICD_REFERENCE.md` § Gitleaks engine.
  - All 16 registered generators, and a new `docs/REFERENCE.md` § Sequence Windowing (#515), linked from
    `DEVELOPER_CHEATSHEET.md`, `DOCUMENTATION_OVERVIEW.md`, `QUICK_START.md` and `USER_MANUAL.md`.
  - **Corrected on the way in.**
    - `CICD_REFERENCE.md`'s pin table still had `actions/setup-python` at v7.0.0 (`5fda3b95…`), although #507 moved
      all seven workflows that use it to v7.1.0 (`6d4fd22b…`). #509 also called the other rows unchanged since
      2026-10-29, but #503 had added `agents-md-touch-up.yml` to the `actions/checkout` row. The table was re-derived
      from all 14 workflows: 15 rows (18 pinned actions), and no other row disagrees.
    - #511 quoted gitleaks' refusal of a rule with no regex as `both regex and path are empty`. 8.24.3 prints
      `both |regex| and |path| are empty, this rule will have no effect` (`config/rule.go`), which the manual now
      quotes. Its troubleshooting entry said the self-test fails before collection; with parity required and no
      binary, collection succeeds and the tests that need the binary error at setup.
    - The claude-code-action version and the `0.17.1` versions are dated rather than stated as the current pins. A
      closed pull request's branch comes from the default branch, not its base. Locally the link-check hook runs only
      when the commit includes a `.md` file; CI's `Pre-commit` job runs it on every push, so there a red link check
      beside a green `Pre-commit` points at the two resolving different `juniper-doc-tools` releases.
- **The docs record how the failed-auth throttle keeps and drops rows, the image `Publish manifest` gates, the
  TestPyPI install check and `scripts/check_module_coverage.py`'s two `PASS` lines.** One Cursor fleet draft
  (juniper-data#521) from round 2 of juniper-ml's flood-4 disposition, carried on `main` at `4f04fc8d`, with its
  claims re-checked against `main`'s code and workflows. Each touched doc's stamp is bumped once.
  - `docs/REFERENCE.md` § Failed-Auth Throttle Retention: when a window ends, what cleanup keeps, the 10,000-row cap,
    and the six `test_middleware.py` tests that pin them. `DEVELOPER_CHEATSHEET.md` links it from two rows.
  - `docs/REFERENCE.md` § TestPyPI install check and § Publish manifest gates, linked from `CICD_MANUAL.md`,
    `CICD_REFERENCE.md` and `DEVELOPER_CHEATSHEET.md` (`CICD_QUICK_START.md` links the manifest gates only).
  - The pre-push coverage hook's `PASS` lines, in `docs/REFERENCE.md` § Coverage Gates, the three CI/CD docs and
    the cheat sheet.
  - **Corrected on the way in.**
    - #521's pin table missed the three `FailedAuthThrottle` tests juniper-data#518 added, which pin the section's
      rollover, cleanup and cap claims. All six are listed.
    - It said the cap keeps "the most recently recorded" rows. The trim keys on `window_start`, the first failure
      of a window, so a source that keeps failing inside one window can be dropped before sources that failed
      less recently.
    - A cheat-sheet row's symptom was `PASS: All` printed with a module under 85%, which the script never prints.
      The symptom is now a push that passes with a module under 85%.
    - Three troubleshooting entries explained `manifest list references ... verified build digests` by the pushed
      digest being an OCI index. The merge job already resolves that, so they now say the error means the list
      does not name exactly the images the build jobs verified.
    - "Four checks ... fail the run for a reason the job used to be able to miss" now reads "Five checks ... can fail
      the run": the workflow's history does not show the four listed as fixes, and the CPU-only `docker run` that ends
      `Verify published image is CPU-only` is a fifth.
    - It said `latest` is added only on a release, and that a manual run adds only `dispatch-<sha>` because the semver
      rules match nothing on that event. metadata-action's semver rules read the ref, not the event, and its default
      `latest=auto` flavor adds `latest` to a non-prerelease match, so a manual run from a `vX.Y.Z` tag re-points
      `X.Y.Z`, `X.Y` and `latest`.
    - A release whose tag the semver rules missed has already pushed `:latest` when the version-tag check fails it.
      `docs/REFERENCE.md` says so, in place of a "Do not" about a green merge job that applied only `:latest`,
      which that check makes impossible.
- **`make coverage` runs CI's per-file coverage gate too, so it can now fail where it used to pass (Overtoad ruling
  2026-11-01).** `util/run_coverage.bash` (0.2.0) adds `--cov-report=json:reports/coverage.json` to the unit-lane run.
  After the aggregate gate and `scripts/check_module_coverage.py`'s advisory listing, it runs
  `juniper-coverage-gap-map --coverage-json reports/coverage.json --enforce`, the `Unit Tests + Coverage` step: 90%
  statement coverage per file, 95% pooled per sub-module.
  - **The tool.** `juniper-ci-tools` was not a project dependency. When `juniper-coverage-gap-map` is not on `PATH`,
    the script exits 2 before the tests and names CI's pin, which was then
    `pip install "juniper-ci-tools>=0.9.0,<0.10.0"`. Since #555 (under `### Added`) the `test` extra carries
    `juniper-ci-tools>=0.10.1,<0.12.0`, which the script names instead.
  - **The docs.** `Makefile`, `AGENTS.md` and `docs/REFERENCE.md` § Coverage Gates said it skipped the per-file gate,
    and now say it runs it.
  - **Measured locally.**
    - Without the tool on `PATH`, the script exits 2 at once and runs no test.
    - With `juniper-ci-tools` 0.9.1 on `PATH`, the whole script exits 0 in 114 s. The results: 2,213 tests passed,
      aggregate 97.82%, and `Enforcing gate: PASS  (per-file statement >= 90.0%, sub-module pooled >= 95.0%)`.
  - **Where it was found.** juniper-data#500's lane, carried in juniper-ml's flood-3 record
    (`notes/JUNIPER_2026-10-08_JUNIPER-ECOSYSTEM_CURSOR-FLOOD-3-DISPOSITION.md` §4).
- **`agents-md-touch-up.yml` pins `actions/checkout` to a commit SHA (Overtoad ruling 2026-11-01).** It checked out with
  the `v7.0.1` tag, the one exception to the SHA pins in `.github/workflows/`. It now uses
  `3d3c42e5aac5ba805825da76410c181273ba90b1  # v7.0.1`, the SHA that tag resolves to and the one the other workflows
  use. `docs/ci_cd/CICD_REFERENCE.md` drops the exception and lists the workflow in the pin table. The same tag pin
  stood then in the other seven repositories' copies of this workflow, juniper-ml's included; each of the seven
  has since moved to the same SHA pin.
- **A failed Bandit SARIF upload, or a missing SARIF, now fails `Security Scans` on a pull request (Overtoad ruling
  2026-10-30).** `.github/workflows/ci.yml`'s upload step is `continue-on-error: ${{ github.event_name != 'pull_request' }}`,
  as in juniper-cascor#735, and on a PR it runs even when bandit wrote no SARIF. The required `Bandit` check is created
  by code scanning from that upload, so before this a failed upload, or a bandit that wrote no file
  (juniper-canopy#780's failure), left the PR waiting for a context that never posted while `Security Scans` stayed
  green. Every other event keeps the old tolerance: the `hashFiles` guard skips the step when there is no SARIF, and a
  failed upload leaves the job green. `docs/REFERENCE.md` § GitHub Actions Workflows says so. Found in the 2026-10-08
  flood-3 disposition (juniper-ml `notes/JUNIPER_2026-10-08_JUNIPER-ECOSYSTEM_CURSOR-FLOOD-3-DISPOSITION.md` §8).
- **`notify-consumers.yml` tells juniper-canopy about a release too.** The matrix is
  `[juniper-recurrence, juniper-canopy]`: canopy's `juniper-data Schema Drift` workflow (juniper-canopy#777,
  merged 2026-10-27) listens for `juniper-data-published`, sets no `run-name:`, and checks the released
  version's generator schemas against its snapshots. `docs/REFERENCE.md`, `docs/ci_cd/CICD_MANUAL.md` and
  `docs/ci_cd/CICD_REFERENCE.md` name both consumers, and `test_notify_consumers_dispatch.py` pins the two-repo
  matrix. `CROSS_REPO_DISPATCH_TOKEN` can dispatch into canopy: the `workflow_dispatch` re-send for 0.17.1, run
  just after the merge (2026-10-30, run 41027844552), started canopy's `juniper-data Schema Drift` for 0.17.1
  (run 41027857909), which passed.
- **Temporary files go in the repo's gitignored `tmp/`, never `/tmp` (Overtoad directive, 2026-10-26), and the
  Overtoad's rulings on it are applied.** `/tmp/` is ignored, the one test that wrote under `/tmp` uses
  `tmp_path`, and `AGENTS.md` § Temporary files carries the rule and the rulings, retention included.
  `juniper-check-doc-links` passes `--exclude tmp` in the pre-commit hook and in CI, and `.dockerignore` lists
  `tmp/` (beside the `*.tmp` file suffix); nothing keeps pytest out of it, and counting scripts are to choose
  their scope as to `tmp/` deliberately (the Overtoad's revised ruling).
- **The image's dependency lock moved** (`requirements.lock`): Dependabot #480, #485, #491, #504, #506, #526, #544,
  #548 and #557, the lock moves in #525 (under `### Security`), #554 and #555, and #561. From 0.17.1's image to this
  one, 56 pins differ. The wheel's declared requirements move only where this release's other entries say (#554's
  floors, #555's `juniper-ci-tools` in the `test` extra, and the `juniper-service-core>=0.7.2` floor under
  `### Security`); this entry is the image (`Dockerfile:33` installs the lock).
  - **Replaced or removed.** `huggingface-hub` 1.33.0 -> 2.5.0 takes `httpx2` and `httpcore2` (2.17.0, with
    `truststore` 0.10.5) in place of `httpx` 0.28.1 and `httpcore` 1.0.9 (#480). `aiohttp`, which `fsspec` pulled,
    leaves with `aiohappyeyeballs`, `aiosignal`, `attrs`, `frozenlist`, `multidict`, `propcache` and `yarl` (#544,
    which also moved `fsspec` to 2026.9.0 and `datasets` to 5.2.0). `python-dateutil` 4.0.0 drops `six` and takes
    `tzdata` 2026.6, and `yfinance` 1.8.0 drops `multitasking` (#491, #504, #506).
  - **Major versions.** `sentry-sdk` 2.71.0 -> 3.0.2: 3.0.0 came with #548, and the Sentry DSN entry under `### Fixed`
    has what it broke and how #554 repaired it. Also `pillow` 12.3.0 -> 13.0.0, `pyarrow` 25.0.1 -> 26.0.1,
    `python-dateutil` 2.9.0.post0 -> 4.0.0, `cachetools` 7.2.0 -> 8.0.5 and `soupsieve` 2.10 -> 4.1.4.
  - **The service stack.** `fastapi` 0.142.2 -> 0.165.0, `starlette` 1.7.0 -> 1.10.0, `uvicorn` 0.54.0 -> 0.55.0,
    `pydantic` 2.13.5 -> 2.14.4, `pydantic-settings` 2.15.0 -> 2.16.3, `juniper-observability` 0.4.1 -> 0.4.4 (0.4.4
    came with #557) and `juniper-service-core` 0.7.1 -> 0.7.2 (`### Security` has the two patches).
  - **The data stack.** `pandas` 3.0.6 -> 3.1.2, `numpy` 2.5.3 -> 2.5.5, `datasets` 5.0.1 -> 5.2.0, `yfinance`
    1.7.0 -> 1.8.0 and `curl-cffi` 0.16.3 -> 0.17.0. The other 20 pins move by a minor or patch version.

### Added

- **`equities_seq` takes an opt-in scale-free `feature_set` (juniper-data#560).** `"levels"`, the default, is the 15
  level columns, unchanged. `"log_return_range"` replaces them with `log_return` = ln(close_t / close_{t-1}) (a
  ticker's first row uses its own open) and `log_range` = ln(high_t / low_t). It is R4 of juniper-ml's
  `notes/JUNIPER_2026-12-01_JUNIPER-RECURRENCE_LMU-EQUITIES-SKILL-STUDY.md` (D, F.1), whose prototype of these two
  inputs raised the LMU's linear/GCV mean cross-validated r² on the absolute next-day return from -0.934 to +0.077.
  - **Only the columns of `X` change.** The rows, windows, dates, `dt`, `target_dt` and both targets are what the same
    request returns under `"levels"`. The fundamentals options still decide which rows exist.
  - **No existing `dataset_id` moves.** `EquitiesSeqParams` leaves the field out of `model_dump()` while it holds
    the default, so a request that omits it or states `"levels"` hashes, and stores `meta.params`, exactly as before.
    Pinned against three ids computed on `main` before the field. `generator_version` stays `6.0.0`.
  - **Refusals (400):** `normalize_features=true` with the scale-free set, decided before the cache; and a ticker with
    a non-positive or non-finite price that a column reads.
  - It matches the study's `ret_range` prototype, to float32 rounding, on every step of a window but the first, where the prototype used the
    window's own open as the previous close. `docs/REFERENCE.md` § equities_seq Feature Set and the API reference
    document it; `tests/unit/test_equities_seq_feature_set.py` pins it.
- **`util/run_tests.py` runs any subset of the tests locally, with the commands CI runs.** A thin `RepoSpec` over the
  shared engine, `juniper_ci_tools.run_tests` in juniper-ci-tools 0.10.1: step 5 of § 4.3 of juniper-ml's
  `notes/JUNIPER_2026-11-26_JUNIPER-ECOSYSTEM_RUN-TESTS-ENGINE-EXTRACTION-PROPOSAL.md`. It reads the lanes from the
  workflows on every run: `unit-tests` and `integration-tests` (`all`), and `security`, `slow-tests` and
  `slow-or-integration-tests` (`optional`). `slow-tests` is optional because its `if:` runs it only on a schedule or by
  hand; `security` is opted in, since it needs the gitleaks binary. `docs/REFERENCE.md` § Running Tests Locally
  documents it, and `AGENTS.md` lists it in place of the coverage command, which `docs/REFERENCE.md` keeps.
  - **The pin is `juniper-ci-tools>=0.10.1,<0.12.0`** (the Overtoad's ruling B of 2026-11-30, § 9.4 of juniper-ml's
    `notes/JUNIPER_2026-11-29_JUNIPER-ECOSYSTEM_RUN-TESTS-ENGINE-0-11-0-DESIGN.md`): in the `[test]` extra, which
    every job that runs pytest installs through `.[all]`, in the script's `ENGINE_REQUIREMENT`, and in `ci.yml`'s per-file
    gate and `dependency-docs` installs, which were `>=0.9.0,<0.10.0` and would have replaced the engine with 0.9.1.
    0.10.0 cannot read `slow-tests`' `rc=0` / `|| rc=$?` step, so the script refuses it, and an engine at 0.12.0 or later,
    as it refuses a missing one: it names the install and exits 3. `ci.yml`'s `docs` job, `sequence-safety.yml` and
    `main-verify.yml` keep `>=0.9.0,<0.10.0`: they install juniper-ci-tools alone, and no lane reads them.
  - `util/run_coverage.bash` (0.2.1) names the new range when `juniper-coverage-gap-map` is missing, and
    `test_run_coverage_gates.py` pins it. `docs/REFERENCE.md` § Coverage Gates, `docs/testing/TESTING_QUICK_START.md`
    and the three CI/CD docs name it for the per-file gate and `dependency-docs`; each touched doc's stamp is bumped once.
  - `juniper_data/tests/unit/test_run_tests.py` (`unit` marker, so `unit-tests` collects it) pins the spec against the
    real workflows and the docs, through the engine's public API only.
- **CI runs the unit tests on Python 3.15 as well, as an informational leg that blocks nothing.** Phase 1 of the
  ecosystem's Python 3.15 migration (the Overtoad's request of 2026-11-14): 3.15 results are reported, and no merge,
  commit or deployment waits on them.
  - `unit-tests` gains `Unit Tests + Coverage (Python 3.15 on ubuntu-latest)`, an `include` entry with
    `experimental: true`. The job's existing `continue-on-error: ${{ matrix.experimental == true }}` applies to that
    leg alone, so a red 3.15 leg leaves `needs.unit-tests.result`, the Quality Gate and the jobs that
    `needs: [unit-tests]` unchanged. The context is not in ruleset 14748749.
  - Measured on juniper-data#538 (run 43655144734), with the 3.15 leg failed on purpose by a temporary last step: the
    leg's check read `failure`, the Quality Gate printed `Unit Tests: success` and passed, and `build`,
    `integration-tests`, `dependency-docs` and `docker-build` ran. Every real step of that leg passed on CPython
    3.15.2: 2401 passed, 14 skipped, 98.12% coverage.
  - `scheduled-tests.yml`'s `Slow / Integration Tests` matrix gains the same informational 3.15 leg. Its job name now
    spells out the `(<version>)` suffix GitHub used to append, so the three existing legs post the same names.
  - `requires-python`, the classifiers, the mypy and ruff targets, pre-commit and the Docker base are unchanged.
  - `docs/ci_cd/CICD_MANUAL.md`, `docs/ci_cd/CICD_REFERENCE.md` and `docs/REFERENCE.md` describe the leg.
- **The daily `Scheduled Tests` workflow also runs the 41 benchmarks, untimed, as a smoke run.** The Overtoad's ruling
  of 2026-11-14: `scheduled-tests.yml`'s selector `-m "slow or integration"` becomes
  `-m "slow or integration or performance"`, so the pytest-benchmark benchmarks in `juniper_data/tests/performance/`
  (marked `performance`, which no workflow selected) run on each of its daily legs: 3.12, 3.13, 3.14 and the
  informational 3.15 leg. The lane now collects 130 tests (was 89): the 41 are added and none is lost.
  - Timing stays off. `pyproject.toml`'s addopts pass `--benchmark-disable` and the workflow passes no
    `--benchmark-enable`, so pytest-benchmark calls each benchmarked function once and records no statistics. The lane
    catches a benchmark that breaks, not one that slows down.
  - It gates no pull request: the workflow runs only on its schedule and on manual dispatch, and no ruleset requires
    its contexts. A failure on the 3.15 leg fails neither its job nor the run (`continue-on-error`).
  - Measured with the step's own command in fresh virtual environments holding the `[all]` dependencies (pytest
    9.2.0, pytest-benchmark 5.3.1): 130 passed, the 41 included, on CPython 3.14.4, 3.12.16 and 3.15.2. The 41 took
    about 0.2 s of test time there, and the lane's wall time moved by less than its run-to-run spread, because the
    lane already imports every test module before it deselects any. Run on their own, they took 2.2 s (3.14) and
    1.4 s (3.12).
  - `juniper_data/tests/unit/test_scheduled_tests_selector.py` (new, 4 tests, in the unit lane) pins the selector,
    the untimed run, the default shell and the two triggers. Seven mutants of the workflow and of the addopts each
    fail it.
  - `AGENTS.md`, `docs/testing/TESTING_MANUAL.md` and `docs/testing/TESTING_REFERENCE.md` said that no workflow runs
    the benchmarks; they now say that this lane runs them, untimed. `docs/REFERENCE.md`'s Scheduled Tests row, the two
    testing documents and a comment in `juniper_data/tests/integration/test_security_integration.py` quote the new
    selector.
- **Tests pin the coverage gates, the Bandit SARIF upload, the image `Publish manifest` job, the TestPyPI install
  check and the failed-auth throttle.** Five Cursor fleet drafts (juniper-data#512, #513, #514, #516, #517) from
  juniper-ml's 2026-11-06 flood-4 census, carried as one change on `main` at `28078558`.
  - `test_bandit_sarif_upload.py`, `test_check_module_coverage.py` and `test_run_coverage_gates.py` (#512) pin the
    upload step's `if` and `continue-on-error`, `scripts/check_module_coverage.py`'s pass-with-warnings summary, and
    `util/run_coverage.bash` behind `make coverage` (#502, #503).
  - `test_publish_image_manifest_identity.py` (#513) and `test_publish_manifest_tag_gates.py` (#514) run
    `publish-image.yml`'s own shell under `bash -e`, as the runner does, with a stub `docker`: the digest-identity
    check, then the tag gates (no tags, both linux arches, a release's `X.Y.Z` tag) and the job's `if` and `needs`.
  - `test_testpypi_install_verify.py` (#516) runs `publish.yml`'s `Verify TestPyPI install` step with stub `sleep`,
    `pip` and `python`: TestPyPI only, `--no-deps`, and a failed install or version check fails the step.
  - `test_middleware.py` gains three `FailedAuthThrottle` tests (#517): the cap drops the oldest rows, cleanup keeps a
    row until two windows have passed, and a rolled-over window counts the next failure as 1.
  - **Fixed on the way in.**
    - #514 ran `/usr/bin/bash`, which macOS does not have, so the required `Python 3.12 on macos-latest` lane failed
      it. It now resolves `bash` from the `/usr/bin:/bin` its shell sees, as #513 does, and fails rather than skips
      when there is none there.
    - #513 and #514 ran the steps under `bash -eo pipefail` and called that GitHub's default. A step that names no
      `shell:` runs as `bash -e {0}` (the v0.17.1 `Publish manifest` log shows `/usr/bin/bash -e {0}`); naming
      `shell: bash` is what adds pipefail. Both now run `bash -e`, and their docstrings say so.
    - #516's docstrings said the step compares the installed version with the tag. It only reads the installed
      metadata; pip's `juniper-data==<version>` pin is what matches the tag. Its assert message said a named shell
      drops `-e`: `shell: bash` and `shell: sh` keep it, and only a custom template such as `bash {0}` drops it.
- **Tests pin the request-body cap at exactly `max_bytes`, the lost-symbol refusal under an explicit `false`, the
  sequence-window cut equalities and the three-way temporal clamp.** Four Cursor fleet drafts (juniper-data#520, #522,
  #523, #524) from round 2 of juniper-ml's flood-4 disposition, carried as one change on `main` at `4f04fc8d`.
  Production behaviour is unchanged.
  - `test_request_body_exact_cap.py` (#520): `RequestBodyLimitMiddleware` delivers a body of exactly `max_bytes`,
    declared or chunked with no `Content-Length`, and answers 413 one byte later without running the route; a cap of
    0 still accepts an empty body. `test_middleware.py` sends no body at the cap or one byte over it, so it stays
    green when either comparison becomes `>=`.
  - `test_equities_lost_symbol_gate.py` (#522): an explicit `allow_truncation=false` still refuses a lost requested
    symbol with `IncompleteDataError` on `equities` and `equities_seq` while `JUNIPER_DATA_EQUITIES_ALLOW_TRUNCATION`
    is on, `incomplete_rows='drop'` included. The 422 body names the alphabetically first eight symbols, and
    `IncompleteDataError.unrescued` keeps every one. `docs/REFERENCE.md` § Equities Data Quality Annotation says so
    under "A lost requested symbol is refused by default", and its Pins table lists the class.
  - `test_sequence_windowing_cut_boundary.py` (#523): `window_one_ticker` puts a target that lands on a cut in the
    later split, and the embargo keeps a window whose first step is on the cut. `test_sequence_windowing_leakage.py`
    stays green when those `<` comparisons become `<=`; the `_sequence.py` module docstring now says so.
  - `test_temporal_split_indices.py` (#524): `temporal_split_indices` keeps a row in each partition from three rows
    up (and not below), rounds half to even, and refuses ratios that sum to 1.0.
  - **Fixed on the way in.**
    - #520's chunked-body docstring said checking each chunk on its own, or using `>=`, "accepts the cross and rejects
      the exact landing". Each mistake does one of the two: a per-chunk check accepts the cross, and `>=` rejects the
      exact landing. The docstring now says which.
    - #522 put its pin row above `TestCloseGuard` and `TestDescriptorAndError`, whose File cell reads "same", so both
      would have named the new file. The row now follows them.
    - #522's docstring said the explicit-`false` tests stay green if the lost-symbol site ORs an explicit `false`
      with the deployment opt-in. The gate is shared: an `or` in `_resolve_incomplete_policy` already fails
      `test_equities_seq_deployment_policy.py`. What they miss is the lost-symbol branch itself, and the docstring
      now says that.
    - #524's docstring said the leakage property test stays green if this helper stops reserving a row for each
      partition. It asserts a non-empty validation split, and failed when the validation row was dropped. It misses
      the train and test rows, which is what the docstring now says.
- **A telemetry test that runs on every FastAPI the floor admits.** In
  `juniper_data/tests/unit/test_api_app.py`, #454's `test_create_app_disables_fastapi_native_telemetry` reads
  `app._telemetry` and skips below FastAPI 0.142. There `telemetry=` is not a parameter, and FastAPI keeps it, as
  given, in `app.extra`. The new `test_create_app_passes_the_telemetry_opt_out_on_every_fastapi` reads whichever the
  installed FastAPI has, so it runs there too. It sets `FASTAPI_OTEL_AUTO_CONFIGURE=true` before building the app:
  from 0.143 an omitted `auto_configure` takes its default from that variable, so a dropped `auto_configure` reads
  `True`; the other four switches default to `True` anyway.
  - Measured against 11 mutants of `create_app`'s `telemetry=` (the keyword removed, each switch dropped, each turned
    on), under `JuniperData`'s FastAPI 0.137.0 and under 0.163.1. The new test fails on all 22 runs and passes on the
    unmutated source. The ported test skips on 0.137.0 and passes on 0.163.1 with `auto_configure` dropped.

### Fixed

- **The republish job copies nothing a release run did not pass, and the install check can mint no credential**
  (rulings 1 and 2 of 2026-11-16; the port of juniper-cascor#777, the one-artifact template's sweep, to
  juniper-data#543's entry below, template verbatim).
  - **The install check has a job of its own** (ruling 2). `Verify the TestPyPI install` needs `Publish to TestPyPI`,
    and `Publish to PyPI` needs both. It installs the package TestPyPI serves, so it holds `contents: read` alone: no
    environment and no `id-token`. Until now the check ran in the TestPyPI job, so pip and the check ran with that
    job's OIDC token-request variables in their environment (the check read only the package's metadata). It keeps its
    `setup-python` (3.12), its `--no-deps` install from TestPyPI alone and its metadata check, now run from
    `$RUNNER_TEMP`; it reads the release's tag through the step's `env`, never pasted into the script by an expression,
    and it checks nothing out. `Publish to TestPyPI` drops its checkout and `setup-python` and holds `id-token: write`
    alone, so the job that can mint runs only the template steps and the upload. The new job's name holds "TestPyPI",
    so juniper-ml's release-train ceremony reads its failure as `HALT_TESTPYPI`.
  - **The install retries, then names index lag.** After its 30 s wait it makes the template's 5 tries, 10 s apart,
    and after the fifth failed install fails with "… is not installable from TestPyPI after 5 tries (index lag?):
    Re-run failed jobs; a real failure repeats".
  - **The check finds the package, not only its metadata** (R4-5 of the sweep's review). `importlib.util.find_spec`
    locates `juniper_data` without running it (an import needs `python-dotenv`, absent under `--no-deps`), and the
    check fails unless it is found with an origin, through `SystemExit`, which `PYTHONOPTIMIZE` keeps where it would
    strip an `assert`. A wheel that held the metadata alone passed before. The line it prints names the version and
    where the package was found, with no "OK" before the check has passed.
  - **The republish job refuses unless the tag's release run passed its TestPyPI jobs** (ruling 1).
    `Find the release run's artifact` takes the tag's newest release run, whether or not its artifact has expired, and
    refuses unless `Publish to TestPyPI` and `Verify the TestPyPI install` concluded success in their latest attempt
    (`GET actions/runs/{id}/jobs?filter=all`, each job's record with the highest attempt); it refuses as well when the
    tag has no release run. Until now it copied TestPyPI's files whatever the release run's jobs concluded.
  - **`PUBLISH_TAG_PREFIX: v`**, the template's third parameter: the republish job takes the version from a tag only
    after it, so a `juniper-data-v<version>` tag is refused before any request. The build guard repeats the prefix,
    since a job-level `if:` cannot read `env`, and its comment notes that a future `rc*` or `hf*` tag convention must
    widen it.
  - **Comments**, from the template: the republish job's no longer says the ceremony never reads a dispatch run (since
    juniper-ml#2592 its monitor does), and the PyPI job's says TestPyPI's record witnesses the files the run built,
    whose wheel the install check installed.
  - **`notify-consumers` is unchanged** (`needs: pypi`) and `notify-consumers.yml` is not touched: a republish dispatch
    still skips it, and `docs/ci_cd/CICD_MANUAL.md` gives the `gh workflow run notify-consumers.yml` command that
    re-sends it once the republish's `Verify PyPI serves exactly these files` passes.
  - **Docs.** `docs/ci_cd/CICD_MANUAL.md` (0.4.10), `docs/ci_cd/CICD_REFERENCE.md` (0.4.10), `docs/REFERENCE.md`
    (0.4.13), `docs/ci_cd/CICD_QUICK_START.md` (0.4.7) and `docs/DEVELOPER_CHEATSHEET.md` (0.4.9) state the install
    job and the republish job's gate, and the ladder's new facts: when rung 1 refuses; that a TestPyPI job which failed
    on index lag is re-run ("Re-run failed jobs" uploads the same bytes, which the index accepts) while a failed
    install check needs a new patch version; that a failed `Verify PyPI serves exactly these files` comes after the
    upload, where a mismatch needs a new patch version and a check that gave up waiting takes "Re-run failed jobs" on
    the run whose check gave up (the release run, or the republish's dispatch run), within 30 days of that run; and
    which tags the ladder covers.
  - **Pins**, in `juniper_data/tests/unit/test_publish_one_artifact.py` (125 cases, 67 before): the new job's
    name, `needs`, permissions and lack of an environment; the PyPI job needing both TestPyPI jobs; each job's keys,
    runner and exact steps, each by its name and action; no `continue-on-error` and no `if:` beyond the listed ones;
    no `PIP_*` variable in any `env`; each build step's command; the install step's exact script and commands, run from
    `$RUNNER_TEMP`; no `skip_existing` and no `attestations: false`; retention of exactly 90 days; the workflow's name
    ending in "to PyPI"; and the prefix with its guard. The template steps and the republish job are pinned, as
    before, by the digest of each parsed step, now taken at `f5ed30177766` (#777's merge), and, new, by the sha256 of
    each block's text, comments included: a YAML comment outside a run script was invisible to the parsed digests and
    to juniper-ml's cross-repo checker, which compares parsed YAML. Both are taken with every `uses:` reduced to its
    action's name (SWEEP item 23), so a Dependabot bump of an action needs no re-port, and a new case pins each action
    to one ref. The rehearsals run the new find step against the stand-in GitHub API (no release run, a failed
    upload, a failed or unfinished install check, a failed build, a job a re-run carried over, with and without
    GitHub's copies, a failure a re-run repaired, a "Re-run all jobs" whose second attempt failed, each listing order,
    a listing over two pages, an older run that passed behind a newer one that failed, and both prefixes), the fetch
    step against a release run and a TestPyPI that name different files, the install step's own shell against stand-in
    `pip`, `python` and `sleep`, and its package check against a real interpreter, `PYTHONOPTIMIZE` set or not.
    The new `juniper_data/tests/unit/test_publish_docs_bounds.py` (2 cases), the port of #777's, reads the JSON
    checks' polls, interval and request timeout and the install check's tries and waits from `publish.yml`, and
    requires the docs to state them. `test_testpypi_install_verify.py` follows the step into its job: the tag
    through `RELEASE_TAG`, the check run from `$RUNNER_TEMP`, and five failed installs before the lag error. Each of
    51 edits to a copy of the workflow (five of them to a copy of a doc), one at a time, fails the tests.

- **`AGENTS.md` no longer lists `/docs`, `/openapi.json` and `/redoc` as auth-exempt.** `EXEMPT_PATHS`
  (`juniper_data/api/constants.py`) holds the three health paths, `/metrics` and `/metrics/` (APD-DATA-024). The API
  Documentation list no longer says the explorers can be "disabled via configuration". It now says what
  `create_app` does: `/docs` and `/redoc` are mounted only while no API key is set, and `/openapi.json` is always
  served, behind the key once one is set. The file is 8 characters shorter, within its memory budget.

- **PyPI now receives the files TestPyPI took: `publish.yml` builds once, and the run checks every upload by sha256
  against TestPyPI** (the Overtoad's directive of 2026-11-15: "deploy to pypi should send the same artifact that was
  already sent to testpypi. an identical hash check, of the artifacts after testpypi deploy and prior to pypi deploy,
  might also be helpful here to prevent this from slipping through the cracks again."). The `testpypi` and `pypi` jobs
  each ran `python -m build`, so PyPI served a second build of every release: the 0.17.1 wheel is `cce2c167…` on PyPI
  and `3b8f1a84…` on TestPyPI, 0.17.0's `680c37b5…` against `2842d5b1…`, and 0.16.0's `8560d60c…` against
  `ead4708d…`, and each of those sdists differs too (both indexes' JSON, read on 2026-11-15). A port of
  juniper-cascor#763 and #767, whose template steps it copies verbatim.
  - **Build once.** A new job, `Build and Validate`, runs the commands both publish jobs ran (`pip install build
    twine`, `python -m build`, `twine check dist/*`) once, records `SHA256SUMS`, and uploads `dist/` and `SHA256SUMS`
    as one artifact, `juniper-data-dist`, kept 90 days so it outlives the `pypi` gate (at most 30 days) and the 30-day
    re-run window. Its guard, `startsWith(github.event.release.tag_name, 'v')`, matches every juniper-data release
    tag (the 15 before this release, and `v0.18.0`) and the guard `publish-image.yml` applies to the same release
    event; a dispatch has no release tag, so it
    builds nothing. On a re-run attempt its first step, `Reuse an earlier attempt's artifact`, finds the run's
    artifact and skips every later step: download-artifact takes the newest artifact of a name, so a rebuild would
    become the file PyPI receives.
  - **TestPyPI.** `Publish to TestPyPI` checks the downloaded files against `SHA256SUMS`, uploads them, and requires
    TestPyPI's JSON for the version to list exactly those files with those sha256. It polls up to 20 times, 15 s
    apart, while a file is missing, and fails at once on another sha256 or a file the run did not build. The install
    check follows, unchanged.
  - **PyPI.** `Publish to PyPI` keeps its `pypi` environment and gate and no longer checks out or builds anything. It
    checks the same artifact against `SHA256SUMS`, checks TestPyPI's JSON again, uploads, and checks PyPI's JSON.
  - **Only the jobs that upload hold `id-token: write`.** The workflow-level grant becomes `permissions: {}`.
    `Build and Validate` gets `contents: read` and `actions: read`, `Publish to TestPyPI` `contents: read` and
    `id-token: write`, and `Publish to PyPI` `id-token: write`, so the build, which runs the build backend, can mint no
    OIDC token.
  - **Recovery, in the Overtoad's order (ruling of 2026-11-15).** A `workflow_dispatch` from the release tag with
    `republish_from_testpypi` runs only the new job `Republish the tested files (dispatch only)`, behind the same
    `pypi` gate. It builds nothing: it downloads the version's files from TestPyPI, checks each against TestPyPI's JSON
    and, while the release run's artifact exists, against its `SHA256SUMS`, uploads them, and checks PyPI's JSON. If
    that fails, within 30 days of the release run, "Re-run failed jobs" on it; after that, cut a new patch version.
    Never "Re-run all jobs". A dispatch runs the workflow file at its tag, so a tag cut before this change has no
    republish dispatch.
  - **`notify-consumers` is unchanged** and still runs only after the `pypi` job of a release run. A republish
    dispatch skips it, because it needs `pypi` and sends the release's tag; `docs/ci_cd/CICD_MANUAL.md` gives the
    `gh workflow run notify-consumers.yml` command that re-sends it.
  - Unchanged too: the `release: published` trigger (no `push: tags`), the `testpypi` and `pypi` environments, the job
    names `Publish to TestPyPI` and `Publish to PyPI` (juniper-ml's release-train ceremony tells the publish jobs apart
    by them), the build commands, the install check, and `publish-image.yml`. A build failure now fails
    `Build and Validate` rather than `Publish to TestPyPI`.
  - **Pins**: the new `juniper_data/tests/unit/test_publish_one_artifact.py` (67 cases), ported from
    juniper-cascor's. The static cases pin the wiring, each job's exact steps in order, what the workflow kept, and
    each template step and the republish job, by digest, to juniper-cascor's `publish.yml` at `675884888f5a`. That is
    a snapshot: a template change in juniper-cascor must be re-ported here and the digests updated with it. The
    rehearsals run each template step's own Python, extracted from `publish.yml`, against a stand-in index and GitHub
    API on 127.0.0.1. 17 mutations of the workflow, applied one at a time, each fail it.
    `test_notify_consumers_dispatch.py` passes unchanged. `test_testpypi_install_verify.py` passes too, and gains a
    comment on its tag-without-`v` case: the build's guard now keeps such a tag from a release run's install check,
    and the case stays because it pins the step's own `${VERSION#v}`, which strips at most one `v` and needs none.
  - Docs: `docs/ci_cd/CICD_MANUAL.md` (0.4.9) § One artifact, checked against TestPyPI and § Recovering a release that
    did not reach PyPI; `docs/ci_cd/CICD_REFERENCE.md` (0.4.8), `docs/REFERENCE.md` (0.4.12),
    `docs/ci_cd/CICD_QUICK_START.md` (0.4.6) and `docs/DEVELOPER_CHEATSHEET.md` (0.4.8).

- **A failing informational Python 3.15 leg no longer shows as a failed check** (the Overtoad's report of 2026-11-15:
  the 3.15 tests "are supposed to produce an informational message without affecting the ability of code to commit,
  push, PR, or merge"). juniper-data#538 measured the gap here: with its 3.15 leg failed on purpose (run
  43655144734), the Quality Gate passed but the leg's own check read `failure`. A pull request with such a leg shows
  a red X and "Some checks were not successful", its merge state reads `UNSTABLE`, and `gh pr checks` and any tool
  that reads every check call it failing. The 3.15 unit leg passed on `main` when this merged (2026-11-15), so none showed red then.
  - Every step of `ci.yml`'s `unit-tests` and of `scheduled-tests.yml`'s `slow-or-integration-tests` now carries an
    `id` and `continue-on-error: ${{ matrix.experimental == true }}`, so on the 3.15 leg a failing step neither stops
    the job nor turns its check red. A last step, `Report the informational Python 3.15 result`
    (`if: always() && matrix.experimental == true`), reports each failed step as a `::warning` annotation and as a
    table in the job summary, and emits a `::notice` when every step passed. The blocking legs are unchanged: the
    expression is false on them. The Quality Gate and its `needs:` are untouched.
  - Measured on juniper-ml#2578 (head `91591864`): its `Regression Tests (Python 3.15)` check concluded `success`
    while two of its steps failed, and carried the warning annotation naming them.
  - Applied by juniper-ml's `util/ad-hoc/2026-11-15_py315_informational_green_legs.py` (juniper-ml#2578), a textual
    edit checked by re-parsing the workflow: the same steps in the same order plus the report step, and no other job
    changed.

- **`scripts/check_module_coverage.py` no longer prints `PASS: All N modules >= 85.0%` right after listing modules
  below 85%.** The per-module threshold only warns, so when any module was warned the closing line now reads
  `PASS: aggregate >= 80.0%; K of N modules below 85.0% (warned above, not enforced)`. Exit codes are unchanged.
  Left over from juniper-data#500.
- **A rate-limited or throttled caller is told to wait until the window actually rolls over: `Retry-After` and
  `X-RateLimit-Reset` round up and are never 0 (the Overtoad's flood-4 round-2 ruling, "Both in round 2").**
  `juniper_data/api/security.py`:
  - `RateLimiter.check` returned `int(window - elapsed)` on the rejected and the allowed path, with no floor. A
    sub-second remainder became `0`, so the 429 in the last second of every window said `Retry-After: 0`, telling the
    client to retry at once into the same rejection; any other fractional remainder was under-reported (9.4 s left
    said 9). Both paths now return `RateLimiter._seconds_until_reset`, `max(1, math.ceil(window - elapsed))`.
  - `FailedAuthThrottle.check` floored its wait at 1, so it never said 0, but it truncated too: 9.4 s left said 9,
    and a client obeying `Retry-After` woke while the window was still closed. It now rounds up with the same floor.
    A caller who is not blocked still gets `retry_after` 0.
  - This is juniper-service-core's formula (APD-SVCCORE-004 for its `RateLimiter`, juniper-ml#2524 in 0.7.2 for its
    `FailedAuthThrottle`); juniper-data keeps its own copy of that code. For every window a float holds exactly, a
    remainder is never 0 at either call, so the floor is defensive.
  - `test_retry_after_rounds_up.py` pins it with a frozen clock, through `SecurityMiddleware`'s headers too. 31 of its
    47 tests fail on the old code. `docs/REFERENCE.md` (§ Rate-Limit Window, § Failed-Auth Throttle Retention,
    § Non-ASCII API Keys) and `docs/DEVELOPER_CHEATSHEET.md` say how the wait is rounded.
- **The CI/CD documentation's other stale lines, left over from juniper-data#500.**
  - `docs/ci_cd/CICD_MANUAL.md`: the trigger matrix no longer says `ci.yml` runs on feature/fix pushes (removed
    2026-08-13). The job graph and count cover all 14 jobs, with new sections for `async-route-audit`, `docker-build`
    and `memory-budget`. The `docs` job runs `juniper-check-doc-links`, not the removed `scripts/check_doc_links.py`.
    The publish stages read as they run: neither sets `attestations`, so the pinned action's default (`true`)
    applies; the TestPyPI check reads the installed version instead of importing; and the PyPI stage has no install
    check.
  - `docs/ci_cd/CICD_REFERENCE.md`: the jobs table adds `async-route-audit`, `docker-build`, `memory-budget` and the
    macOS leg, gives `security` Python 3.12, and names the Quality Gate's nine `needs:`. The hook table gives bandit
    1.9.4 and adds markdownlint and the two missing local hooks. Ruff's settings are 320 and `py312`.
  - `docs/ci_cd/CICD_QUICK_START.md`: step 4 runs the CI docs job's `juniper-check-doc-links` command.
  - `.github/workflows/ci.yml`: a comment no longer says the removed inline link checker is kept as a revert path.
- **The Quality Gate no longer reads a cancelled conditional lane as a pass**
  (`.github/workflows/ci.yml`; juniper-ml
  `notes/JUNIPER_2026-10-08_JUNIPER-ECOSYSTEM_CURSOR-FLOOD-3-DISPOSITION.md` §4).
  `dependency-docs`, `security`, `integration-tests` and `docker-build` failed the gate only on
  exactly `failure`, so a lane cut short by a newer push or a manual cancel, or any result other
  than `failure`, printed `Quality Gate PASSED`. They now pass on `success` or `skipped` only.
  `skipped` stays a pass because these lanes do not run on every event: the "failure=error,
  skipped=OK" design that `5147f6a` recorded. Nothing cancels one of them by design, so accepting
  `cancelled` was a side effect of the `== "failure"` test, not a choice. Each lane is also its own
  required context, so a cancelled one already blocked the merge; the gate now agrees.
  - Pin: `juniper_data/tests/unit/test_quality_gate_results.py` asserts that `cancelled`, `""`,
    `Failure` and `Success` fail the gate for each of the four lanes (16 new cases, each failing
    against the old predicate) and that `success` and `skipped` pass. Its earlier assertion that
    `cancelled` passes is the one this change reverses.
  - `docs/ci_cd/CICD_MANUAL.md` § Quality Gate and § Job: `required-checks` say the same. The
    latter also listed `dependency-docs` and `security` as success-only and omitted `docker-build`.
- **44 of `test_security.py`'s 116 tests never ran in CI; the module is now marked `unit`**
  (`juniper_data/tests/unit/test_security.py`; the Overtoad's ruling 17 of 2026-11-09 in juniper-ml's Cursor flood-4
  arc, recorded in §8 of
  `notes/JUNIPER_2026-11-06_JUNIPER-ECOSYSTEM_CURSOR-FLOOD-4-DISPOSITION.md`). CI's unit lane runs
  `pytest -m "unit and not slow" juniper_data/tests/unit` and no conftest auto-marks, so the four classes that
  carried no `unit` mark -- `TestAPIKeyAuth` (18 tests), `TestRateLimiter` (15), `TestSecurityModuleFunctions` (5)
  and `TestApiKeysSettingsValidator` (6) -- were collected, deselected and never run there; only a local `pytest`
  ran them. The module now sets `pytestmark = pytest.mark.unit` (62 of the 103 unit modules carry a module-level `pytestmark` that includes `unit`), so a class
  added later cannot repeat the gap. The three class decorators it makes redundant are gone, and the two
  docstrings that described the gap are corrected.
  - Selection, collected on main `272ff615`: the unit lane took 2,271 of the unit directory's 2,411 tests and now
    takes 2,315. The 44 it adds are exactly the module's deselected tests; no other lane's selection moves.
  - The 44 pass on Python 3.12, 3.13 and 3.14 under the unit lane's marker selection (the whole lane on a local free-threaded 3.14), and
    in 20 repeated runs. Two of the 44 sleep 1.1 s each. Each of three one-line breaks of the code they pin fails at least one of them: `APIKeyAuth`
    keeping blank keys (APD-DATA-003), `RateLimiter._get_key`'s `ip:unknown` fallback, and
    `Settings._parse_api_keys`' list-branch filter. With each break in place, the unit lane as main selected it
    still passed (all 2,271 selected; 2,264 passed, 7 skipped locally): only the 44 caught any of the three.
  - Not changed here: 178 more tests in 9 other files ran in no CI lane (an unmarked class or module, or a
    class marked only `api` or `performance`, which no lane selected). This release carries both follow-ups: the
    next entry gives 137 of them a lane, and under `### Added` the daily `Scheduled Tests` workflow runs the
    other 41, the benchmarks.
- **137 more tests ran in no CI lane; each now runs in the unit lane or the integration lane** (the Overtoad's ruling
  of 2026-11-12 in juniper-ml's Cursor flood-4 arc, ruling 25 in §8 of
  `notes/JUNIPER_2026-11-06_JUNIPER-ECOSYSTEM_CURSOR-FLOOD-4-DISPOSITION.md`; the method is juniper-data#529's). A
  lane selects by directory and by marker, `pyproject.toml` sets `--strict-markers`, and no conftest marks a test by
  its directory, so these tests were collected, deselected and never run in CI; only a local `pytest` ran them.
  - 96 in five `juniper_data/tests/unit/` modules lacked the `unit` mark: all of `test_phase1d_security.py` (35),
    `test_local_fs_path_traversal.py` (28) and `test_r2_1_2_wire_compat.py` (7), plus `TestCacheAgainstRealStores`
    in `test_metadata_cache.py` (17) and `TestErrorSurfaceContract` in `test_api_app.py` (9). Each module now sets
    `pytestmark = pytest.mark.unit`, so a class added later cannot repeat the gap, and the seven class decorators
    that makes redundant are gone.
  - 29 sat in `juniper_data/tests/api/test_batch_operations.py`, a directory no pull-request lane collects (its
    classes carried `api` marks at most, which no lane selects). The module is now
    `juniper_data/tests/unit/test_batch_operations.py` with the `unit` mark. It needs nothing the unit lane lacks: a
    `TestClient` over an in-memory store, like `test_api_routes.py` beside it. The `tests/api/` package, then empty,
    is removed, and `TestBatchEndpoints`' docstring in `test_api_routes.py`, which described the gap, is corrected.
  - 12 in `juniper_data/tests/integration/test_security_integration.py` lacked the `integration` mark. The module
    now sets `pytestmark = pytest.mark.integration`, so the integration lane and `scheduled-tests.yml` run it.
  - Selection, collected on main `3cf8867c`: the unit lane takes 2,540 tests (was 2,415), the integration lane 74
    (was 62) and `scheduled-tests.yml` 89 (was 77). Each of the 137 added was selected by no lane before. No lane
    loses a test, and no test body changed.
  - All 137 passed as they stood on main. They pass in their lanes on Python 3.12 and 3.14, and in 20 repeated
    runs on each; one sleeps 1.05 s. The unit lane's coverage gates do not move (one more line of
    `storage/local_fs.py` is covered). For each of the seven modules, a one-line break of the code it pins fails
    at least one of its newly run tests: `/metrics` mounted without its trusted-IP wrapper, `_validate_dataset_id`
    without its `..` check, `LocalFSDatasetStore.save` without its cache invalidation, the app's
    `RequestValidationError` handler left unregistered, a renamed readiness dependency key, `SecurityMiddleware`
    exempting no path, and batch-create answering 201 after creating nothing. With the break in place, the first
    four pass the unit lane and the integration lane as main selected them: only the newly run tests see them.
  - Left in no lane by this change: the 41 benchmarks in `juniper_data/tests/performance/` (marked `performance`,
    which no workflow then selected). `docs/testing/TESTING_MANUAL.md` and `docs/testing/TESTING_REFERENCE.md` gave
    "Benchmarks disabled by default" as their CI behaviour; both then said that no workflow runs them, as did
    `AGENTS.md`. The `Scheduled Tests` entry under `### Added` gives the benchmarks a lane, and all three now say
    so. The manual states the directory-and-marker rule. `docs/REFERENCE.md` and `AGENTS.md` no longer list
    `tests/api/`.
- **The lockfile regen can no longer commit an empty `requirements.lock`**
  (`.github/workflows/lockfile-update.yml`). The GraphQL payload was built with
  `--arg contents "$(base64 -w0 requirements.lock)"`. A failure inside a command substitution that
  is passed as an argument does not trip `set -e`, so a failed encode would have become a signed
  commit of an empty lockfile (latent: GNU `base64` does not fail on `ubuntu-latest`). The encode
  is now its own assignment, which `set -e` does stop, and an empty result is refused with
  `::error::base64 produced an empty payload -- lockfile NOT committed` before `gh` runs.
  - Pins: `juniper_data/tests/unit/test_lockfile_signed_commit.py` gains three cases, each
    asserting a non-zero exit, no `gh` call and no payload file: a `base64` stub that exits 1, one
    that exits 0 and prints nothing, and an emptied lockfile under the real GNU `base64` (skipped
    off Linux where `base64` has no `-w`, like the payload case beside it). All three fail against
    the old step, which exits 0 and prints `Signed lockfile commit`.
  - On a runner whose `base64` has no `-w` (CI's macOS leg), the encode now stops the step, where
    the old step went on with an empty payload. So the suite installs a stand-in for exactly
    `base64 -w0 FILE` there, and the cases about what follows the encode (a GraphQL error, a
    failing `gh`, a missing target) still reach their path. Without it,
    `test_graphql_errors_are_not_a_signed_commit` and `test_a_failing_gh_is_not_a_signed_commit`
    failed on that leg. Linux always runs the real `base64`.
- **The lockfile regen's own failure message never printed: a GraphQL error ended the step at the `gh` line**
  (`.github/workflows/lockfile-update.yml`, banner 0.1.1, which `docs/ci_cd/CICD_REFERENCE.md` 0.4.9's workflow table now gives). `gh api graphql` exits 1, not 0, on a response that
  carries GraphQL `errors` (it writes the body to stdout and `gh: <message>` to stderr; cli/cli
  `pkg/cmd/api/api.go`, `processResponse`), and on an HTTP failure. Called bare under `set -euo pipefail`, that
  exit ended the commit step before its `.errors` check, so
  `createCommitOnBranch failed — lockfile NOT committed:` was unreachable and a failing run would have logged only gh's line.
  The step now captures gh's exit status and stderr, prints gh's message with the `CROSS_REPO_DISPATCH_TOKEN`
  value masked, and fails with its own diagnostic: the GraphQL `errors`, gh's exit status and what to do, or,
  when the response carries no `errors`, `gh api graphql failed` and the branch to check, because that log
  cannot show whether the commit landed. A successful run prints what it printed before. A port of
  juniper-canopy#814, under the Overtoad's ruling 26 (2026-11-12) of the Cursor flood-4 evaluation.
  - Pins: the stub `gh` in `juniper_data/tests/unit/test_lockfile_signed_commit.py` now fails as the real CLI
    does (the body on stdout, then its message on stderr, then the exit status). Five new tests (eight cases) pin
    both diagnostics, the mask and gh's exit status; all eight fail against the old step, where the 31 existing
    cases pass. The compare-and-swap case also pins a successful run's exact stdout and empty stderr.
- **Docs and workflow comments that described behaviour the code does not have** (same record,
  §4):
  - `docs/DEVELOPER_CHEATSHEET.md` linked `../AGENTS.md#adding-new-generators`. The section moved to
    `docs/REFERENCE.md` § Adding New Generators, and the link now points there.
    `juniper-check-doc-links` checks an anchor only when the link stays in the same file, which is
    how the dead one survived. No other cross-file anchor in `docs/`, `notes/`, `AGENTS.md` or
    `README.md` is dead.
  - The cheatsheet's workflow list named 7 of the 14 files in `.github/workflows/`. It now names all
    14, and says that `sequence-safety.yml` is a required check and that `main-verify.yml` runs
    after a merge.
  - `docs/ci_cd/CICD_MANUAL.md` § Troubleshooting said CodeQL findings "are informational and don't
    block the merge quality gate". The `main` ruleset (`juniper-data-rules`, id `14748749`) has a
    `code_scanning` rule for CodeQL and Bandit (alerts at `errors`, security alerts at
    `high_or_higher`), requires `Analyze (python)`, and requires review threads to be resolved.
  - `pr-budget-alarm.yml`'s header said a `gh` or `jq` failure is downgraded to a warning and a
    green run. Only a failed `gh pr list` is. A `jq` failure fails the step under
    `set -euo pipefail`, as `test_non_json_stdout_is_not_a_quiet_zero` already pins. Comment only.
  - `claude.yml`'s header said `ANTHROPIC_API_KEY` is set at the org level. juniper-data is
    user-owned, so no organization secret can reach it; the key is a repository secret.
    `docs/ci_cd/CICD_MANUAL.md` § claude.yml and `docs/ci_cd/CICD_REFERENCE.md` § Secrets Reference
    repeated the claim. Comment only in the workflow.
- **`docs/REFERENCE.md` § GitHub Actions Workflows lists all 14 workflows, each grounded in its file and
  the live ruleset** (juniper-ml `notes/JUNIPER_2026-10-08_JUNIPER-ECOSYSTEM_CURSOR-FLOOD-3-DISPOSITION.md`
  §4). The table had 10 rows: `agents-md-touch-up.yml`, `pr-base-branch-guard.yml`, `pr-budget-alarm.yml`
  and `scheduled-tests.yml` were missing. Each row now names the workflow as the Actions tab does, gives
  its triggers as declared, and names the required contexts it posts. Ruleset `juniper-data-rules` (id
  `14748749`) requires 22: 18 from `ci.yml`, `Bandit` from code scanning, and one each from
  `codeql.yml`, `sequence-safety.yml` and `pr-base-branch-guard.yml`.
  - Wrong rows. `security-scan.yml` was listed as running on push and pull request, with Gitleaks and
    Bandit SARIF. It runs weekly and on manual dispatch, runs Bandit and pip-audit, keeps its SARIF as a
    run artifact, and has no Gitleaks step: that row described `ci.yml`'s required `Security Scans` job.
    `ci.yml`'s triggers omitted the `data-client-updated` dispatch and manual runs, and `codeql.yml`'s
    did not say its pull-request trigger is `main` only and its schedule weekly. Neither row named a
    required context.
  - Notes under the table record what a row cannot hold. `Slow Tests` is required but runs only on
    scheduled and manual runs, so a pull request reports it skipped, and its `|| echo` means it cannot
    fail. `Memory Budget` runs only on pull requests. `Bandit` is posted by code scanning from a
    `continue-on-error` SARIF upload. A `data-client-updated` dispatch cancels an in-flight push run on
    `main` and tests the same commit.
- **The Codecov upload is documented as it behaves: tokenless, and rejected until 2026-10-27** (same
  record, §8, where it was an unverified lead). No `CODECOV_TOKEN` secret existed then in the Actions,
  Dependabot or environment stores, so the Python 3.14 leg uploaded with an empty token. Codecov answered
  `Token required - not valid tokenless upload` on push, pull-request, Dependabot, scheduled and dispatch
  runs, from the oldest log GitHub then kept (2026-07-30) to 2026-10-27 22:51 UTC, and held no coverage for
  the repository. At 23:47 UTC it accepted one, from a pull request in this repository, with nothing
  changed here (the action's inputs differed only in the commit SHA), so the change is on Codecov's side.
  `fail_ci_if_error: false` keeps the step green either way and it posts no annotation, so it gates
  nothing. `docs/ci_cd/CICD_MANUAL.md` § Job: `unit-tests` and `docs/ci_cd/CICD_REFERENCE.md`
  § Secrets Reference described the secret as in use; both then said it was not set. The workflow is
  unchanged: only the Overtoad can add the secret, or remove the step. The secret is now in the Actions store
  (since 2026-10-29: the next entry's Codecov item) and the Dependabot store (since 2026-11-04).
- **The required `Slow Tests` job can fail, and the CI claims juniper-data#499's lane found stale now
  say what the workflows do** (juniper-ml
  `notes/JUNIPER_2026-10-08_JUNIPER-ECOSYSTEM_CURSOR-FLOOD-3-DISPOSITION.md` §4: the row of stale
  claims found by juniper-data#499's lane, and the Codecov row).
  - **`Slow Tests` (`.github/workflows/ci.yml`).** Its pytest call ended
    `|| echo "No slow tests found"`, so a failing slow test, a collection error and a run that
    selected no test all reported success on a context ruleset `14748749` requires. pytest's exit
    status is now the step's, and exit 5 (no test selected) fails it too, with an
    `::error title=Slow Tests::` annotation: a lane that runs nothing must not pass. The job still
    runs only on scheduled and manual runs. The 2026-10-29 06:17 UTC scheduled run selected 15 of
    2,511 tests (`15 passed, 2496 deselected`), and the same command passes locally, so the schedule
    stays green. Pin: `juniper_data/tests/unit/test_slow_tests_step.py` (new, 8 tests) runs the
    step's own shell under `bash -e` with a stand-in `python`. Its five failure cases (pytest exits
    1 to 5) fail against the old step, which exits 0 for each.
  - **Coverage thresholds.** `AGENTS.md`, `docs/REFERENCE.md` § Coverage Gates and
    `docs/ci_cd/CICD_MANUAL.md` said an 85% per-module floor is enforced, all three in CI, and so
    did `docs/DEVELOPER_CHEATSHEET.md`, `docs/ci_cd/CICD_QUICK_START.md`,
    `docs/ci_cd/CICD_REFERENCE.md`, the three `docs/testing/` documents, the `coverage-check` hook's
    comment and name in `.pre-commit-config.yaml`, and `scripts/check_module_coverage.py`'s header.
    No CI job has run that script since per-file rollout C-5, and it never failed on a module below
    85%: it prints `WARN`, and fails only below the 80% aggregate or on a measured test file. CI
    enforces, on all four unit legs, the 80% aggregate (`coverage report --fail-under`, branches
    counted) and, through `juniper-coverage-gap-map --enforce` at its juniper-ci-tools 0.9.x
    defaults, 90% statement coverage per file and 95% pooled statement coverage per sub-module
    (directory). § Coverage Gates now states both gates, their scope and the commands that reproduce
    the per-file one; `util/run_coverage.bash` and the `Makefile`'s `coverage` help line, which
    claimed to reproduce CI's gates, say they run only the unit lane and the aggregate gate. No gate
    changes.
  - **`docs/ci_cd/CICD_REFERENCE.md`.** The pinned-actions table named 9 actions, several majors old
    (`actions/checkout` v4.2.2, where v7.0.1 is in use). It is re-derived from all 14 workflows: 15
    actions, each SHA checked against the tag in its `# vX.Y.Z` comment, and the one tag pin
    (`agents-md-touch-up.yml`'s `actions/checkout@v7.0.1`) named. The `testpypi` environment has no
    wait timer and no reviewer, only a tag policy; this file and `CICD_MANUAL.md` said 5 minutes. The
    Secrets Reference gains `SLACK_WEBHOOK_URL`, which `main-verify.yml` and `pr-budget-alarm.yml`
    read and which is not set, and its `GITHUB_TOKEN` row names `publish-image.yml` too.
  - **Workflow comments.** `ci.yml`'s `unit-tests` comment said the macOS leg runs in
    continue-on-error mode for a soak. juniper-data#63 ended the soak on 2026-05-01, and ruleset
    `14748749` requires the leg. `pr-base-branch-guard.yml` said `ci.yml` carries a `merge_group`
    trigger. It does not, and the guard is the only workflow here that declares one. Comments only.
  - **Codecov (Overtoad ruling, 2026-10-29).** The Overtoad added the `CODECOV_TOKEN` Actions secret on
    2026-10-29 (22:15:30 UTC), so the upload juniper-data#499 documented as tokenless now carries a
    token. The Dependabot secret store did not hold it then, so a run that Dependabot triggered still
    uploaded without one, and `docs/REFERENCE.md`, `docs/ci_cd/CICD_MANUAL.md` and
    `docs/ci_cd/CICD_REFERENCE.md` say so. That store holds it since 2026-11-04 (11:18:44 UTC): a run Dependabot
    triggered on 2026-11-30 (run 46514726722) uploaded with it, and the three docs have not caught up. The step
    is unchanged and still cannot fail (`fail_ci_if_error: false`).

- **The service starts with a Sentry DSN set: `juniper-observability>=0.4.3`, `sentry-sdk[fastapi]>=2.35.0,<4`, and
  a test that starts the app on the real SDK** (R15 of juniper-ml's R-OBS-SC-2 follow-ups,
  `notes/JUNIPER_2026-11-23_JUNIPER-ECOSYSTEM_R-OBS-SC-2-FOLLOW-UPS-REMAINING-TASKS.md`).
  - **The defect.** `requirements.lock` pinned `sentry-sdk==3.0.0` beside `juniper-observability==0.4.2`. 0.4.2's
    `configure_sentry`, which the lifespan calls (`api/app.py:46`), passes `send_default_pii` and three more init
    options that sentry-sdk 3.0.0 removed. So once `JUNIPER_DATA_SENTRY_DSN` was set, `sentry_sdk.init` raised
    `TypeError: Unknown option 'send_default_pii'` and the service did not start. The image installs that lock
    (`Dockerfile:33`). No deployment sets a DSN, so nothing failed in service.
  - **The floors.** `juniper-observability>=0.4.3` (was `>=0.4.1`): 0.4.3 (PyPI, 2026-11-27) passes 3.x's options on
    3.x and 0.4.2's on 2.x. `sentry-sdk[fastapi]>=2.35.0,<4` (was `>=2.0.0`): below 2.35.0, 0.4.3's
    `configure_sentry` raises `TypeError: Unknown option 'enable_logs'`, and no 4.x has been measured. `AGENTS.md`'s
    dependency table follows.
  - **The lock**, regenerated with `lockfile-update.yml`'s own command (uv 0.11.8 on Python 3.14, `--upgrade`), moves
    `juniper-observability` 0.4.2 -> 0.4.3 and `sentry-sdk` 3.0.0 -> 3.0.1. Seven pins drift with them:
    `cachetools` 8.0.2 -> 8.0.3, `filelock` 4.3.0 -> 4.3.2, `huggingface-hub` 2.4.0 -> 2.5.0, `lxml` 6.1.3 -> 6.2.0,
    `packaging` 26.3 -> 26.4, `platformdirs` 4.14.8 -> 4.14.9 and `uvicorn` 0.54.0 -> 0.55.0.
  - **The test.** `juniper_data/tests/unit/test_sentry_real_init.py` starts the app (`create_app` and its lifespan)
    with a DSN set, once with `send_pii` off and once on, and checks the client the lifespan left. It runs in a child
    interpreter, because the SDK's FastAPI and Starlette integrations patch those classes for the whole process. The
    SEC-10 tests in `test_phase1d_security.py` replace `sentry_sdk` with a stand-in that juniper-observability reads
    as 2.x, so they pass on every pair. Measured before the floors moved: the new test fails both cases on
    observability 0.4.2 with sentry-sdk 3.0.0 (`send_default_pii`) and on 0.4.3 with 2.34.1 (`enable_logs`), and
    passes on 0.4.3 with 3.0.1 and with 2.54.0.

### Security

- **The image picks up R-OBS-SC-2's two security patches.** `requirements.lock` moves
  `juniper-observability` 0.4.1 -> 0.4.2 and `juniper-service-core` 0.7.1 -> 0.7.2, and nothing
  else: 69 pins, which CI's constraint-mode freshness resolution reproduces. The image installs
  that lock (`Dockerfile:33`).
  - **observability 0.4.2** fixes `configure_sentry`, which `api/app.py:46` calls. Under 0.4.1,
    once a Sentry DSN was set, a request's `Sec-WebSocket-Protocol`, `X-CSRF-Token` and
    `X-XSRF-Token` headers reached Sentry in every error event and transaction, whatever
    `send_pii` said. With `JUNIPER_DATA_SENTRY_SEND_PII` on (opt-in, off by default), every
    sampled transaction also carried the raw `X-API-Key`, and a cookie under any name the SDK's
    denylist lacks reached events and transactions alike. 0.4.2 runs its scrubbing hook on
    transactions too (`before_send_transaction`), redacts the parsed cookies, and filters those
    three headers and `Proxy-Authorization`.
  - **service-core 0.7.2** rounds `FailedAuthThrottle`'s `Retry-After` up instead of truncating
    it. juniper-data imports only `enforce_auth_posture` from service-core, so the change does not
    reach its own throttle in `api/security.py`, and the pin is consistency with the sibling
    services. That throttle rounds up in this release all the same, through its own copy of the formula (the
    `Retry-After` entry under `### Fixed`).
  - Regenerated with `--upgrade-package` for the two packages only, compiled onto a copy of the
    lock so every other pin is held (juniper-ml `util/ad-hoc/2026-10-10_targeted_lock_refresh.py`).
    The `pyproject.toml` floors move in this release: `juniper-service-core>=0.7.2,<0.8.0` (ruling 1 of
    2026-11-09), and `juniper-observability>=0.4.3`, which #554 set (under `### Fixed`), is already above 0.4.2.

- **CI's Gitleaks step loaded zero rules and could not fail; it now loads gitleaks' built-in
  ruleset.** `.gitleaks.toml` held an `[allowlist]` and no `[extend]` table, and a gitleaks v8
  config without `[extend] useDefault = true` loads only its own `[[rules]]`, of which it had none.
  Every push, pull-request, scheduled and dispatched scan therefore passed vacuously: a fabricated
  GitHub token went through the config while gitleaks' built-in config flags it (the defect
  juniper-ml#2203 fixed there). The table is added; the existing commit allowlist is kept.
  - **History measured.** A `schedule` or `workflow_dispatch` run scans every commit reachable from
    every remote branch and tag. Measured with gitleaks 8.24.3 over exactly that scope (90 head/tag
    SHAs, 1140 commits): 27 findings, all false positives -- 22 conda `<package>=<version>=<build>`
    hashes, 1 documented placeholder API key in `docs/USER_MANUAL.md` and 4 prose matches in
    `docs/IMPLEMENTATION_PLAN.md`. Each is a commit-scoped entry in the new `.gitleaksignore`, under
    a comment naming its class; the rescan finds none.
  - **Conda build strings get a narrow allowlist, because they recur.** Every conda-env refresh
    rewrites the `<package>=<version>=<build>` lines under a new commit, which no commit-scoped
    entry can name in advance, so the next refresh would have failed the PR scan and then the push
    scan of `main`. `.gitleaks.toml` adds an AND-scoped allowlist to `generic-api-key` alone: a
    finding is dropped only when its file is `conf/conda_environment*.y(a)ml` or
    `conf/requirements-conda.txt` AND its whole secret is `<version>=<build>` with a conda build
    string (`h<7 hex>_<n>`, `pyh<7 hex>_<n>` or `py<NNN>h<7 hex>_<n>`). gitleaks 8.24.3 has no
    top-level `[[allowlists]]` or `targetRules`, which its config loader would drop silently, and its
    global `[allowlist]` is OR-only. So the allowlist is a rule allowlist, merged into the default
    `generic-api-key` rule, which keeps its regex, entropy and own allowlists. Without the ignore
    file the full-history scan now reports 5 findings (the non-conda ones), down from 27: the
    allowlist alone covers all 22 conda findings. Their commit-scoped entries stay.
  - **The engine is pinned**: `GITLEAKS_VERSION: "8.24.3"` on the gitleaks-action step, the version
    its v3.0.0 installs by default, so a bump of the action SHA cannot change it silently.
  - Pins: `juniper_data/tests/unit/test_gitleaks_config.py` (new, 11 tests):
    - the config extends the defaults;
    - the conda allowlist is AND-scoped, on `generic-api-key` only, over exactly those two path
      patterns;
    - the real engine fires the built-in `github-pat` rule on a runtime-built fabricated token
      through the auto-discovered and the explicit config (with a no-config control);
    - in a conda file the real engine allowlists a build string, but still fires on the same line
      in any other file and on a real-looking value in a conda file, under `generic-api-key` and
      `github-pat` alike;
    - the ignore file is commit-scoped and classed;
    - CI pins the engine and runs this file.

    Its real-engine cases skip in the unit-test job (no binary) and run in the Security Scans job,
    after pip-audit, with `GITLEAKS_PARITY_REQUIRED=1`, which turns a missing binary into a failure.
- **A pull request's Gitleaks scan now covers every commit in its `base..head` range; gitleaks-action stopped at the
  30th, and dropped what merges brought in (juniper-ml's Cursor flood-4
  record, `notes/JUNIPER_2026-11-06_JUNIPER-ECOSYSTEM_CURSOR-FLOOD-4-DISPOSITION.md` §4, the juniper-data row; Overtoad ruling
  "Fix now", 2026-11-08).** gitleaks-action v3.0.0 lists a pull
  request's commits with one unpaginated `GET /repos/{owner}/{repo}/pulls/{pull_number}/commits`, which returns 30
  per page by default, oldest first, and at most 250 in all. It then scans
  `--no-merges --first-parent <page[0]>^..<page[-1]>` (`src/gitleaks.js` at `e0c47f4f…`; the bundled
  `dist/index.js` it runs has no `paginate` call). Commit 31 onwards was never scanned, and on a pull request of any length `--first-parent` from the page's last
  commit dropped every commit a merge had brought into the branch. On juniper-ml#1797 (88 commits) the action logged `12 commits scanned.`: one commit
  of the pull request and 11 already on `main`. No juniper-data pull request has had more than 18 commits (507 of
  them, to 2026-11-08), so the 30-commit page never cut a scan short here, but `--first-parent` did: on #370 (18
  commits, nine of them merges) the action logged `14 commits scanned.`, one of its nine non-merge commits and 13
  already on `main`. Each of the other eight headed its own single-commit pull request (#337, #338, #341, #344, #346,
  #352, #356 and #360), but those pull requests' scans, like #370's own, ran before 2026-10-25, when `.gitleaks.toml`
  loaded no rules (the entry above), so none of them could have found anything.
  - **The fix.** `.github/workflows/ci.yml` skips the action on `pull_request`. `Install Gitleaks (pull request)`
    downloads the same 8.24.3 release tarball and checks it with `sha256sum --check --strict` against
    `GITLEAKS_SHA256` (`9991e0b2…`, the release's `linux_x64` checksum) before unpacking it. `Run Gitleaks over the
    pull request` scans `<base>..<head>` from the event payload with the action's detect flags (not its
    `--no-merges --first-parent`) and the auto-discovered `.gitleaks.toml` and `.gitleaksignore`. With
    `--remerge-diff` it also scans what each two-parent merge commit in the range changed itself, such as a conflict
    resolution: until now a pull request's scan never saw that, a squash merge's `push` scan saw it only after the
    merge, and after a merge-commit merge no event did. A clean merge prints nothing, so merging `main` into a pull
    request does not scan `main`'s side again. git prints no such patch for an octopus merge
    (`diff: warning: Skipping remerge-diff for octopus merges.`), so the step refuses a range that holds one. The
    engine reads `git log` through a filter that deletes the notes `--remerge-diff` writes into a merge's file
    headers (`remerge CONFLICT ...`): gitleaks 8.24.3's patch parser otherwise names a finding in the conflicted file
    `b/<path>`, and when a note holds the word `commit` (the path `.pre-commit-config.yaml`, or a parent subject such
    as `pre-commit autoupdate`) drops the merge's SHA from that finding and every later one in the merge, leaving
    file-scoped fingerprints that no `.gitleaksignore` entry can match. It fails the way the action does: a leak with
    1, any other gitleaks failure with its own code. It refuses a base or head the checkout does not hold, logs the
    range's commit count beside the payload's, and leaves the redacted SARIF in the `security-reports` artifact.
    `push`, `schedule` and `workflow_dispatch` still run the action, unchanged; none of them lists commits through
    the API. Not covered on a pull request, as before: a commit a force-push removed before any run scanned it, and
    whatever the pull request's own `.gitleaks.toml` or `.gitleaksignore` allows.
  - **Reproduced** on a scratch clone with no remote, with gitleaks 8.24.3 and fabricated tokens built at runtime
    (`util/ad-hoc/2026-11-08_reproduce_gitleaks_pr_commit_window.py`). Over 35 commits with a token in commit 1 and
    in commit 35, the action's argv over its first page finds only commit 1, the same argv over the newest 30
    commits finds only commit 35, and the new step finds both. A token on a side branch merged into a five-commit
    pull request passes the action's argv and fails the new step.
  - **Pins**, in `juniper_data/tests/unit/test_gitleaks_config.py` (35 tests, from 11):
    - the action skips pull requests; the install's version and digest; the scan's event range, its step order
      and the job's `fetch-depth: 0`;
    - the scan step's own shell under `bash -e` with a stand-in engine: its argv, `--remerge-diff` included, the
      action's exit mapping, a refused range, the count warning, a refused octopus merge, and the engine's `git`,
      which drops the `remerge` notes and nothing else;
    - the same shell with the real engine: a token in the 1st and the 35th commit, one a merge brought in, one that
      only a merge commit's own changes hold (added during the merge, or written into a conflict resolution), the
      same under the merge's SHA and the file's own path when the conflict note says `commit`, whose `Fingerprint:`
      lines, appended to `.gitleaksignore`, clear the next run, a clean range whose base commit holds a token, and a
      clean merge of a base branch that holds one.

    `util/ad-hoc/2026-11-08_verify_gitleaks_pr_scan_tests_are_not_vacuous.py` makes fourteen edits of `ci.yml`, one
    at a time, each undoing one property of the fix (among them the 30-commit cap, `--first-parent`,
    `--remerge-diff` dropped or replaced by a first-parent patch, the octopus refusal, the `git` filter and the exit
    status it passes on), and the tests catch each.
  - **The same action ran the same way on `pull_request`** in seven other repositories' CI: juniper-ml,
    juniper-canopy, juniper-cascor, juniper-data-client, juniper-cascor-client, juniper-cascor-worker and
    juniper-deploy. Each has since merged a port of this change: juniper-data-client#260 (2026-11-13), then on
    2026-11-15 juniper-cascor-client#196, juniper-cascor-worker#230, juniper-cascor#761, juniper-deploy#277,
    juniper-canopy#822 and juniper-ml#2587.
  - Docs: `docs/ci_cd/CICD_MANUAL.md` § Gitleaks ruleset (the event table, what each event does with a merge commit's
    own changes, **Pull requests** and its force-push limit, the self-test, three new troubleshooting entries) and
    `docs/ci_cd/CICD_REFERENCE.md` § Gitleaks engine, its `GITHUB_TOKEN` row and the artifact-retention rows.
- **The Gitleaks test now pins what keeps a leak failing the required `Security Scans` check.** Nothing in
  `juniper_data/tests/unit/test_gitleaks_config.py` did. Each of twelve one-line edits of `ci.yml` left the file green
  in both of its lanes, the unit lane and the self-test with the real engine: `continue-on-error` on the job, on
  `Install Gitleaks (pull request)` or on `Run Gitleaks over the pull request`; a job-level `if:`; the job renamed; the
  self-test's command with `|| true` or with `-k "not real_engine"`; the digest check with `|| true`, or against a hash
  of the downloaded file itself; the report upload without `if: always()`, or with its path narrowed to
  `bandit.sarif`; and a `git` filter that deletes every line holding the word `remerge`, not only git's notes. They
  are the twelve that the review of juniper-data-client#260, the first port of the pull-request scan, found its first
  tests left alive; here they were re-run against `main`'s `ci.yml` before this change.
  - **Pins**, in the existing cases (still 35 tests): the job's name, and no job-level `if` or `continue-on-error`;
    no `continue-on-error` on the install, the scan or the self-test; the self-test's whole command and its one
    condition, `github.event_name != 'repository_dispatch'`; the digest line, whole; the report upload under
    `if: always()`, with `path: reports/security/`, after the scan. The stand-in engine's merge line now holds the
    word `remerge`, and has to reach the engine. `ci.yml` is unchanged.
  - `util/ad-hoc/2026-11-08_verify_gitleaks_pr_scan_tests_are_not_vacuous.py` gains those twelve edits and three
    more (`continue-on-error` on the self-test, a self-test condition that also skips `pull_request`, and the upload
    moved ahead of the scan), 29 in all, and a `--backup` option; the tests catch each.
  - Docs: `docs/ci_cd/CICD_MANUAL.md` § Gitleaks ruleset (**Pull requests** and **Self-test**).

## [0.17.1] - 2026-10-10

### Security

- **The wheel's floors follow the lock**: `juniper-observability>=0.4.1` and
  `juniper-service-core>=0.7.1,<0.8.0`, so a pip install of 0.17.1 over an older environment
  upgrades both. They ride in this release PR because a PR that touches `pyproject.toml` on any
  other branch triggers `lockfile-update.yml`, which regenerates the whole lock with `--upgrade`.
- **The image picks up the two shared security patches**: `requirements.lock` moves
  `juniper-observability` 0.4.0 -> 0.4.1 and `juniper-service-core` 0.7.0 -> 0.7.1, and nothing
  else. The 0.17.0 image installs that lock (`Dockerfile:33`), so it shipped observability 0.4.0,
  whose `configure_sentry` still sends frame-local variables to Sentry. `api/app.py` calls it, and
  a frame local could hold the real API key. 0.4.1 passes `include_local_variables=False`.
  service-core 0.7.1 fixes `APIKeyAuth` and `FailedAuthThrottle`; juniper-data's own copies in
  `api/security.py` already carried both fixes in 0.17.0 (#440, #476), so that pin is consistency
  with the sibling services. The lock was regenerated with `--upgrade-package` for the two packages
  only (69 pins; the freshness gate's constraint-mode resolution reproduces them).

## [0.17.0] - 2026-10-08

### Added

- **The publish path asserts that the image serves, and that it is the version it is tagged**
  (`util/check_image_serves.py`, new; `publish-image.yml`). The existing checks cover what the image
  contains and that `juniper_data` imports. Neither can see a stale version. The worker's 0.5.0 and
  0.6.0 images imported fine while their package reported `0.4.0`, and cascor's 0.11.0 stamps
  `meta.version: "0.6.0"` on every enveloped response. The script starts the image as deployed, with
  its own `CMD`, and requires liveness on :8100, plus one version across the installed metadata,
  `juniper_data.__version__` and the `/v1/health` body. On a release, that version is the one in
  the **tag**. An absent `__version__` fails: the ecosystem's class-2 sweep once scored that shape as
  a pass. The check runs on the PR arm against the image just built, and on the publish path against
  each pushed digest before the digest is exported. It passes the published `juniper-data:0.15.0`,
  and fails that image when told to expect `0.16.0`. The script is the same one the four other image
  repos carry. `juniper_data/tests/unit/test_check_image_serves.py` (new, 22 tests) needs no Docker.
  This is item 5 of the juniper-ml container-registry rollout handoff.
- **`equities_seq` documents the recurrence-ready request** (W1.1(a) of juniper-ml
  `notes/JUNIPER_2026-10-03_JUNIPER-RECURRENCE_EQUITIES-END-TO-END-AUDIT-AND-DEVELOPMENT-PLAN.md`;
  docs only, no behaviour change). The bare defaults are untrainable by juniper-recurrence: columns
  7, 8 and 14 of `X` carry NaN before each ticker's first SEC filing (F-P1, juniper-data#409).
  - **Dataset half:** `fundamentals_fill: "drop"`, `normalize_features: false`,
    `regression_target: "log_return"`, explicit `symbols`. `normalize_features: false` restates the
    default and hashes to the same `dataset_id`.
  - **Model half** (the juniper-recurrence `POST /v1/train` / `POST /v1/crossval` body):
    `readout: "rff"`, `ridge: 1.0`, `rff_features: 256`, `rff_gamma: "median"`. They are not
    juniper-data params, and `POST /v1/datasets` ignores them silently.
  - `normalize_features` stays `false`: producer normalisation is fitted on the pooled `train`
    partition, so it is a convenience for the happy path and not a cross-validation control, and
    the 2026-10-04 measurement (juniper-ml
    `notes/JUNIPER_2026-10-04_JUNIPER-RECURRENCE_EQUITIES-CV-BLOWUP-INVESTIGATION.md` §3.3) gave no
    reason to enable it.
  - Written in the `equities_seq` module and class docstrings, a new `docs/REFERENCE.md` section
    (Equities Sequence: Recurrence-Ready Parameters) and `docs/DEVELOPER_CHEATSHEET.md`. Both
    documents also carried a claim that the `fundamentals_fill` default is `"zero"`; it has been
    `"nan"` since 2026-09-05, and the claim is corrected.
  - `TestRecurrenceReadyBundle` (`juniper_data/tests/unit/test_equities_seq_generator.py`) pins the
    bundle as finite and the bare defaults as non-finite in exactly columns 7, 8 and 14.

### Changed

- **`create_app` opts out of FastAPI's native telemetry** (#454). FastAPI 0.142, which the image
  runs since #446 (below), ships built-in telemetry with tracing, metrics, logs, operation spans and
  auto-configuration all on by default. `create_app` now passes all five as `False`, so FastAPI's own
  instrumentation cannot overlap the service's configured observability (Sentry, Prometheus,
  structured logging). This is hardening rather than a fix for a live leak: `configure_sentry`
  installs no OpenTelemetry provider, so the only visible effect before was a startup warning when
  `OTEL_EXPORTER_OTLP_ENDPOINT` is set. On FastAPI < 0.142, which `pyproject.toml` still admits, the
  keyword is inert (it lands in `app.extra`); the test pins all five flags off and skips there.
- **The image's dependency lock moved** (Dependabot #441, #446; `requirements.lock`). The notable pins:
  `fastapi` 0.141.1 → 0.142.2 (which adds `opentelemetry-api` 1.45.0 for the telemetry above),
  `starlette` 1.6.0 → 1.7.0, `uvicorn` 0.53.0 → 0.54.0, `sentry-sdk` 2.70.0 → 2.71.0, `uvloop` 0.22.1 →
  0.23.0 and `websockets` 17.1 → 17.2, plus eight smaller moves (`charset-normalizer`, `filelock`,
  `huggingface-hub`, `peewee`, `platformdirs`, `python-dotenv`, `pytz`, `soupsieve`). The wheel's declared requirements are
  unchanged; this is the image.
- **BREAKING (contract): `equities_seq` is declared `regression`, not `classification`, and its `generator_version`
  is 6.0.0** (X8, Overtoad ruling 2026-09-24; the tag was added in 0.18.0, P3 D-07). The generator emits two targets: a one-hot next-day
  direction (`y_*`) and a next-day close (`y_reg_*`). `task_type` has no word for "both".
  - The one model that trains on it, juniper-recurrence's LMU, reads `y_reg_*` by key, and
    juniper-canopy already labelled it `regression`. So the two vocabularies disagreed, and the
    Overtoad ruled that juniper-data changes its label.
  - **What changes:** `POST /v1/datasets` dispatches meta on the registry's `task_type`, so an
    `equities_seq` artifact's `n_classes` and `class_distribution` are now `null`. The arrays,
    the checksum and every other meta field are unchanged.
  - **Why 6.0.0:** the dataset ID hashes the generator version but not the meta, and a cache hit
    serves the stored meta as-is. Without the bump, a cached 5.0.0 artifact would keep serving
    classification meta under the id a fresh request resolves to. That is how `arc_agi`'s #402
    relabel went stale until #427.
  - **The equities pair now differs for the first time.** Flat `equities` keeps
    `classification` at 5.0.0, because the ruling named `equities_seq` only.
  - **Consumer census** (all nine repos, plus juniper-slacker): nothing in the ecosystem breaks; the BREAKING tag is
    for clients outside it that read `n_classes` or `class_distribution`.
    - juniper-recurrence never reads juniper-data's `task_type`: its model, crossval and bench
      use the model's own label, and pick `y_reg_*` by key.
    - `GeneratorInfo` does not carry `task_type`, so the `/v1/generators` listing is unchanged.
    - The only visible effect is juniper-ml's experiment `stats_summary`, which now prints
      "task: regression" and drops its class-distribution line for these artifacts.
  - `juniper_data/tests/unit/test_equities_seq_task_type.py` (new). `test_val_emission_guards.py`
    records the reason for the 6.0.0 bump.
  - *Moved here from `[0.16.0]`: #437 merged at 09:14Z on 2026-09-24, after `v0.16.0` was tagged at `39d1cab2`, so 0.16.0 does not carry it.*
- **Under `fundamentals_fill="drop"`, a `purchase_date` after `start_date` is refused** (W1.8,
  F-P2). This applies the plan's recommended R3 pending the Overtoad's ruling (alternatives: a
  documented finite sentinel; dropping rows without refusing).
  - **Before:** `cost_basis` is NaN on every row before the purchase session (APD-DATA-042), and
    `drop` removed only the rows lacking shares, so such a request minted a non-finite
    `cost_basis` in an artifact the caller had asked to be complete.
  - **Now:** `EquitiesParams` refuses it with **400** `Invalid parameters: …`, naming both dates
    and the fill mode. The check runs before the `dataset_id` is hashed and looked up, so an
    artifact minted before this change cannot answer the refused request. A pre-purchase row
    that still reaches conditioning (a provider row dated on a weekend, or before `start_date`)
    is dropped exactly like a row without shares, with a WARNING.
  - **"After" means at least one weekday apart.** The defaults (`2000-01-01`, a Saturday, and
    `2000-01-03`, a Monday) stay accepted, and with them juniper-canopy's two equities registry
    seeds, which send `drop` with the default dates. Exchange holidays are not modelled, so a
    start on one with a purchase on the next session is refused.
  - **Unchanged:** `nan` and `zero`, which still emit the pre-purchase rows with a NaN
    `cost_basis`.
  - **`generator_version` is not bumped** (`equities` 5.0.0, `equities_seq` 6.0.0). A refused
    request mints nothing, and every request that still mints emits the arrays it emitted before:
    with no weekday between the two dates its frame holds a pre-purchase row only if the provider
    dates one on a weekend or before `start_date`, and none of the 3,193,942 rows in the
    development host's download cache is either.
  - Both generators are affected: they share `EquitiesGenerator._condition_one` and both emit
    `cost_basis`. Pins: `TestCostBasisUnderDrop` (`test_equities_generator.py`) and
    `test_create_dataset_refuses_drop_with_a_later_purchase_before_the_cache`
    (`test_api_routes.py`).

### Fixed

- **A conditional `PATCH /v1/datasets/{dataset_id}/tags` can no longer pass its check and then
  lose the race.** 0.16.0 promised that it could not (#428). On one host it could.
  `PATCH /v1/datasets/batch-tags` read and wrote the metadata in two unlocked hops, and
  `DELETE /v1/datasets/{dataset_id}` took no lock, so either could land between a conditional
  PATCH's passed check and its write. The PATCH then erased the batch's acknowledged edit, or
  answered `200` with a new `ETag` for a dataset the delete had just removed, because
  `update_tags` ignored `update_meta` reporting it gone.
  - **Every route that edits or deletes a dataset now takes the same two locks, in
    `update_tags`' order.** batch-tags applies each dataset's edit through `update_tags`, still
    without evaluating preconditions and with the same response. `DELETE`, batch delete and
    expired-dataset cleanup delete through the new `DatasetStore.delete_under_lock`.
  - **Why the lock is taken outside each store's `delete`.** `delete_under_lock` wraps each
    store's own `delete` and is never called from inside one: `_version_lock` is one
    non-reentrant lock shared by every store, and `CachedDatasetStore.delete` calls two other
    stores' `delete`.
  - **A dataset gone by the write is a `404`.** One removed between the read and the write, by
    something outside the locks, no longer gets a `200` with an `ETag`.
  - **Scope.** The guarantee holds across processes on one host with LocalFS, and within one
    process with the Redis, Postgres and cached stores.
  - **Lock files for absent ids.** `DELETE`, batch delete and batch-tags now also leave the
    lock file for an id that does not exist, as `PATCH .../tags` already did.
  - **Tests.** Interleaving tests hold a conditional PATCH inside its window and send
    batch-tags or `DELETE`. A stand-in for `_version_lock` announces any thread that has to wait
    for it, so both outcomes are observed events, not timeouts.
- **A `*` wrapped in NBSP (0xA0) or NEL (0x85) is malformed.** 0.16.0 read it as `*`, because
  `http_cache` matched `*` after `str.strip()`, which strips those obs-text bytes too. So a read
  answered `304` where the full body was owed, and a `PATCH` that should have failed closed
  wrote. Both sites now strip RFC 9110 OWS, spaces and tabs, only. The tests send raw bytes
  through `httpx.ASGITransport`, because Starlette's TestClient re-encodes `0xA0` as UTF-8.
- **A metadata file that leads out of the storage root is a storage fault, not the caller's
  error.** LocalFS's containment check raised `InvalidDatasetIdError`, so for such a dataset
  0.16.0's artifact route answered with the caller's `400`, where 0.15.0 served the artifact.
  - The check now raises `StorageContainmentError`, still a `ValueError` but not an
    `InvalidDatasetIdError`.
  - The artifact is served without a validator.
  - A conditional request skips the `exists()` gate, which consults the same metadata, and is
    judged after the open, as for an orphan.
  - The other routes keep the `400` they gave through 0.15.0.
- **0.16.0's entries for conditional requests misstated four things.** The section below is left
  as released; `docs/api/JUNIPER_DATA_API.md` and `docs/REFERENCE.md` state them correctly.
  - **Malformed.** A malformed field is one that is not `*` or a well-formed entity-tag list. The
    entry left out `*`.
  - **404 targets.** "A precondition is never answered for a target that would 404" holds on
    LocalFS. The in-memory, Redis and Postgres stores' `exists()` checks the metadata alone, so on
    them a dataset whose artifact is gone can still answer `304`.
  - **Accesses.** A `412` reads nothing and records no access. The entry said every
    `GET /{dataset_id}` records one.
  - **The breaking flag.** The access-counter removal was flagged in bold mid-bullet, a form
    juniper-ml's release renderer does not read. The v0.16.0 notes still marked the release as
    breaking, because the same release removes `X_full` from the HF and Kaggle stores. The
    versioning policy in `docs/api/JUNIPER_DATA_API.md` now says the flag is the word in capitals,
    the form the renderer reads.
- **The conditional-request tests pin what they did not.** Nothing tested either of these:
  - that the PATCH precondition runs under the cross-process lock. A check inside
    `_version_lock` but outside the `flock` passed all 1840 unit tests;
  - that an empty `If-Match` is a `412`.

  Three verification scripts changed:
  - **The non-vacuity harness.**
    `util/ad-hoc/2026-09-22_verify_conditional_request_tests_are_not_vacuous.py` now applies
    fifty-three mutations. Every test in `test_conditional_requests.py` is named by one, 58 of
    its 69 as a test that must go red.
  - **The equivalence script.** `util/ad-hoc/2026-09-23_verify_entity_tag_list_regex_equivalence.py`
    adds a structured sweep over lists of up to twelve elements, with 0 mismatches in 3,495,076
    inputs.
  - **Two new scripts beside them** re-derive the harness's coverage counts and show that the
    sweeps catch long-list mutants.
- **`FailedAuthThrottle` no longer grows its table by one entry per distinct client**
  (`juniper_data/api/security.py`). `check()` is documented as a read-only probe, but `_failures`
  was a `defaultdict(lambda: (0, 0.0))`, so `self._failures[client_ip]` inserted an entry for every
  unseen source IP. `SecurityMiddleware` calls `check()` on every non-exempt request before
  authentication, while pruning (`_maybe_cleanup`, including the 10,000-entry `_MAX_ENTRIES` cap)
  runs only from `record_failure()`. Under open auth or valid-key traffic nothing calls
  `record_failure()`, so the table grew without bound for the life of the process.
  - **Fix.** `_failures` is a plain `dict`, and `check()` and `record_failure()` both read
    `self._failures.get(client_ip, (0, 0.0))`, so only a recorded failure allocates. The
    `defaultdict` import is gone; nothing else in the module used it.
  - **Pin.** `test_check_never_allocates_an_entry` (`juniper_data/tests/unit/test_middleware.py`)
    probes 1,000 distinct IPs and requires an empty table, then exactly one entry after one
    `record_failure()`. Against the old code it fails with `assert 1000 == 0`.
  - The copies in juniper-service-core and juniper-cascor carry the same defect and get the same
    fix in their own repos, each pinned by its own test.
- **`docs/REFERENCE.md` called the `Sequence Safety` check advisory, "never required, never blocks
  a merge".** The `main` ruleset (`juniper-data-rules`, id `14748749`) requires that context, so a
  red run blocks merge. `sequence-safety.yml` is a standalone workflow, so its job is absent from
  `ci.yml`'s Quality Gate `needs:`, and a green Quality Gate does not mean a PR is mergeable. #393
  corrected the workflow header on 2026-09-11; this corrects what it left:
  - the workflow-table row, now marked **Required** and linked to a new section, Sequence Safety
    (required check), with the ruleset query, the Quality Gate distinction, and the waivers. The
    `Allow-Symbol-Loss:` / `Allow-Docs-Rewrite:` commit trailers are what the post-merge
    `main-verify.yml` honours. The Overtoad labels `allow-symbol-loss` / `docs-rewrite` demote the
    matching per-PR screen to WARN-only and do not reach the post-merge net;
  - the Main Verify row, which called that net advisory. It runs after the merge, so it is not a
    PR status check and cannot block the merge; a finding turns its run red and upserts a tracking
    issue;
  - two leftover "advisory" comments in `sequence-safety.yml` and one in `main-verify.yml`
    (comments only; the job name stays `Sequence Safety`);
  - `docs/ci_cd/CICD_MANUAL.md` § Quality Gate, which presented the Quality Gate as the merge gate.
    It now says the ruleset requires contexts outside the gate's `needs:`.

### Security

- **A non-ASCII `X-API-Key` is a 401, not a 500 that hands Sentry the real key**
  (`juniper_data/api/security.py`). `APIKeyAuth.validate` compared `str` with
  `hmac.compare_digest`, which raises `TypeError` when either side holds a non-ASCII character.
  Starlette decodes header bytes as latin-1, so any byte above 0x7f reaches `validate` as one. The
  validation of juniper-canopy#683 (2026-09-24) sent an anonymous `X-API-Key: \xa0`, which both
  uvicorn parsers pass. It had three consequences:
  - The `TypeError` escaped `SecurityMiddleware`'s `except HTTPException`, so the caller got a
    **500** instead of a 401.
  - Only a 401 records a failure, so a flood of such keys was **never throttled** by
    `FailedAuthThrottle`.
  - Under Sentry's default `include_local_variables=True`, the error event carried the loop's
    `candidate`, the **real configured key**.

  Both sides are now compared as UTF-8 bytes. The encoding uses `surrogatepass`, the one built-in
  error handler that is both total and injective: a lone surrogate (from a JSON-decoded
  `JUNIPER_DATA_API_KEYS`, say) encodes instead of raising, and no two distinct strings share
  bytes. So `validate` matches exactly when the strings are equal. `surrogateescape` raises on
  `"\ud800"` and maps `"\xe9"` and `"\udcc3\udca9"` to the same bytes. The keys stay in a `list`,
  and juniper-ml's `tests/test_service_fork_drift.py` markers (`blank-api-key-filter`,
  `nonshortcircuit-key-compare`) are unchanged. The Overtoad ruling "Fix everywhere now" (2026-09-24),
  landing the same compare in juniper-service-core and juniper-cascor.
  **Sentry:** juniper-data configures Sentry only through juniper-observability's
  `configure_sentry` (`juniper_data/api/app.py`), so there is no local setting to change. It
  inherits `include_local_variables=False` from the juniper-observability release that carries
  it, once the `juniper-observability>=0.4.0` floor is raised to that release.
  Pinned by 61 new tests in `juniper_data/tests/unit/test_security.py`, in two classes marked
  `unit` so that CI's `-m "unit and not slow"` lane runs them. `TestAPIKeyAuth` is unmarked, so a
  test added there would never run in CI. `TestNonAsciiApiKey` covers the non-ASCII mismatch, a
  7x7 equality matrix built to separate the candidate encodings, and the `Request`-level 401.
  `TestNonAsciiApiKeyThroughTheApp` drives `create_app` with auth on and checks that a raw-byte
  header is a 401 and that ten such failures earn a 429. Reverting to the `str` compare fails 60
  of them, the app tests with `assert 500 == 401`. `surrogateescape` fails 15 and strict UTF-8
  fails 33 (juniper-ml's `util/ad-hoc/2026-09-24_bytes_compare_sentry_locals_verify.py`).
  `test_validate_uses_constant_time_comparison` now expects the bytes that `compare_digest`
  receives.

## [0.16.0] - 2026-09-23

### Added

- **A release now notifies the repos that install juniper-data from PyPI**
  (`.github/workflows/notify-consumers.yml`, new; `publish.yml` gains a `notify-consumers` job
  after `pypi`). This is juniper-recurrence#178, and the Overtoad picked cross-repo dispatch. A
  consumer lane scoped to its own paths can't see a break that arrives through this package:
  decision 11 (#369) broke all seven juniper-recurrence bench datasets, and that lane reported
  success for 15 days. Once the PyPI job succeeds, the new job fires `repository_dispatch`
  `juniper-data-published` (`client_payload: {source, version, sha}`) into each consumer. Today
  that's juniper-recurrence, whose bench lane waits until the version is installable and then
  tests exactly that version, past its own `[bench]` cap if necessary. The dispatch **fails
  loudly** (`curl --fail-with-body`). The data-client senders use a bare `curl -X POST`, which
  would report a 403/404 from an under-scoped token as success. `workflow_dispatch` re-sends for
  a version already on PyPI. **A failed dispatch turns the publish run red after PyPI has
  already accepted the release**, so the `pypi` job, not the run, is the publish verdict.

- **The container image can generate `equities` and `equities_seq` datasets** (#421). This was
  an Overtoad decision on 2026-09-22. `requirements.lock` was compiled with
  `--extra api --extra observability --extra mnist` only. pandas reached the image through the
  mnist chain, but yfinance never did, so `EQUITIES_DEPS_AVAILABLE` was `False` and every
  `equities` / `equities_seq` request raised `ImportError(install_hint())`. The image built,
  started, served `/v1/health` and imported cleanly, so every existing check passed. That hurt
  in the stack, because juniper-deploy points juniper-recurrence, whose data path is written for
  `equities_seq`, at this service. The lock now also compiles `--extra equities`. It was
  regenerated **without** `--upgrade`, so the change is additions only: 12 packages
  (`yfinance` 1.7.0, `curl-cffi`, `lxml`, `beautifulsoup4`, `soupsieve`, `peewee`, `protobuf`,
  `multitasking`, `platformdirs`, `pytz`, `cffi`, `pycparser`), and none of the existing 56
  pins moved. `lockfile-update.yml`, `ci.yml`'s freshness gate and every documented refresh
  command carry the new extra. Without it, the freshness gate would fail this lock and the
  automation would strip the extra back out. **Verified on an image built from this tree:**
  - `GET /v1/generators` answers `available: true` for `equities` and `equities_seq`. The
    published 0.15.0 image, probed the same way, answers `false`. That negative control is
    what shows the probe distinguishes the two.
  - `check_image_cpu_only.py` holds with `torch=absent` and 72 distributions.
  - `check_image_no_secrets.py` is clean.
  - `/v1/health` returns 200.

  The image grows by about 22 MB uncompressed on amd64 (179.1 MB to 201.5 MB). Every new compiled
  dependency ships wheels for x86_64 and aarch64 on CPython 3.14 or abi3, so neither arch builds
  from source. **Generating equities data makes outbound calls to Yahoo Finance and SEC EDGAR
  from the container.** Published images pick this up at the next release.

- **`ETag`s and conditional requests on the three single-dataset reads** (APD-DATA-017, Overtoad
  rulings 2026-09-11 and 2026-09-23). `GET /v1/datasets/{dataset_id}` and `GET /v1/datasets/latest`
  carry a STRONG tag, the SHA-256 of the exact response body; `GET /v1/datasets/{dataset_id}/artifact`
  carries a WEAK one, `W/"<checksum>"` -- the 2026-09-11 ruling asked for strong on the premise that
  the stored checksum hashes the served bytes, and it does not (see below), so the Overtoad re-ruled. Preconditions follow RFC 9110 §13.2.2: `If-Match` first, compared strongly, a failure
  answering `412 Precondition Failed`; then `If-None-Match` (a list, possibly over several header
  lines; `*`; `W/` tags compared weakly), a match answering `304 Not Modified` with no body. A field
  that is not a well-formed entity-tag list, or is longer than 8192 characters, is malformed: on a
  read a malformed `If-None-Match` names nothing, and a malformed `If-Match` fails. A precondition
  is never answered for a target that would 404: the artifact route gates it on `store.exists()`
  and decides before the artifact is opened, so a revalidation costs no artifact I/O and a deleted
  artifact is still a 404. An orphaned artifact -- its metadata gone, its file still there -- is
  still served, so its preconditions are judged too, against no validator: only `*` matches it.
  When the metadata cannot be read, the artifact is served without a validator; a malformed
  dataset ID is still the `400` every route gives it.
  All three send `Cache-Control: private, no-cache`: `private` because the API key travels in
  `X-API-Key`, which a shared cache is not obliged to treat as authentication; `no-cache` because
  none of these URIs is immutable -- `dataset_id` hashes the request, not the content, so a
  re-created dataset (and `equities`, whose default `end_date` is today) can serve new data at the
  same URI. The API primer's `immutable` prescription for the artifact is rejected for that reason.
  **Why the artifact tag is weak**: `checksum` covers a canonical serialization of the arrays, while
  stores serve a compressed one (`sha256(served) != checksum` for every store), and identical arrays
  re-serialized -- another numpy or zlib, or the in-memory store's sorted key order -- change the
  bytes but not the checksum. Revalidation is unaffected; `If-Match` can name the artifact only as
  `*`. **Known gap, for future work**: a truly strong artifact validator needs every store to record
  the SHA-256 of the bytes it writes. `juniper_data/api/http_cache.py` sets out the rest.
- **`PATCH /v1/datasets/{dataset_id}/tags` is an optimistic-concurrency write.** It returns the new
  representation's `ETag`, with `Content-Location: /v1/datasets/<dataset_id>` naming the resource
  that tag describes (the request target has no GET of its own); sent back as `If-Match`, a stale
  copy gets `412` and nothing is written.
  The precondition is evaluated against the current metadata inside `update_tags`' lock -- the
  method gains an optional `precondition` callable and raises `PreconditionFailedError` -- so it
  cannot pass and then lose the race. `If-None-Match` naming the current representation is a 412
  here, not a 304 (RFC 9110 §13.1.2), and so is either header when the server cannot read it: a
  write fails closed. The atomicity is per host: LocalFS orders processes with an advisory `flock`,
  and the Redis and Postgres stores inherit a no-op cross-process lock, so for them it holds within
  one process. This is the only write that evaluates preconditions; an `If-Match` on
  `DELETE /v1/datasets/{dataset_id}` is not evaluated.
- **`Content-Location` on `GET /v1/datasets/latest`** (APD-DATA-029), naming the canonical
  `/v1/datasets/<dataset_id>` of the version returned, with the same `ETag` that URI serves. A
  `307` was ruled out: it costs every caller a round trip.
- **`GET /v1/datasets/{dataset_id}/access`** serves `access_count` and `last_accessed_at` with
  `Cache-Control: no-store`. Reading it is not itself recorded as an access.

### Changed

- **The access counters are no longer part of any metadata representation** (APD-DATA-032).
  `access_count` / `last_accessed_at` changed on every read, so a body carrying them was new bytes
  on every request and no strong `ETag` could describe it. They are still stored and maintained
  where they always were -- every `GET /{dataset_id}` and every artifact download, 304s included
  (`/latest`, `/filter` and `/versions` never recorded an access) -- and are read from
  `GET /v1/datasets/{dataset_id}/access`. Every response that embeds metadata -- `GET
  /{dataset_id}`, `/latest`, `/filter`, `/versions`, `POST /v1/datasets`'s `meta`, `PATCH
  .../tags` -- is now typed `PublicDatasetMeta`, which the stored `DatasetMeta` subclasses.
  **Breaking** for any consumer reading the counters from metadata; a census of all nine Juniper
  repositories found none. The wire format is otherwise byte-identical: the metadata routes
  render their own bodies (so the `ETag` hashes the exact bytes sent) through the same
  pydantic-core path FastAPI's `response_model` uses, pinned by
  `test_bytes_match_fastapi_rendering_of_the_public_model` against a real `response_model` route.
  `util/ad-hoc/2026-09-22_verify_conditional_request_tests_are_not_vacuous.py` applies thirty-four
  mutations, one behaviour each, in a scratch copy of the repo, and requires the tests that describe
  each to go red while a named control stays green.
- **The published OpenAPI changes shape.** The metadata component is `PublicDatasetMeta` (it was
  `DatasetMeta`), `DatasetAccessStats` is new, and the validated routes now declare their `ETag`,
  `Cache-Control` and `Content-Location` response headers and their 304 / 412 responses. No
  generated client exists in the ecosystem; one generated from the old schema would see its model
  renamed.
- **The API versioning policy is amended for 0.x** (Overtoad ruling 2026-09-23;
  `docs/api/JUNIPER_DATA_API.md` § API Versioning Strategy). It promised never to remove a response
  field within a major version, which this release does, as the defect-register rulings for this
  arc do knowingly. While juniper-data is `0.x`, `/v1` may change incompatibly, and every such
  change is flagged **Breaking** here; the unconditional guarantees, the deprecation policy's
  advance notice among them, take effect at 1.0.
- **`[0.15.0]` below carried two `### Changed` headings.** #419 folded #418's entry in under a
  new heading instead of the existing one -- the duplicate-category shape that files later
  bullets under the wrong heading. Merged into one; no entry was moved or reworded. The GitHub
  Release notes for v0.15.0 were rendered from the section as it stood and are not re-cut.

### Removed

- **BREAKING (public API): `HuggingFaceDatasetStore` and `KaggleDatasetStore` no longer emit
  `X_full` / `y_full`, and now carve three partitions** (#411). The `[0.14.0]` `### Removed`
  entry deliberately left these two adapters out of decision 11. They cut **two** ways with no
  `X_val`, wrote the retired pair and stamped `generator_version="1.0.0"`, below the 3.0.0
  floor. The generator floor guard could not see them, because it enumerates
  `juniper_data.generators` only. The Overtoad ruled on 2026-09-22 to conform them. What changed:
  - `load_hf_dataset` / `load_kaggle_dataset` return exactly `X_train`, `y_train`, `X_val`,
    `y_val`, `X_test`, `y_test`. They carve like the other real-data sources (`mnist`,
    `csv_import`, `arc_agi`), through `resolve_partition_counts` + `split_three_way`, with
    new `val_ratio` / `test_ratio` parameters. The default is `0.8 / 0.1 / 0.1`, so train
    keeps its 80 % and the old 20 % test becomes 10 % val + 10 % test. Ratios that sum
    above 1 now raise `ValueError`, **before** any download. In particular,
    `train_ratio=0.9` passed alone now fails (0.9 + 0.1 + 0.1) where it used to give a
    90/10 split. Pass `val_ratio` / `test_ratio` explicitly. Rounding follows the same carve
    rule as `csv_import`, so a very small dataset can leave a partition empty (two rows
    carve to 2 / 0 / 0). The old two-way cut left `test` non-empty for any N >= 2.
  - `generator_version` is `3.0.0`, held as a module-level `VERSION` in each store.
    `TestExternalStoresAtTheDecision11Floor` (`tests/unit/test_val_emission_guards.py`)
    pins it at or above the floor.
  - **The dataset ID changes format**, from `hf-<name>-<rows>` to
    `hf-<name>-huggingface-3.0.0-<hash>` (Kaggle likewise). The old ID held neither the version
    nor the partitioning, so a cached two-way artifact could answer a three-way request under
    the same ID, and two partitionings of one dataset collided. It now goes through the same
    `generate_dataset_id` the generator path uses, with one deliberate difference. A `None` seed
    is hashed as a fixed marker, not given BUG-JD-04's per-call nonce. The stores shuffle only
    when a seed is given, so an unseeded load is repeatable. A nonce would have minted a new ID,
    and a new copy in the never-evicting default cache store, on every identical call. Every
    recorded parameter is converted to a plain JSON type before the download, because the ID is
    a JSON hash of them:
    - seeds through `operator.index`, so an `np.int64` seed works and a float seed is rejected;
    - ratios through `float()`;
    - `split` through `str()`, so `datasets.Split.TRAIN` works;
    - column lists into lists of `str`, and Kaggle's `file_name` into `str`.

    Ratios are validated after that conversion, so the check before the download sees the same
    numbers as the carve. A float32 `0.8 / 0.1 / 0.1` sums to 1 only in float32; once widened it
    over-asks, and it is now rejected before any fetch rather than after one.
  - `n_samples`, `n_val` and `class_distribution` in the metadata count the emitted rows.
    Rows beyond a ratio sum below 1 are left out rather than folded into a partition.
  - **Normalisation is fit on train only (decision 7).** HF tabular scaling (`/ max`) and
    Kaggle min-max were fit on every row before the cut, so val/test statistics leaked into
    train's scaling. That is the leak juniper-data#314 fixed for `equities`, `equities_seq` and
    `csv_import`. The statistics now come from `X_train` and are applied unchanged to `val`
    and `test`, so held-out values may fall outside [0, 1]. HF images keep their constant `/ 255`.
    The two `test_load_with_normalization` tests asserted that the whole dataset lay in [0, 1].
    That holds only for the leaky fit, so they now pin the train-only statistics.

  `tests/unit/test_hf_store.py` asserted `"X_full" in arrays`, so the fixture encoded the
  defect. It now asserts the six-key contract. **Scope, unchanged from 0.14.0's note:** no
  route and no service path calls either store. This was a public API surface only, and no
  artifact the service has ever served carried either shape.

### Fixed

- **Every consumer can load an `arc_agi` artifact** (#429, and #427). `task_ids` has been an
  object array since the generator was added, and `np.savez` pickles an object array.
  juniper-data-client's `download_artifact_npz` loads every key under numpy's default
  `allow_pickle=False`, so downloading any arc_agi artifact raised
  `ValueError: Object arrays cannot be loaded when allow_pickle=False`. `task_ids` is now a
  fixed-width unicode array (`<U`), like `ticker_vocab`, with the same values and the same
  alignment to the concatenated `train | val | test` rows. A non-string id is stored as its text.
  Three things change with it:
  - **arc_agi's generator `VERSION` is `4.0.0`, so every arc_agi `dataset_id` changes.** Without
    a bump, a cached artifact still carrying the pickled `task_ids` would keep answering new
    requests under the old id. The same bump closes #427. #402 replaced `task_type`
    `classification` with `structured`, and stopped fabricating `n_classes` and
    `class_distribution`, without a bump, so a store holding a pre-0.15.0 arc_agi artifact kept
    serving that metadata. The bump is MAJOR, as for the equities `5.0.0` correction, and it
    leaves the MINOR bump the partition-provenance spec reserves for the first block-emitting
    release free. `TestEveryGeneratorBumpedForDecision11` records why arc_agi is past `3.0.0`.
    Artifacts already stored at `3.0.0` are not rewritten, and they still need pickle to load.
  - **A fleet guard, `tests/unit/test_artifacts_load_without_pickle.py` (new).** Every generator
    in `GENERATOR_REGISTRY` is built offline, its reserved channels are popped as the create route
    pops them, it is written with `np.savez_compressed` as the stores write it, and every key must
    load back with `allow_pickle=False`. The test enumerates the registry, so a new generator is
    covered the day it lands. Generator tests had asserted on the returned dict only, which is
    why nothing saw the pickle requirement.
  - **The cached store logs a failed cache population instead of swallowing it.**
    `CachedDatasetStore.get_artifact_bytes` re-loads the primary's bytes with
    `allow_pickle=False` to fill the cache, and did it inside `contextlib.suppress(Exception)`.
    For an arc_agi artifact that load raised, so every read missed the cache and nothing was
    logged. The read still succeeds from the primary; the miss is now a `WARNING` with its
    traceback, as `warm_cache` already logged it.

- **The PyPI wheel no longer carries the test suite** (#420) -- the wheel half of what #405
  fixed for the image. `juniper_data/tests/` is a subpackage, so
  `[tool.setuptools.packages.find] include = ["juniper_data*"]` matched it, and **every wheel
  through 0.15.0 shipped it**. The published artifacts were measured:
  `juniper_data-0.14.0-py3-none-any.whl` has **95 test members out of 199**, and the 0.15.0
  wheel has **97 out of 201**. The 0.15.0 figure is from the TestPyPI artifact of the release
  run. v0.15.0 was cut at 2026-09-22 18:55Z, while this fix was in review, so it does not
  carry the fix.
  `.dockerignore` could not reach this, because it governs Docker build contexts, not wheels.
  The fix is `exclude = ["juniper_data.tests", "juniper_data.tests.*"]`. Both patterns are
  needed, because the starred form alone leaves the `juniper_data.tests` package itself.
  **Verified on the built artifact, not on the config.** Against a wheel built from the same
  tree without the fix, the fixed wheel drops **exactly** those 97 members. Its other 103 members
  are byte-identical apart from dist-info `RECORD`, and `sp500_constituents.csv` is still
  included. Measured the same way, the 16 other Juniper wheels on PyPI carry **zero** test
  members, so the defect is specific to data.
  The Dockerfile installs with `pip install .`, so the image's exclusion no longer depends on
  `.dockerignore` alone. The sdist loses the suite too (102 files to 0). Nothing runs it from
  there: CI runs the suite from a checkout, and the TestPyPI verify step reads installed metadata
  only. `ci.yml`'s *Verify build artifacts* step now also asserts that the built wheel holds no
  `tests/` member, alongside the existing `sp500_constituents.csv` check.

- **Review follow-ups to the arc_agi fix above** (#434, for #429; #430 is that entry):
  - **The cached store's population-failure log is bounded.** #430 turned a silently
    swallowed cache population into a `WARNING` with its traceback, and as first merged a
    stored arc_agi artifact that can never be cached then logged one on **every** read (100
    reads gave 100 records). The first failure for a dataset id is now the `WARNING`, and repeats are
    `DEBUG`. The store remembers up to 1,024 warned ids. The first new id past that bound logs
    one more `WARNING`, which says the bound was reached, and later new ids log at `DEBUG`, so a
    cache outage cannot grow the set without limit or go quiet unannounced.
  - **A null arc_agi `task_id` is `"unknown"`**, as a missing one already was. `str(None)`
    would have stored `"None"`, which collides with a real task of that name. The configured
    Hub source carries no ids, so this is defensive.
  - **The pickle-free fleet test fails instead of skipping in CI.** It skipped the two equities
    generators when their extra was missing, which in CI (`.[all]`) could only hide a broken
    install. Locally it still skips.
  - **Operators may delete stored `arc_agi-3.0.0-*` artifacts.** A generate request against
    0.16.0 or later mints a `4.0.0` id, so it never reuses one. They are still reachable by
    their old ids, through a name lookup (`GET /v1/datasets/latest?name=` and `/versions`) when
    one is a name's newest version, and in listings, and loading one still needs pickle.
- **A release's consumer notification no longer passes when no consumer listens** (#431, the
  second residual gap on juniper-recurrence#178). `notify-consumers.yml` as #426 first merged
  it took the dispatch API's `204` as delivery, but GitHub returns it whether or not any workflow in the
  target listens for the event type, so a renamed or missing listener passed silently. The job
  now waits about two minutes for the consumer to start a run titled `juniper-data-published`
  (a dispatch run's default title is its event type), so the consumer's workflow must set no
  `run-name:`. It fails if no run appears, and fails with a different error if the consumer's
  runs could not be listed at all, because then whether a run started is unknown. A failed
  listing, or a body that is not a run listing (not JSON, empty, or no `workflow_runs`), is
  retried within the window, and if some listings failed the "no run" error says how many and
  quotes the last, so an outage after the first listing is not read as a missing listener. Every
  request has a time limit.

## [0.15.0] - 2026-09-22

### Changed

- **`allow_truncation` is now a tri-state, so a caller can REFUSE truncation where the operator
  enabled it** (`APD-DATA-052`). `bool | None`, default `None`: `true` opts in for this request,
  `false` refuses for this request *even where the deployment opted in*, and `null` — the schema
  default, and what an omitted field means — defers to
  `JUNIPER_DATA_CSV_IMPORT_ALLOW_TRUNCATION` / `JUNIPER_DATA_EQUITIES_ALLOW_TRUNCATION`. Applies
  to `csv_import`, `equities` and `equities_seq` (which inherits `EquitiesParams`).

  **This REVERSES a deliberate, documented, test-pinned rule.** "A client cannot opt *out* of the
  operator's choice" was the design until the Overtoad ruled on 2026-09-09 that refusing partial data
  is a **caller** right — the partial-data contract's "option 3", fail the load completely. The
  three `or settings.*` sites became
  `settings.X if params.allow_truncation is None else params.allow_truncation`:
  `generators/csv_import/generator.py` (`_resolve_bounds`) and
  `generators/equities/generator.py` (`_resolve_bounds` **and** `_resolve_incomplete_policy` —
  the flag gates the symbol cap and the unresolvable-fundamentals policy separately, and `false`
  now closes both).

  **`max_bytes` / `max_symbols` still clamp, and that is not an inconsistency.** A resource bound
  may only be pushed toward *more* safety, which is the same direction an explicit `false` pushes;
  neither field lets a request weaken what the operator chose. The stance rides in the *value*
  rather than in `model_fields_set` because `bind_deployment_defaults` ends in
  `model_copy(update=...)`, which adds the key to `model_fields_set` before `generate` runs — a
  presence guard is constant-true downstream of the binder, and would also misread a generated
  client's serialised `false` as a deliberate refusal.

  **No `dataset_id` churn.** `bind_deployment_defaults` stores the *resolved* opt-in, exactly as
  before: an omitted flag used to resolve `false or settings.X` and now resolves to `settings.X`,
  the same value. Only an explicit `false` against a deployment opt-in hashes differently, and
  **that caller regenerates once**. Whether it gets an artifact depends on the input: a request
  that would have truncated is now refused with 422 and mints nothing, while one already within
  the cap succeeds under the new id. The flag is hashed even when it is behaviourally inert.

  **Migration.** A caller that sends `allow_truncation: false` *and* relies on the deployment
  opt-in overriding it now receives **422** instead of a truncated dataset. Send `true`, or omit
  the field, to keep the previous outcome. juniper-canopy stopped sending the field in
  canopy#605, but **juniper-cascor forwards an explicit `false` by design** — `manager.py:3879`
  applies its deployment default only when the key is absent, and
  `test_an_explicit_false_survives_the_deployment_default` pins that. That is the intended
  direction: cascor's own refusal message ("this run explicitly refused a partial one") was a
  cross-repo falsehood before this change and becomes true with it. Neither
  `JUNIPER_DATA_CSV_IMPORT_ALLOW_TRUNCATION` nor `JUNIPER_DATA_EQUITIES_ALLOW_TRUNCATION` is set
  anywhere in juniper-deploy, so the one changed combination is unreachable on the shipped
  deployment today.
  `tests/unit/test_csv_import_generator.py::test_request_cannot_opt_out_of_deployment_allow_truncation`
  was **inverted, not deleted**, to
  `test_request_can_opt_out_of_deployment_allow_truncation`; the half that survives is pinned by
  the new `test_omitted_allow_truncation_still_defers_to_the_deployment`, with equities
  equivalents in `test_equities_generator.py` and `test_equities_seq_deployment_policy.py`.
  `util/ad-hoc/2026-09-22_verify_tristate_tests_are_not_vacuous.py` proves those six tests are not
  vacuous: reverting the sites to the OR reddens exactly the three opt-out tests, and reverting
  the schemas to a plain `bool` reddens exactly the three deference tests.

- **The published container image no longer carries the test suite** (#405). `COPY
  juniper_data/ ./juniper_data/` is a DIRECTORY allowlist, not a file-grained one, and
  `.dockerignore` had no tests rule -- so `juniper-data:0.14.0` shipped its whole suite.
  Measured inside the pulled artifact rather than inferred: **87 named `test_*.py`, 95
  `.py`, 190 files total** (#408 recounted this; #405's own message says 22).
  `juniper-canopy:0.8.0` shipped **zero**, because its `.dockerignore` already carried
  `src/tests/` -- the negative control that makes this a real gap rather than a guess. The
  `**` prefix is load-bearing and was verified against a discriminating control: a bare
  `tests/` matches the context root only and still copies nested test files.
- **`juniper-ci-tools` floor raised to `>=0.9.0` and ceiling widened to `<0.10.0`**
  (#394, #392).

### Fixed

- **`.dockerignore` carried no credential exclusions, and the release path never asserted
  that the app loads** (#408). Docker does not honour `.gitignore`, and the `COPY` is a
  directory allowlist, so a committed `secrets/`, `*.key`, `*.pem`, `.env` or `.env.*`
  would have shipped into a published production image. **Nothing leaked** -- the published
  0.14.0 image was pulled and inspected -- so this closes a latent gap rather than an
  incident. Adds `util/check_image_no_secrets.py`, asserted on both the smoke and publish
  paths; it walks `/app` **and** every installed `juniper*` package, because this image's
  `/app` holds only `['data']` and a top-level listing would pass vacuously, and it exits 2
  on an empty scan rather than reporting success. Also re-enables the import smoke for
  releases: the path that SHIPS previously asserted only torch posture, never that the
  application imports.

- **The causal scale-typo filter shipped in #395 included each point in the median that judged
  it, so a cover-page typo in a series' opening filings survived and was delivered.**
  `pandas.Series.expanding().median()` at position *i* includes position *i*, so an outlier
  dominates its own basis and no `min_periods` value repairs it -- the problem is membership, not
  sample size. Measured against the shipped module and the real SEC cache, AIZ's typo at position
  1 and EOG's at position 0 survived at `min_periods` 1, 2 and 3 alike:

  | ticker | delivered at 4.0.0 | correct | factor |
  |--------|--------------------|---------|--------|
  | AIZ    | 116,799,796,000    | 117,926,517 | 990x |
  | EOG    | 251,931,774,000    | 587,723,622 | 428x |

  The pre-#395 filter caught both, but only by consulting filings that had not happened yet --
  the look-ahead #395 was written to remove. So this is not a revert; it is two changes that keep
  causality and close the hole, and **neither is redundant -- the two regressions prove it one
  each**:

  1. **Every point is judged against the LOWER MEDIAN of what was filed strictly BEFORE it**
     (`generators/equities/generator.py`) -- `prior[(n-1)//2]` of the sorted priors. Both halves of
     that were chosen against a failure the other half causes, and both were found by running the
     code rather than reading it.

     - **Prior, not prior-*accepted*.** Excluding rejected values looks strictly safer and makes
       the filter **absorbing**: if the first value a series offers is a typo the ceiling cannot
       reach, the accepted set is that typo alone, every genuine value is more than a hundredfold
       away from it, and nothing is ever accepted again. The whole real series is deleted and the
       typo is what ships, with no way back, because only an acceptance could widen the basis.
       Both ingredients are in the bundled cache -- a position-0 typo is real (EOG), and four
       series carry sub-ceiling ~1000x typos (PNR 9.84e10, PKG 8.99e10, REG 8.19e10, MAA 7.50e10).
       Only their coincidence is absent, and the shares cache has a 7-day TTL. Pinned by
       `test_a_sub_ceiling_typo_in_the_first_filing_does_not_delete_the_series`, which loses
       **0 of 20** genuine counts under the accepted-only basis and 19 of 20 survive under this one.
     - **Lower median, not the interpolating one.** `statistics.median` of two disagreeing values
       returns their mean, a magnitude neither is near: after a genuine 1.0e8 and a 5.0e10 typo the
       basis for the third point becomes 2.55e10 and the genuine third filing is deleted as a
       hundredfold-low outlier. The lower median is always a number some filing actually reported.

     `min_periods` is gone: with nothing filed before it, position 0 has no relative basis at all,
     and inventing one means looking forward. This alone returns AIZ (position 1) to 117,926,517.

     All three candidate bases deliver **identical multisets across the 483 in-bounds series** of
     the real cache, because the ceiling removes the poisoners before the relative test runs --
     which is exactly why the wrong one looked correct. The separation is visible only on
     constructed shapes; `util/ad-hoc/2026-09-15_compare_outlier_basis_designs.py` is that
     comparison and `util/ad-hoc/2026-09-15_verify_lower_median_over_cache.py` is the whole-cache
     equivalence check.
  2. **`_SHARES_ABSOLUTE_CEILING` tightened from `1e13` to `1e11`.** Nothing relative can reach a
     typo in a series' *first* filing, which is EOG's case, and `1e13` was chosen for headroom
     rather than against the data: over the 486-payload cache, 18 observations across 9 series
     sit in `(1e11, 1e13]` (39 observations across 24 series sit above `1e11` in total). `1e11`
     sits between the largest genuine count in the cache (Citigroup, 2.92e10; NVIDIA second at
     2.45e10) and the smallest demonstrated typo in it (AIZ, 1.168e11) -- 3.4x of headroom below.

     **The ceiling is deliberately not tightened further.** The four largest values that pass it
     are themselves typos -- Pentair 9.84e10 (592x its own median), Packaging Corp 8.99e10
     (949x), Regency Centers 8.19e10 (483x), Mid-America 7.50e10 (659x) -- and the relative
     filter catches every one, delivering all four correctly. Reaching them absolutely would mean
     dropping below Citigroup's genuine 2.92e10 and deleting real mega-cap history. The ceiling
     exists for the one case nothing relative can reach: a typo in a series' first filing.
     Re-measure with `util/ad-hoc/2026-09-15_remeasure_shares_cache_figures.py`.

  **A known false positive is pinned rather than papered over.** Two genuine share classes in one
  series (Berkshire's Class A at 941,481 and Class B at 1,071,666,977) are 1,138x apart, which no
  scale filter can distinguish from a typo of the same magnitude; the later class is now rejected.
  It survived before only because `min_periods=3` switched the filter off for a series' opening
  points -- the same hole that delivered AIZ. The remedy is a class-aware `dei` lookup, recorded
  as `APD-DATA-046` on the Juniper defect register; until it lands, one filtered class is the better trade
  than a scale typo in every series' first filings.

  **`equities` and `equities_seq` go to generator version `5.0.0`.** `generator_version` is hashed
  into `dataset_id`, so without the bump the corrected values would be served under the ID that
  carried the wrong ones. Every artifact minted at `4.0.0` for a symbol with such a typo carries
  it.

  The staleness annotation also stops naming the issuer as the cause: Ford, Nike, Hershey and
  Regeneron are all flagged over a window ending today and all four file a share count on every
  10-Q -- what stopped is this cache's extraction of the `dei` concept, not the company. The
  annotation is still correct; it now says *available* rather than *filed*. juniper-data#395.

- **`arc_agi` declared `task_type="classification"` over a target that is not a class vector, so
  its `n_classes` and `class_distribution` were fabricated.** Its `y` is the stacked padded output
  GRID — the same shape as `X` (`generators/arc_agi/generator.py`) — so flattened it is
  `(n, pad_to*pad_to)`: 900 cells valued in `[-1..9]` at the default `pad_to=30`, not a 10-way
  one-hot. `compute_shape_meta` populates the class fields for `classification` only, by argmax
  over the class axis, so a grid was argmax'd as though it were a one-hot and published
  `n_classes = 900` with a `class_distribution` over grid-cell **positions**. This module's own
  contract says non-classification artifacts exist so they "need not fake a one-hot label";
  `arc_agi` was the artifact being made to fake one.

  A third task type, **`structured`** (`core.meta.TASK_TYPE_STRUCTURED`), now names the case where
  `y` carries the shape of the thing predicted rather than the shape of a label, and `arc_agi`
  declares it. `TASK_TYPE_REGRESSION` gains a constant alongside it; the registry test's allowlist
  is now sourced from those constants rather than restating them, so the vocabulary cannot grow
  without the allowlist seeing it.

  **Additive by construction — no consumer change is required.** `compute_shape_meta` already
  populates the class fields for `TASK_TYPE_CLASSIFICATION` **only**, so any unrecognised value
  falls through with `None`; and a consumer gating on a capability set (juniper-canopy's
  `model.supported_task_types`) simply matches no model, which is the correct answer for a target
  nothing in the platform can fit. The persisted column is a plain `TEXT` with a default and no
  `CHECK`, so existing rows and deployments are unaffected. juniper-data#401.

- **`util/check_image_cpu_only.py` let the `cuda-*` family through, and the merge job's
  digest-identity step accepted any number of linux images per pushed digest.** The 2026-09-07 CUDA
  worker image carried `cuda-toolkit`, `cuda-bindings` and `cuda-pathfinder` next to the `nvidia-*`
  wheels and `triton`; the census forbade only the latter two families, so an image carrying those
  three would have read `cuda_stack=0` (this image runs the census with `EXPECT_TORCH=absent`; the
  rule matters equally there). It now forbids `nvidia-*`, `cuda-*` and `triton`. `publish-image.yml`'s
  merge job also asserts that each pushed per-arch digest resolves to exactly **one** linux image
  whose architecture is the digest file's name, so a multi-platform index could never count an image
  the census did not run on as verified. Follow-up 6a of juniper-ml
  `prompts/thread-handoff_automated-prompts/HANDOFF_2026-09-08_container-registry-rollout-wave-2-opened-and-the-cuda-class-in-three-shapes.md`.

- **BREAKING (contract): `equities` and `equities_seq` go to `generator_version` 4.0.0, and the
  share history they serve is now causal.** Six Overtoad rulings taken 2026-09-09, shipped together
  because each changes artifact content and the version is hashed into `dataset_id` -- which is the
  only thing stopping a cached artifact of the old shape from answering a request made against the
  new one. Every `equities` / `equities_seq` dataset ID changes once.

  - **Every SEC fact is now an observation, not a correction to collapse** (APD-DATA-040).
    `_fetch_shares` kept one value per PERIOD END, the latest-filed one, which discarded the
    original publication whenever a later filing restated the same period -- so the value appeared
    to become knowable on the restatement date, months or years after it actually was, and rows in
    between saw the previous period's figure or nothing. 162 of 485 cached CIKs carry such a
    restatement, 17,569 rows move, ADM (inside the default 14-symbol prefix) by up to +11.55%, and
    9 CIKs had their first count deferred outright -- EXPE by 521 rows. Keyed by `(end, filed)`
    instead, the frame carries the publication history, and `_condition_one`'s as-of join was
    already correct: it was being fed a rewritten past.
  - **The scale-typo filter is causal, and has absolute bounds** (APD-DATA-043, APD-DATA-044). It
    judged every point against the median of the WHOLE history, so which points survived depended
    on filings made after the rows they affect (61 of 485 CIKs lose at least one point). It is now
    an expanding median over facts already filed, plus a floor at **100,000 shares** -- sited above
    PSKY's 1,000-share placeholders and below Berkshire's genuine Class-A low of 941,481. The floor
    is what rescues PSKY, whose placeholders dominated the median that deleted its one real count,
    and it retires the six unusable series outright: TAP, CVNA and FOX now return no shares at all
    and route into the incomplete-data contract, where the default policy refuses, instead of
    delivering a `market_cap` of 0. DDOG recovers a real count it never used to deliver.
    A **ceiling at 1e13** was added in the same change and was NOT part of the ruling: making the
    median causal would otherwise have silently dropped typo detection for early points, since a
    value arriving second of four has no prior basis to be judged against.
  - **A share count that stopped being filed is annotated, not forward-filled in silence**
    (APD-DATA-039, APD-DATA-045). 26 of 485 cached issuers stop before 2025-06-01, one 16.7 years
    back, against a cache-wide median last-as-of of 2026-04-24; every later row reused that value
    and produced an entirely plausible wrong market cap. A series with more than **365 days** of
    silence before its window ends is now `degraded` with the count of affected rows. Measured per
    SERIES, deliberately: a per-row reading flags the tail of every gap, and an annual filer
    produces a 365-day gap once a year by definition.
  - **The SEC shares cache key carries a version, and a TTL** (APD-DATA-039). It was CIK-only with
    neither, so a payload written once could disagree with the endpoint indefinitely while a warm
    hit also skipped the rescue ladder. Existing cache files are orphaned by the new key, which is
    the intended behaviour for a shape change.
  - **`adj_close` left the DEFAULT feature columns** (APD-DATA-041), taking the matrix from 16
    columns to 15. `yf.download(..., auto_adjust=False)` -- which overrides yfinance's own default
    of `True`, so that single argument is what creates the channel -- leaves `close` split-adjusted
    but not dividend-adjusted, making `close / adj_close` a running product of dividends paid AFTER
    each row: 1.0 at the download date, and still 1.13% on the last row of a window ending two and
    a half years earlier. The column is still produced; note that there is currently **no parameter
    to request it back into a dataset**, so this removes the capability until one exists.
  - **`cost_basis` is causal** (APD-DATA-042). It wrote one constant to every row, which is inert
    at the default `purchase_date` and a full future-price leak at any later one -- and
    `purchase_date` is a plain public request field. Rows before the purchase now carry no basis.

## [0.14.0] - 2026-09-08

### Removed

- **BREAKING: no generator emits `X_full` / `y_full`, or any per-generator `*_full` sibling.** Decision 11
  (§9.5) of the ecosystem partition design, juniper-ml
  `notes/JUNIPER_2026-08-29_JUNIPER-ECOSYSTEM_TRAIN-EVAL-TEST-PARTITION-DESIGN.md`. Shipped by #369, merged
  2026-09-06; this section carried no entry for it until now, and 0.14.0 is cut from here.

  **A consumer that wants the whole dataset concatenates the three partitions, in `train | val | test`
  order.** That is exactly how the key was built: `core/split.py` assembled it as
  `np.vstack([X_train, X_val, X_test])` over the contiguous, non-overlapping blocks `split_three_way` cuts
  in that order. For every generator that goes through `core/split.py` the concatenation is therefore
  row-for-row identical to the retired array.

  **Every generator's `VERSION` went `2.0.0` → `3.0.0`** — all sixteen of them. `generate_dataset_id`
  (`core/dataset_id.py`) hashes the version into the id, so a seeded request made after this change
  resolves to a *new* id and a cached `*_full`-bearing artifact can never answer a post-change request.
  That is risk **R-1** of juniper-ml
  `notes/JUNIPER_2026-08-30_JUNIPER-ECOSYSTEM_PARTITION-IMPLEMENTATION-PLAN.md`: without the bump, cache
  state rather than the contract decides which shape a consumer sees. Removing keys is a *second* contract
  change, so the `val` addition's earlier bump does not cover it.

  **Tolerate the family; never require its absence.** Every artifact stored before this change still
  carries `X_full` / `y_full`, and consumers are obliged to keep loading those — `core/meta.py` reads
  `y_full` with `.get()` and falls back to stacking whichever partitions are present. A check that asserts
  `X_full` is *absent* is as wrong as one that requires it.

  **Two generators are row-order exceptions: `equities` and `equities_seq`.** Both built `*_full`
  **entity-major** — each ticker's train, val and test in turn, concatenated across tickers — while their
  partitions are **split-major** (every ticker's train, then every ticker's val, then every ticker's test).
  Same rows, different permutation, identical only for a single-ticker request. Anything that slices the
  whole view by row index — walk-forward cross-validation does — gets different folds from the two orders.
  `juniper_recurrence_model.data.derive_full_split` (juniper-recurrence#150) rebuilds the entity-major
  order by stable-sorting the concatenation on `ticker_code`.

  **For the tabular `equities` generator the concatenation is additionally a lower bound, not a
  permutation.** The retired `*_full` appended each ticker's **entire** conditioned frame
  (`generators/equities/generator.py`, `full_frames.append(frame)`), while `train` / `val` / `test` are
  ratio-bounded slices of that same frame; and the params validator rejects only ratio sums **above** 1.0
  (`generators/equities/params.py`, `train_ratio + val_ratio + test_ratio > 1.0`). So a perfectly legal
  `train=0.6 / val=0.2 / test=0.1` left roughly a tenth of every ticker's rows in no partition at all, and
  `concatenate([train, val, test])` returns fewer rows than the legacy array held.

  **Four repairs landed with the removal, so that nothing regressed on the way out.** Three of them are
  faults the removal itself would have introduced, caught before merge rather than after: `equities_seq`
  would have raised `KeyError: 'X_full'` on **every capped request**, because `records_imported` read an
  array `_assemble` had stopped producing — it is the partition sum now; ARC-AGI's `task_ids` would have
  been dropped from the artifact silently, because `shuffle_and_split_three_way` permutes `extras` in place
  and returns only the six partition keys, and the code merging them back in went out with the `*_full`
  assembly — they are merged in `partition_and_assemble` now, truncated to the partition sum; and
  `csv_import` would have reached `np.vstack([])` (`ValueError: need at least one array to concatenate`)
  for the degenerate-but-valid request whose three partitions are all empty — normalisation is a guarded
  no-op there now. The fourth was already stale on `main`: generator docstrings advertising a `X_full` /
  `y_full` return key, several of which had also never been updated for `val`. A new guard,
  `TestEveryGeneratorBumpedForDecision11` (`tests/unit/test_val_emission_guards.py`), enumerates the
  generators package and pins every `VERSION` — the `val` bump had been verified by a single assertion in
  one generator's suite, so fifteen generators had no guard at all.

  **Not changed here, deliberately: `storage/hf_store.py` and `storage/kaggle_store.py`.** Both still cut
  **two** ways with no `X_val` (`hf_store.py:110`, `kaggle_store.py:212`), still write `X_full` / `y_full`
  (`hf_store.py:147-148`, `kaggle_store.py:244-245`), and still hardcode `generator_version="1.0.0"`
  (`hf_store.py:121`, `kaggle_store.py:220`). Neither `HuggingFaceDatasetStore` nor `KaggleDatasetStore` is
  referenced anywhere outside `juniper_data/storage/` and `juniper_data/tests/`, so no service path is
  affected and no artifact the API serves carries either shape. Whether those stores should partition at
  all is an open product decision, not a change made here.

### Added

- **`publish-image.yml` -- the service container image is published to GHCR on every `v*`
  release** as a multi-arch manifest (`linux/amd64` + `linux/arm64`, native runners, no QEMU),
  tagged `X.Y.Z` / `X.Y` / `latest`, pushed by digest with tags written exactly once by the merge
  job. Wave 2 of the container-registry rollout (juniper-ml
  `notes/JUNIPER_2026-09-05_JUNIPER-ECOSYSTEM_CONTAINER-REGISTRY-PUBLISHING-PLAN.md`); template
  `juniper-cascor-worker/.github/workflows/publish-image.yml`. The PR arm builds both arches and
  pushes nothing. This image ships no torch, and `util/check_image_cpu_only.py` asserts exactly that
  (`EXPECT_TORCH=absent`: no torch, no `nvidia-*` / `triton` distribution) on the PR arm and on the
  publish path, so the 3 GB CUDA stack that reached the worker's first published image cannot creep
  in here unnoticed. Not a required status check (it is `paths:`-filtered).

### Fixed

- **`equities_seq` now binds the deployment policy before hashing, so its `dataset_id` follows the
  policy it actually runs under.** `bind_deployment_defaults` existed only on `EquitiesGenerator`,
  and the create route finds the binder by `getattr` — so for `equities_seq` nothing was bound while
  its `generate` still applied the same symbol cap and the same `allow_truncation` OR through
  `EquitiesGenerator._resolve_symbols`. `generate_dataset_id` therefore hashed the **schema**
  defaults (`max_symbols` unclamped, `allow_truncation=false`) rather than the effective values.
  Proven by execution on 2026-09-08: two `equities_seq` requests, identical but for
  `JUNIPER_DATA_EQUITIES_ALLOW_TRUNCATION` off vs on, hashed to the **same** id, so toggling the
  deployment opt-in kept serving the artifact built under the old policy; `equities` gave two ids
  for the same pair. The sequence generator now delegates to the flat generator's binder
  (`EquitiesSeqParams` subclasses `EquitiesParams`; `model_copy` keeps the concrete class).

  **Deliberate consequence: every `equities_seq` `dataset_id` changes once.** `max_symbols=None`
  now hashes as the bound cap and `allow_truncation` as the effective value, so the first request
  after this ships regenerates. That one-time cache turnover is the point — the old ids were
  computed from a policy the generator did not run under.

- **`equities_seq` now applies the fail / accept / drop contract to rows no rescue path could
  recover.** The sequence generator reuses the flat generator's universe resolution, conditioning
  and normalisation, but had no copy of the incomplete-data block: an unrescued ticker shipped
  there with NaN (or, under `fundamentals_fill="zero"`, `0.0`) `total_shares` / `market_cap` —
  no refusal, no `data_quality` annotation, whatever `allow_truncation` said — while the identical
  request to `equities` was refused with 422. The classify / resolve / fail-or-drop / annotate block
  is extracted into one shared helper, `EquitiesGenerator._apply_incomplete_policy`, called by both
  generators (for the sequence generator: after conditioning and **before** the normaliser fit and
  the windowing, so a dropped ticker reaches neither). The flat generator's behaviour is unchanged
  and its existing tests pin it. Pinned for the sequence generator by
  `test_equities_seq_deployment_policy.py` (default refusal, accept annotates, drop removes the
  ticker from every window and still annotates, drop-that-empties still fails, clean carries no
  annotation).

  **The seq test fixtures were silently exercising the defect.** Their synthetic shares were filed
  after the mocked frame's last trade date, so `total_shares` was all-NaN in every sequence test
  and nothing noticed — there was no policy to notice with. The first filing now lands inside the
  frame; tests that want the refused case pass `shares=None` explicitly.

  Both found by the round-38 handoff validation in juniper-ml (2026-09-08). Also in this change:
  three stale comments corrected in `equities/generator.py` and `params.py` (the KO / ABT
  "no shares concept" example — the on-disk cache holds 71 and 68 dei facts for them; the
  circular-import paragraph, obsolete since juniper-data#333; and two "10-column" feature counts
  that now reference `EQUITIES_FEATURE_COLUMNS`), and the measurement instruments behind the
  round-37 validation's SEC-shares-cache findings graduated from a session scratch directory into
  `util/ad-hoc/2026-09-08_equities_shares_cache_census/` (read-only on the cache, network blocked).

- **The JD-PERF-02 metadata cache was inert in production, and its test suite could not see that.**
  `DatasetStore.__init__` creates the cache state, and `_list_all_metadata_cached` degrades to an
  uncached walk when `_metadata_cache_lock` is absent. **Six of seven stores never called
  `super().__init__()`** — including `LocalFSDatasetStore`, the store `api/app.py` actually wires.
  So every `filter_datasets` / `get_stats` / `list_versions` / `delete_expired` call paid a full
  disk walk, for months, while the cache looked present.

  Measured on `LocalFSDatasetStore` after the fix: of order **100×** at both 100 and 1,000 datasets.
  The exact ratio is instrument- and machine-specific — independent re-measurements on 2026-09-08
  ranged 96–180× at N=100 — so only the order is quotable; the four-significant-figure values an
  earlier version of this entry carried were not reproducible and are withdrawn.

  **Wiring it alone would have shipped a read-your-writes bug.** `_invalidate_metadata_cache()` was
  called only by `InMemoryDatasetStore`; a create against any other store would have stayed
  invisible for the whole TTL. All three mutation paths (`save`, `delete`, `update_meta`) now
  invalidate on **every** store, plus the two lazy-download paths in `hf_store` / `kaggle_store`
  that bypass their own `save`.

  **Why the tests were green.** `test_metadata_cache.py` exercised only `_CountingStore`, a
  purpose-built subclass that *does* call `super().__init__()` — and
  `test_subclass_without_super_init_degrades_gracefully` documented the dead path as a "legacy code"
  hypothetical when it was the production path. Added `TestCacheAgainstRealStores`: four real
  stores × (cache-is-live, save-visible, delete-visible, update-visible), plus a census arm that
  fails if a new concrete `DatasetStore` subclass is neither covered nor explicitly excluded with a
  reason. Verified non-vacuous — removing the `super().__init__()` line turns it red.

  Re-scopes `APD-DATA-019`, which named `total = len(filtered)` as the cost. It is not: `total` is
  an O(1) `len()` on an already-materialised list, **0.000012%** of the call. The O(N) work is
  `list_all_metadata()` (96.8%), which this cache is what bounds.

### Changed

- **BREAKING (default): `fundamentals_fill` is now `"nan"`, was `"zero"`.** The Overtoad decision,
  2026-09-05.

  A `market_cap` of `0.0` is a value no listed company can have, and nothing downstream can tell it
  apart from a measurement: it survives every dtype, range and NaN check, and a model trained on it
  learns from a number a fill policy invented. NaN propagates visibly instead.

  **Know the blast radius before upgrading — measured 2026-09-07, not estimated.** This is not
  limited to the handful of tickers no rescue path resolves. SEC XBRL reaches back only to ~2009,
  and `EQUITIES_DEFAULT_START_DATE` is `2000-01-01`, so **every ticker has trade rows before its
  first filing**. Across the 485-payload SEC cache:

  | Measure | Value |
  |---|---|
  | Earliest first filing, any ticker | **2009-04-15** |
  | Median first filing | **2009-12-18** |
  | Tickers with *no* pre-filing span | **0 of 485** |
  | Mean share of a default window that precedes the first filing | **43.1%** |
  | Median share | **37.3%** |

  Those rows carry NaN in `total_shares`, `market_cap` **and** `days_since_report` (the last is
  filled only under `fundamentals_fill="zero"` — `generator.py`), where they previously carried
  `0.0`.

  **No consumer receives this today**, which is why it shipped as a default rather than behind a
  flag: `equities_seq` is barred from juniper-cascor at three layers (its `dataset_type` Literal,
  the driver's staging map, and the 3-D rejection in the lifecycle manager), and the recurrence
  tier rejects non-finite `X` by name. The figure is a property of the artifact, not an outage.

  Consumers that cannot take NaN in `X` have two explicit options, and choosing one is now a
  decision rather than a default: `fundamentals_fill="zero"` restores the old behaviour, and
  `"drop"` removes the affected rows (which changes the universe size, and is why it is not the
  default either).

  **`juniper-cascor` has no NaN guard on ingested dataset arrays** — its only `torch.isfinite` check
  covers weight patching, not `_artifact_to_tensors`. A NaN dataset will reach training and surface
  as a NaN loss rather than a named refusal.

### Added

- **A fourth rescue rung: `us-gaap:CommonStockSharesIssued`, annotated as its own degraded basis.**
  The Overtoad decision, 2026-09-05. It rescues the three tickers no other rung reaches.

  **Issued is a different quantity, not a weaker measurement of the same one** — it includes
  treasury stock, so it is ≥ shares outstanding, materially so for a company that has bought back
  stock. A `market_cap` built on it therefore *means something else* for that symbol, which is why
  it carries its own `data_quality.degraded` value, `issued_includes_treasury`, rather than being
  collapsed into the existing `period_average` label. A consumer that must compare market caps
  across symbols can now exclude exactly the affected ones.

  **It is the last rung, deliberately.** `WeightedAverageNumberOfSharesOutstandingBasic` is the
  *right* quantity measured over a period; issued is the *wrong* quantity measured exactly. For a
  market cap the first is nearer the truth, so issued is reached only when nothing else reported
  anything at all. Pinned by `test_the_issued_rung_is_last_in_the_ladder`.

### Fixed

- **A same-day restatement could overwrite the current share count — `market_cap` was silently
  wrong on up to 10.4% of a ticker's rows.** The look-ahead fix in 0.13.0 aligns share counts on
  the **filing** date, and two facts can share one: an 8-K restating an old quarter is filed the
  same day as the current 10-Q. The de-duplication kept whichever landed last after
  `set_index("filed").sort_index()` — which is the current period **only if** the re-sort preserves
  the incoming `end`-ascending order among ties. `sort_index()` defaults to `kind="quicksort"`,
  which is not stable, so it did not.

  Measured over the 485-payload SEC cache (`util/ad-hoc/2026-09-05_probe_duplicate_filed_resolution.py`):
  **54 tickers have such a collision and 15, across 9 tickers, kept the restated OLD figure.**

  | Ticker | Filed | Error in `total_shares` / `market_cap` |
  |---|---|---:|
  | DVA | 2013-03-01 | **10.43%** |
  | ORLY | 2012-02-28 | 6.79% |
  | DVA | 2017-02-24 | 6.32% |
  | PRU | 2016-02-19 | 1.35% |
  | KO | 2013-10-24 | 0.92% |
  | **ADSK** | 2020-03-19 / 2024-06-10 | 0.13% / 0.26% |

  **This was reachable at defaults**: the 14-symbol cap keeps `sorted(constituents)[:14]`, and
  **ADSK is position 12**. The wrong figure persists on every row until the next filing.

  The de-duplication now sorts on `(filed, end)` explicitly, so the tie-break is stated rather than
  inherited from an upstream ordering invariant that a refactor could quietly drop. pandas resolves
  a multi-column `sort_values` with `np.lexsort`, which is stable regardless of `kind`.

- **`test_shares_are_not_visible_before_they_were_filed` never inspected `total_shares`.** It
  checked only `report_date`, so an implementation that keeps a correct filing date while shifting
  the share count into the future — a look-ahead in the exact quantity the test is named for —
  passed it. It now checks the value against what had actually been filed on each trade date.
  Mutation-verified: `keep="first"`, the unstable sort, and a `shift(-1)` on `total_shares` are all
  caught; before this change the first and third were not.

- **The look-ahead fix's worked example was false.** 0.13.0 states that AAPL's quarter ending
  2021-03-27 went unfiled until 2021-04-29, "five weeks". AAPL's dei series has **no 2021-03 point
  at all**, and that filing carries `end=2021-04-16` — a **13-day** gap. `end` on the dei
  cover-page tag is an **as-of date**, not a fiscal period end ("as stated on cover of related
  periodic report"). The **−19 days** figure comes from four 2015–2016 filings; 2021's widest gap
  is 14 days, and the genuine outlier is a 10-K/A at **101 days**. The leak, the −19, and the
  325-of-2,266 rows (14.3%) are all confirmed exactly — only the example was wrong. Corrected in
  `generator.py` and the test docstring.

## [0.13.0] - 2026-09-05

### Added

- **Every dataset is partitioned three ways: `train`, `val`, `test`.** `X_val` / `y_val` are new
  NPZ keys and are **not optional**. `val` is the in-loop split — early stopping, candidate
  selection; `test` is touched once, at the end. A consumer that early-stops on `test` because
  `val` was absent is selecting on the split it reports, and its reported score is no longer held
  out. That was the actual state of the ecosystem before this release.

  Two sizing models, selected by `sizing_mode`:

  | Mode | Native size knob means | val / test sized by |
  |---|---|---|
  | `additive` *(default)* | the **train** row count | `val_percent` / `test_percent`, as a percentage of train (40 / 30) |
  | `carve` | the **total** row count | `train_ratio` / `val_ratio` / `test_ratio` |

  Under `additive`, asking for more validation data does not take rows away from training:
  `n_points_per_spiral=97` yields 194 train + 78 val + 58 test. `mnist`, `csv_import` and `arc_agi`
  accept **only** `carve` and refuse `additive` — their row count is not ours to choose, so
  pretending they have a native size knob would be a lie the caller cannot see.

- **`DatasetMeta.n_val`**, defaulted to `0` so an existing stored record still loads.

- **A rescue ladder for shares outstanding — at least 28 of 37 unresolvable tickers rescued.** The
  2026-09-04 census found 37 of 503 S&P 500 constituents returning nothing from either shares
  concept, so their `total_shares` and `market_cap` were zero-filled. SEC's `companyconcept` and
  `companyfacts` disagree for the same CIK, taxonomy and tag: for `KO`, `companyconcept` returns
  636 bytes and **0 facts** while `companyfacts` returns **71**, with a current count of 4.30
  billion shares.

  > **Corrected 2026-09-05, three ways.**
  >
  > 1. **"37 → 1" is not supported; ">= 28 of 37" is.** The probe's own gap list holds **29**
  >    entries (18 rescued at rungs 1–2, 10 at rung 3, 1 unrescuable) while its docstring says 37 —
  >    **eight of the census's names were never probed**, so their outcome is unknown, not rescued.
  > 2. **The mechanism was wrong.** This entry attributed the gap to both endpoints excluding
  >    *dimensional* facts, which multi-class filers produce. That story does not fit its own
  >    example: **KO is single-class** and its rows carry no dimensional keys at all, while the three
  >    genuine multi-class filers (GOOG/GOOGL, NWS/NWSA, FOX/FOXA) all resolved fine. What the
  >    evidence supports is an **upstream regression in `companyconcept` between 2026-06 and
  >    2026-09**: a June-2026 cache holds KO's *same 71 dei facts* from the endpoint that returns
  >    nothing today, and "no data" went **15 → 37** against a constituents list unchanged since
  >    2026-06-03. The ladder is still the right shape — a fallback need not know why the primary
  >    failed — but it is not compensating for a permanent property.
  > 3. **The census figure is not a measurement of absence.** Its instrument maps a 403, a timeout,
  >    a 404 and an empty body onto verdicts the cascade treats identically, with **no retries**, at
  >    ≈8.3 req/s over ~1,509 requests — so "37" cannot be separated from *"37 minus however many
  >    were throttled"*.
  >
  > Also: `companyconcept`'s "~600 B" is the size of an **empty** response; a populated one has a
  > median of **~10.9 KB** across the 485-payload cache, so the honest cost ratio against
  > `companyfacts` is ~455×, not ~8,300×.

  When `companyconcept` yields nothing, the generator now walks `companyfacts`:

  | Rung | Concept | Meaning | Rescues |
  |---|---|---|---:|
  | 1–2 | `dei:EntityCommonStockSharesOutstanding`, `us-gaap:CommonStockSharesOutstanding` | point-in-time | **18** |
  | 3 | `us-gaap:WeightedAverageNumberOfSharesOutstandingBasic` | **period average — not the same quantity** | **10** |
  | — | none | genuinely absent (`STZ`) | 1 |

  `companyfacts` costs ~1.15 s and ~5 MB against `companyconcept`'s ~0.20 s and ~600 B, so it stays a
  **fallback**: paying it per symbol would cut the 14-symbol cap to ~9.

  **Rung 3 is recorded, not hidden.** A market cap built on a period-average share count is a
  different quantity from one built on point-in-time shares, so those symbols are annotated
  `degraded` and logged — never silently mixed in with the rest.

- **`DatasetMeta.data_quality` — the permanent record of what is wrong with what is present.**
  Sibling of `truncation` (which says how much is *missing*), carrying `degraded`, `unrescued`,
  `rows_affected` and the `policy` applied. `None` when the dataset is clean, so presence alone
  answers the question. Travels the same reserved-channel route, popped before checksum and NPZ
  persist.

### Changed

- **BREAKING — `len(X_train) + len(X_test) == len(X_full)` is false.** The identity is now
  `len(X_train) + len(X_val) + len(X_test) == len(X_full)`. It was published as a numbered
  *guarantee* in `docs/api/JUNIPER_DATA_API.md` and `docs/USER_MANUAL.md`, so consumers were
  entitled to rely on it; both now state the three-way form. Any consumer still asserting the
  two-way form fails against every artifact this release produces.

  Two further contract corrections in the same place:

  - "All arrays are 2-dimensional" was **never** true of the six sequence generators, whose `X` is
    `(n, lookback, n_features)`. Dispatch on `meta.sequence`, not on `X.ndim`.
  - `y_*` is `(n, 1)` for regression targets, not only `(n, n_classes)` one-hot.

- **BREAKING — every generator's `generator_version` is now `2.0.0`.** All sixteen. `dataset_id`
  hashes that version, so a seeded request that previously produced a two-way artifact **cannot**
  resolve to a cached two-way artifact now. This is the deliberate mitigation for stale cache
  reads, not an incidental bump.

- **Sequence windowing splits on two boundaries.** `window_regular_series` and
  `window_timed_series` take a required keyword-only `val_ratio`; `window_one_ticker` takes
  `val_cut_ordinal` alongside `cut_ordinal` and routes each window by which interval its **target**
  time falls in. `val_ratio` is required rather than defaulted so a call site that forgets it fails
  loudly instead of silently emitting an empty validation split.

  The no-future-leak invariant is now **transitive**: every train target precedes every val target,
  which precedes every test target. Checking only `train < test` would leave `val` free to overlap
  either neighbour — and `val` is the split early stopping reads. Test takes the *remainder* rather
  than its own rounded share, so no row is lost to independent rounding (`0.8 / 0.1 / 0.1` over four
  rows rounds to `3 + 0 + 0` and discards 25% of the dataset).

- **`equities` splits three ways per ticker**, with `val_ratio` defaulting to `0.1` and
  `test_ratio` reduced `0.2 → 0.1`. Rounding overflow is trimmed from test first, then val, and
  **never** from train — shrinking train to fund a rounding artifact would change what the model was
  fit on. A `train_ratio` + `test_ratio` pair that summed to exactly `1.0` is now refused, because
  the validation share comes out of the same 1.0; state `val_ratio=0.0` to get the old division.

- **A dataset whose fundamentals cannot be resolved is now REFUSED by default.** Previously
  `fundamentals_fill="zero"` turned an unresolvable share count into `total_shares = 0.0` and
  `market_cap = 0.0` — a value no listed company can have — and shipped it silently. The caller now
  takes an explicit path:

  | Gate | `incomplete_rows` | Outcome |
  |---|---|---|
  | unset *(default)* | — | **422**, naming the affected symbols, the row count, and both remedies |
  | set | `accept` *(default)* | rows kept and filled, dataset annotated |
  | set | `drop` | those symbols excluded, **dataset still annotated with what went** |

  The gate is the existing `allow_truncation` — request parameter,
  `JUNIPER_DATA_EQUITIES_ALLOW_TRUNCATION`, or the matching `.env` entry. `incomplete_rows` adds the
  accept-vs-drop refinement an interactive consumer needs, via
  `JUNIPER_DATA_EQUITIES_INCOMPLETE_ROWS`. Dropping every symbol fails rather than succeeding with an
  empty dataset.

- **Six `equities` feature columns that cost no extra request** — the matrix goes 10 → 16. Every one
  was already being downloaded and thrown away:

  | Column | Where it was already coming from |
  |---|---|
  | `adj_close` | parsed out of the Yahoo response, then dropped at the feature step |
  | `dividend`, `split_ratio` | arrive on the **same** call once `actions=True` is set |
  | `days_since_week52_high`, `days_since_week52_low` | fall out of the rolling window already computed |
  | `days_since_report` | the `filed` date already inside the SEC shares payload |

  **Order is part of the contract**: the existing ten keep their positions, so a consumer indexing by
  position is unaffected; the six are appended.

  The three underlying **dates** ship as their own row-aligned YYYYMMDD arrays —
  `week52_high_date_*`, `week52_low_date_*`, `report_date_*` — rather than as feature columns,
  because a raw date in a float32 matrix is a number whose magnitude means nothing. "Days since" is
  the form a model can use. Verified live against AAPL 2013–2021: 34 dividends, and both real splits
  (7:1 on 2014-06-09, 4:1 on 2020-08-31).

- **`juniper-service-core` ceiling raised to `<0.8.0`** so 0.7.0 can be adopted. 0.7.0 re-files
  juniper-ml#1332 under `Added` — it introduces `WorkerCoordinator.release_worker_tasks`, which
  reclaims a worker's in-flight tasks on a clean `/ws/workers` disconnect or a mid-result abort
  instead of waiting out `task_reassignment_timeout`. juniper-data does not import
  `juniper_service_core.workers` or `.websocket`, so this is a ceiling raise for adoptability, not
  a behaviour change here. The lockfile still pins `==0.6.0` and is refreshed separately once 0.7.0
  publishes — constraint-mode `Lockfile Freshness` asks only whether the lock still *satisfies*
  pyproject, so it stays green while stale and nothing prompts the adoption.

### Fixed

- **`delay_product` paired its validation windows with the wrong target.** The generator overwrites
  the forecast target `window_timed_series` emits with the in-window delay product, split by split —
  and its split list omitted `val`. So `X_val` held delay-product windows while `y_val` kept the
  forecast target: features and target from two different problems, on the split early stopping
  reads. The test asserted the product identity on `y_full` only, which is a separate block with its
  own overwrite, so it passed. It now asserts per split.

- **`_classification_meta` under-counted when `y_full` was absent**, stacking only train + test.

- **`csv_import` shipped an unnormalised `X_val`** — it was missing from the train-fit min-max
  application.

- **Look-ahead leak: shares outstanding were visible before they were filed.** The SEC series was
  aligned on the **period end** and forward-filled, so Apple's quarter ending 2021-03-27 — not filed
  until 2021-04-29 — reached every trade date in those five weeks, and `market_cap`, derived from it,
  inherited the leak. A live run surfaced the new `days_since_report` at **−19 days**; a negative
  filing age is the leak stating itself out loud.

  Alignment is now on the **filing date**. A point with no `filed` is **dropped rather than guessed**:
  when a figure became public is exactly what is unknown for it, and substituting the period end
  reinstates the leak. Same class as the normalisation leak fixed in juniper-data#314, and the same
  rule from decision 7 of the ecosystem partition design — no quantity that was not knowable at a
  row's date may reach that row.

- **A present-but-empty SEC concept suppressed the shares fallback.** SEC answers `200` with
  `{"units": {"shares": {}}}` for some filers — `KO` and `ABT` among them. The guard was
  `if payload and payload.get("units")`, and that dict is **truthy**, so the loop accepted the empty
  concept and **broke before trying the `us-gaap` fallback**. `BIIB` has 42 usable facts there and
  was getting none of them: `total_shares` and `market_cap` silently became `0.0` under the default
  `fundamentals_fill="zero"` — a value no listed company can have, and one nothing downstream
  distinguishes from a measurement. The guard now counts facts instead of testing truthiness.

- **A ticker with no shares data at all now says so.** Roughly 4–6% of the bundled S&P 500 universe
  reports no shares concept to SEC under either tag (`KO`, `ABT`, `ABNB`, `AMT`, `BG` confirmed).
  That is not a bug to fix upstream, but it was completely silent: the generator warned only when the
  fetch *raised*, never when it returned nothing. It now logs a warning naming the ticker and the
  `fundamentals_fill` policy that will paper over the gap.

- **`equities` is bounded to 14 symbols, and the silent slice is gone** (defect register
  `APD-DATA-018`, second half — the row is now closed). `EQUITIES_DEFAULT_MAX_SYMBOLS` was `None`,
  meaning **all 503 bundled S&P 500 constituents**, which measurement puts at **18–34 minutes**
  against a 30 s request budget. Worse, `generators/equities/generator.py` cut the universe with a
  bare `ordered[: params.max_symbols]` — it **truncated silently**, recorded nothing, and returned a
  dataset indistinguishable from a complete one.

  **The cap is in SYMBOLS, not bytes, and that is the load-bearing choice.** A cap's unit must be
  something the server can measure **before doing the work**. `csv_import` has a file in hand, so
  bytes are a `stat`. `equities` has **no input** — a request is a ticker list and a date range, and
  its byte count does not exist until the API fan-out the cap exists to bound has already run, so a
  byte cap there could only ever be a *prediction* derived from (symbols × horizon). The symbol
  count is known with **zero network calls**, which is where `_resolve_symbols` raises. Ingest cost
  being per *request* (~1.85 s per Yahoo call plus 1–2 SEC XBRL calls) is why the cap is **sized**
  as it is; it is not why the **unit** is symbols.

  > **Corrected 2026-09-05.** This entry originally argued the unit from a correlation — "163× the
  > payload costs 1.16× the time … the Russell 3000 over one day is 92 KB and 1.7–3.2 h. A byte cap
  > would admit the expensive request and reject the cheap one" — and the direction was
  > **backwards**. The 92 KB came from a purely proportional model (`2,923 symbols × 32.1 B/day`)
  > with no per-request intercept, but that request is 2,923 separate HTTP calls; fitting an
  > intercept to the source document's own two smallest rows gives **~2.07 MB**, *larger* than the
  > 210 KB single-symbol request. Bytes are **positively** correlated with cost here. The cap and
  > its value are unchanged. `163× / 1.16×` is also the two extremes of a non-monotonic four-point
  > series (1 year is *faster* than 1 month), so read it as an order-of-magnitude statement rather
  > than a measurement.

  **14 = 30 s ÷ 2.1 s per symbol.** Same contract as `csv_import`: an oversized universe is
  **refused with 422** until the caller opts in via `allow_truncation`,
  `JUNIPER_DATA_EQUITIES_ALLOW_TRUNCATION`, or the matching `.env` entry; a request may only *lower*
  the cap (`min(requested, deployment)`), and `max_symbols=None` means "no request-side limit", not
  "unbounded". The surviving prefix is deterministic, so a truncated dataset is reproducible.

  **`equities_seq` inherits all of it**, because it reuses the same universe resolution — including
  the annotation, since inheriting a bound while dropping the record of it is the worse half to skip.

- **The truncation descriptor is now one shape for every generator.** `DatasetMeta.truncation`
  carries `reason`, `unit` (`bytes` or `symbols`), `cap`, `requested`, `imported` and
  `records_imported`, replacing the byte-specific `cap_bytes` / `bytes_total` / `bytes_read` of the
  entry below. A consumer can now answer "is this partial, and by how much" without knowing which
  generator produced it. Unreleased-to-unreleased change; no published artifact carries the old keys.

- **`csv_import` sources are bounded, and an over-cap import must be authorised** (defect register
  `APD-DATA-018`). Generation runs inside the request, so a source large enough to outlive the
  client's socket timeout produces a request that cannot succeed however long the caller waits. The
  remedy is to bound the input rather than move generation to an async job.

  **The cap is 128 MiB, and it is measured rather than picked.**
  `util/ad-hoc/2026-09-04_measure_csv_import_throughput.py` timed the whole `generate()` path — the
  parse *and* the per-cell float conversion, which is a large share of the cost — at a median
  **14.4 MB/s** (15.3 MB/s at 3.5 MB, degrading to 13.6 MB/s at 35 MB). 128 MiB is therefore ~8.9 s
  of parsing, inside the ~30 s client budget with room for split, checksum and NPZ persist. Above
  that size the binding constraint stops being time and becomes memory: `_load_csv` materialises one
  Python dict per row before any array exists.

  **An oversized source is refused, not silently truncated.** `POST /v1/datasets` answers **422**
  naming the source size, the cap, and the remedy. 422 is deliberate — it is already on this API's
  surface, so no new status code is introduced.

  **Truncation is opt-in, through three surfaces.** `allow_truncation` as a request parameter, the
  `JUNIPER_DATA_CSV_IMPORT_ALLOW_TRUNCATION` environment variable, or the matching `.env` entry. The
  cap itself is `max_bytes` / `JUNIPER_DATA_CSV_IMPORT_MAX_BYTES`.

  **The bound cannot be defeated by the party it bounds.** A request may only *lower* the cap — the
  effective value is `min(requested, deployment)` — so `max_bytes: 10000000000` cannot skip it, and a
  generated client that serialises schema defaults cannot silently raise a lower operator ceiling.
  `allow_truncation` is a logical OR for the same reason in the same direction: a client cannot opt
  *out* of an operator's choice. **`stat` is only a cheap pre-check, never the bound** — the read
  itself is capped and re-checks what it actually got, so a FIFO (which reports `st_size == 0`) or a
  file that grows between the stat and the open cannot slip past. `JUNIPER_DATA_CSV_IMPORT_MAX_BYTES`
  is constrained `> 0`, because Python reads `read(n)` with `n < 0` as "read everything" — a mistyped
  environment variable would otherwise invert the cap into its opposite.

  **An authorised truncation is recorded permanently.** `DatasetMeta.truncation` carries
  `truncated`, `reason`, `bytes_read`, `bytes_total`, `cap_bytes` and `records_imported`, and is
  persisted with the artifact — so a trainer loading the NPZ months later still learns the data is a
  prefix of its source. It is metadata, not a transient warning. `None` means complete, so the
  field's presence alone answers the question.

  **The cut lands on a record boundary.** A byte cap slices mid-record essentially always, so the
  reader trims to the last newline, drops a partial multi-byte character, and discards a final row
  left short — a newline *inside a quoted field* is legal CSV, so the newline trim alone is not
  sufficient. A truncated JSON array decodes as many complete elements as fit rather than failing;
  JSONL drops only an unparseable **final** line, so a corrupt line mid-file still raises instead of
  importing as a short dataset.

- **The Postgres store carried five hand-maintained copies of `DatasetMeta`'s field list, and every
  one had drifted.** The DDL, `_meta_to_row`, `_row_to_meta`, the upsert and the update each
  transcribed the same 30 fields independently. All five are now **derived from the model**, so a
  new field appears in the schema, the INSERT, the UPDATE and the read without anyone remembering
  to add it.

  Three defects fell out of that drift, all latent because the store is not yet wired into the
  serving path:

  - `n_classes` and `class_distribution` were declared `NOT NULL` long after the model made both
    nullable for regression and sequence artifacts (WS-1 / #168) — **the first regression dataset
    written would have failed the INSERT.**
  - Seven fields were silently dropped on every round trip: `task_type`, `sequence`, `lookback`,
    `time_unit`, `dt_scaling`, `target_scaling` and `truncation`. (The issue named six; `truncation`
    was missed there too.)
  - `_row_to_meta` raised `TypeError` on a NULL `class_distribution`, because its
    `isinstance(..., dict) else json.loads(...)` fallback did not admit `None`.

  `_row_to_meta` now also tolerates a **column that is absent or NULL** where the model supplies a
  default, so a code-ahead-of-schema deploy loads rather than raising `KeyError`. Added columns are
  emitted as `ADD COLUMN IF NOT EXISTS`, and any that is `NOT NULL` carries a `DEFAULT` — without
  one, an `ADD COLUMN` against a populated table fails.

  **No test asserted `_row_to_meta(_meta_to_row(m)) == m`**, which is why five copies could drift
  apart unnoticed. That round trip is now pinned for classification, regression and sequence
  artifacts, alongside schema and statement coverage of every model field.

- **`juniper_data.generators.csv_import` could not be imported on its own.** A circular import
  raised `ImportError: cannot import name 'VERSION'`:

  ```
  csv_import/__init__ -> csv_import.generator  (imports juniper_data.api.settings)
                      -> juniper_data.api/__init__  (eagerly imported .app)
                      -> api.app -> api.routes.generators
                      -> juniper_data.generators.csv_import   # still initialising
  ```

  Importing a submodule initialises its parent package first, so the ordinary leaf import
  `from juniper_data.api.settings import get_settings` dragged the entire FastAPI app and every
  route into the cycle.

  Fixed by exposing `create_app` **lazily** from `juniper_data/api/__init__.py` via a module
  `__getattr__` (PEP 562). `Settings` and `get_settings` stay eager — they are leaves. Nothing
  that merely wants settings pulls the routes in any more, so this closes the whole class rather
  than only the `csv_import` instance. `from juniper_data.api import create_app` is unchanged.

  The defect was **masked in service use** — app startup imports the routes long before anything
  touches `csv_import` — and surfaced only when the subpackage was imported *first*, which is what
  a test, script or external consumer does. It broke pytest collection of
  `test_csv_import_generator.py` in isolation.

  A new `tests/unit/test_no_import_cycles.py` asserts every one of the 16 registered generator
  subpackages imports standalone, and that importing `api.settings` does not load the route
  modules. All of it runs in **subprocesses**: a cycle is a property of a cold interpreter, and an
  in-process assertion would pass with the defect fully present.

- **The feature normaliser was fit on the full set, including chronologically-later test rows.**
  `equities`, `equities_seq` and `csv_import` computed min/max over every row and then applied
  those statistics to the training features — look-ahead leakage, with the training data scaled by
  a maximum that exists only in its future. The fit now comes from the **training rows only**,
  which is decision 7 of the ecosystem partition design.

  `csv_import` needed a structural change rather than a one-line one: it normalised inside
  `_load_and_preprocess`, which runs *before* the split exists, so a train-only fit was not merely
  wrong there but impossible. It now splits first and fits on `X_train`.

  **Deliberate consequence:** `X_test` and `X_full` are no longer bounded by `[0, 1]`. Only the
  fitted partition is. Rows outside the training range legitimately fall outside it, and that
  excursion is real out-of-sample movement — scaling it away is precisely what the leak was doing.

  Two existing tests asserted the `[0, 1]` bound on `X_full` and so were pinning the leak in place
  without naming it; both now assert the bound on `X_train`, and a new discriminating test asserts
  that `X_test` **escapes** the bound — an assertion a full-matrix fit cannot satisfy.

  This is opt-in: `normalize_features` defaults to `False`, and the one persisted equities artifact
  carries `false`.

- **Nine generators were not reproducible at their documented defaults.** `checkerboard`,
  `circles`, `gaussian`, `moon`, `xor`, `csv_import`, `mnist`, `arc_agi` and `equities` declared
  `seed: int | None = Field(default=None)`, so two identical calls at the default configuration
  produced different data — and `shuffle_and_split` re-drew the partition boundaries from OS
  entropy as well. `spiral` was the only 2-D generator with a concrete default; its value (42) is
  now the shared one.

  The default resolves from `JUNIPER_DATA_DEFAULT_GENERATOR_SEED` at import time, falling back to
  the compiled-in `DEFAULT_GENERATOR_SEED`, so a deployment can pin it without editing code.
  Import-time resolution rather than a pydantic `default_factory` keeps the value visible as a
  concrete `default` in `model_json_schema()`, which published clients read. A malformed, negative
  or empty override falls back rather than raising — a configuration error must not make the
  package unimportable.

  **Passing `seed=None` explicitly is unchanged**: it still opts into a fresh draw per call, and
  still receives the BUG-JD-04 cache nonce in `generate_dataset_id` so a seedless request cannot
  collide with a stale seedless artifact. Only the *default* moved.

  `mackey_glass`'s `init_noise_std` gets the same treatment via
  `JUNIPER_DATA_DEFAULT_MACKEY_GLASS_INIT_NOISE_STD`. That knob decides whether that generator's
  `seed` has any effect at all — the seed is consumed only inside `if init_noise_std > 0`, so at
  the default every seed produces byte-identical output. Documented and intentional; exposing the
  knob is what lets a deployment make the generator seed-sensitive without editing code.

  Note `equities` is a special case: its seed is *"unused for the temporal split; retained for API
  parity"*, so defaulting it there is cosmetic. Its real non-reproducibility source is untouched by
  this change — `end_date` defaults to the wall clock, so the same params yield different data on
  different days.

- **`arc_agi` returned an empty dataset, silently, in over ten minutes.** Its Hub source
  `fchollet/arc-agi` does not exist — and was never verified to: it was hardcoded when the
  generator was introduced and never changed, and every test patches the Hub loader, so no test
  ever resolved it live. The fallback `multimodal-reasoning-lab/ARC-AGI` is a
  multimodal reasoning-trace dataset — columns `Question` / `Text Reasoning Trace` / `Final Answer`
  plus 46 image columns, with no `train` or `test`. The parse used `item.get("train", [])`, so all
  2000 rows produced empty tasks and `generate()` returned `X_full` with shape `(0, 900)`: a valid,
  entirely empty dataset, after decoding 17,232 images that were then discarded.

  Nothing rejected it. juniper-data has no empty-dataset check in its API or core layers, so the
  artifact would have been persisted, content-addressed, and served to a trainer as real data.

  **Fixed in three parts.** The source moves to `lordspline/arc-agi` split `training`, which
  carries the canonical ARC schema — note the split is `training`, not `train`, so the old request
  would have failed here too; the pair is now pinned by a test. The unusable fallback is
  **removed**: one that cannot satisfy the parse is worse than none, because it converts a loud
  outage into silent bad data. And two guards were added — a schema check that reads the declared
  columns *before* parsing any row, so a mismatch names its cause, and a non-empty backstop in
  `generate()` that catches the class regardless of why the arrays came back empty.

  **Measured: `> 600 s` → 1.30 s cold (0.67 s warm), and `(0, 900)` → `(1717, 900)`.** Both figures
  in the pair are cold runs; an earlier note compared a warm pre-fix run against a cold post-fix
  one. The old runtime was **not** "almost entirely image decoding": a ~1.09 GB parquet download
  was a substantial share of it, and only 17,232 of the 92,000 image cells were populated — 2000
  rows × 46 columns is the cell count, not a count of images decoded.

  **A checked-in test asserted the defect as correct** and is inverted here, with the reason
  recorded at the test: `test_generate_local_missing_subdirs` asserted that an empty `local_path`
  yields a zero-sample dataset and called that handling the case "gracefully". A caller who typos
  the path now gets an error instead of an empty dataset.


- **`GET /{dataset_id}/artifact` streams the NPZ instead of materialising it** (defect-register
  `APD-DATA-016`). The route returned a `StreamingResponse` wrapping
  `io.BytesIO(get_artifact_bytes(...))`, which bounds the **socket buffer**, not process memory:
  the whole artifact existed in RAM before the response object did, once per concurrent download,
  while the endpoint's name invited the opposite assumption.

  New `DatasetStore.open_artifact_stream(dataset_id, chunk_size=...)` yields the artifact in
  chunks. **It is deliberately not abstract**: the base implementation falls back to
  `get_artifact_bytes`, so all seven existing backends keep working untouched and adding a new one
  does not get harder. `LocalFSDatasetStore` overrides it with a real chunked file read, so the
  memory bound is a property of the *store* rather than of the route.

  **Absence is decided eagerly, before the generator is returned.** A generator body does not run
  until first iteration, so an existence check placed inside one would defer the 404 until after
  the route had already committed to a 200 and sent headers — it would answer *200 with an empty
  body* for a missing dataset. A test pins this by asserting the call returns `None` rather than a
  generator; the mutation that moves the check inside fails exactly that arm.

  Not a wire change: the delivered bytes are identical, verified against the materialised read.
  Chunk size is `ARTIFACT_STREAM_CHUNK_SIZE` (1 MiB).

  **Out of scope, deliberately:** the `ETag` / conditional-GET half of the same primer passage
  belongs to `APD-DATA-017`, which is part of the Overtoad-routed REST group and is not touched here.
  The `application/octet-stream` half was already fixed — `BINARY_MEDIA_TYPE` is `application/zip`
  and owns every call site.

## [0.12.0] - 2026-08-30

### Added

- **`GET /v1/generators` carries the `install_hint` it is documented to carry (`#277`, plan W-4).**
  `GeneratorInfo` declared five fields and no hint, while juniper-ml's experiment driver refused an
  unavailable generator by telling the operator to "see `GET /v1/generators` for the install hint".
  The endpoint now returns it, so the driver's message resolves to something real instead of
  pointing at a field that did not exist.
- **The rate-limit window is operator-configurable (`APD-DATA-033`, `#297`).** `RateLimiter` has
  always accepted `window_seconds` and uses it in three places, but `create_app` passed only
  `requests_per_minute` and `enabled`, so the window was the one knob of three an operator could
  not set. Adds `Settings.rate_limit_window_seconds`, overridable as
  `JUNIPER_DATA_RATE_LIMIT_WINDOW_SECONDS`, defaulted from the same
  `DEFAULT_RATE_LIMIT_WINDOW_SECONDS` object the constructor uses rather than a second copy.
  Worth restating what this was **not**: that constant was never unwired — it is load-bearing at
  all three sites. The gap was only the absent operator-facing setting.
- **Total ordering and keyset pagination on `/v1/datasets/filter` (`APD-DATA-011`,
  `APD-DATA-012`, `#283`).** `filter_datasets` sorted on `created_at` alone; `list.sort` is stable,
  so rows sharing a timestamp came back in whatever order enumeration produced — and
  `LocalFSDatasetStore` enumerates with `Path.glob`, which specifies no ordering. Measured: the
  same six datasets fed in two insertion orders produced exactly reversed pages. Now sorted by
  `created_at` descending with `dataset_id` ascending as the tie-break, reproducible across calls,
  processes, and both store implementations.

### Security

- **The OpenAPI document is served behind the API key, and declares the scheme
  (`APD-DATA-005` + `APD-DATA-024` — one defect wearing two faces).** `openapi_url` was `None`
  whenever any key was configured, so a **secured deployment served no schema at all**; and
  `api_key_header` was instantiated but referenced nowhere, so what it did serve declared no
  `securitySchemes` — an SDK generated from it never sent `X-API-Key`. Neither was fixable alone:
  adding the scheme to a document nobody can fetch changes nothing.
  **The trap worth knowing about:** `EXEMPT_PATHS` already listed `/docs`, `/openapi.json` and
  `/redoc`, and `SecurityMiddleware._is_exempt()` is a bare `path in EXEMPT_PATHS` evaluated
  *regardless of whether a key was supplied*. So simply re-enabling `openapi_url` would **not**
  have put the document behind the key — it would have served it to **everyone**, while looking
  exactly like the intended fix. All three paths were therefore removed from the exempt set, and
  the document is now authenticated like any other route.
  The interactive explorers (`/docs`, `/redoc`) remain unmounted when keys are configured: they
  are browser pages that fetch `/openapi.json` by XHR with no `X-API-Key` header, so serving them
  behind the key could only 401. Local development, where no keys are set, is unchanged.
  The scheme is declared **per protected router rather than app-wide**, so the document stays
  honest — the health probes are genuinely exempt and are not documented as needing a key.
  `auto_error=False` keeps enforcement in `SecurityMiddleware`; the declaration only describes it.

- **CR-024 request-body cap is no longer bypassable (`APD-DATA-002`).** `RequestBodyLimitMiddleware`
  checked only `if content_length is not None and int(content_length) > max_bytes`, so a chunked
  request that sent no `Content-Length` made the first conjunct false and streamed past the 10 MiB
  cap entirely — an unauthenticated memory-exhaustion vector wherever the service runs in the open
  bare/dev profile. `POST`/`PUT`/`PATCH` are now always stream-read against a cumulative cap and
  aborted with 413 mid-stream, with `Content-Length` demoted to an early-reject hint; an
  under-declared length no longer buys passage either. The fully-read body is cached on
  `request._body` so downstream handlers still parse it normally. This restores parity with the
  implementations already shipping in `juniper-cascor` and `juniper-service-core`, where the same
  fix landed and never propagated here.

### Changed

- **Every route declares an explicit `operation_id` (`APD-DATA-023`).** FastAPI derived the
  `operationId` of all 21 operations from the handler name, the full path and the method
  (`create_dataset_v1_datasets_post`), so a handler rename, a router move or a prefix change
  silently renamed every generated-SDK method. Each decorator now carries
  `operation_id="<handler name>"` (`create_dataset`, `download_artifact`, `readiness_probe`, …),
  decoupling the published id from the Python name. This is the one-time change of every published
  `operationId` from the generated shape to the explicit one; no generated SDK exists in the
  ecosystem (`juniper-data-client` is hand-written), so no consumer is affected.
  `tests/unit/test_operation_ids.py` pins the ids at the call site (AST), on the registered routes
  and as a frozen contract in the published document — renaming a handler must not rename its id.

- **Both binary routes declare `application/zip` (`APD-DATA-025`).** `GET /v1/datasets/{id}/artifact`
  answered `application/octet-stream` while `POST /v1/datasets/batch-export` answered
  `application/zip` — two unrelated inline literals. Both payloads are ZIP containers (an NPZ
  artifact is numpy's zip of `.npy` members; the export is a zip of NPZ files), and
  `application/octet-stream` is only the RFC 9110 §8.3 fallback a recipient may assume when no
  `Content-Type` is present at all, so the artifact route now says `application/zip` too. The one
  spelling lives in `api/constants.py` as `BINARY_MEDIA_TYPE`; both routes derive from it, and the
  `Content-Disposition` filenames (`<id>.npz` / `datasets.zip`) are unchanged. **Wire-visible**
  only in the artifact response's `Content-Type` header; `juniper-data-client` returns
  `response.content` without reading it. `tests/unit/test_binary_media_types.py` pins the
  published value, every `media_type=` call site (AST) and the wire — including that the bytes
  really are a zip.

### Fixed

- **A malformed `Content-Length` is a 400, not a 500 (`APD-DATA-036`).** The unguarded
  `int(content_length)` raised `ValueError` inside a `BaseHTTPMiddleware.dispatch`, which propagates
  *outside* `ExceptionMiddleware` — so the app's own `ValueError` handler never saw it and a bad
  client header surfaced as a server fault. It now returns an explicit 400
  `{"detail": "Invalid Content-Length header"}`, matching both sibling implementations.

- **Serialisation faults are reported as `500`, not `400` (`APD-DATA-034`).** The blanket
  `@app.exception_handler(ValueError)` returned `400`, and `pydantic_core.PydanticSerializationError`
  subclasses `ValueError` — so when the app failed to serialise its *own* response, the caller was
  told they had sent a bad request. The defect was invisible to 5xx alerting, misattributed to the
  client, and stripped of its diagnostic by the generic `"Invalid request parameters"` message.
  Unlike `juniper-cascor`, juniper-data has no `coerce_native_scalars` helper pre-empting the common
  numpy-scalar case, so every such fault landed here. `PydanticSerializationError` is now classified
  as the 500 it is and logged at exception level so the traceback survives; a plain `ValueError` is
  unchanged and still returns `400`.

- **A `GET` can no longer silently undo a tag edit (`APD-DATA-006`).** `record_access` — which fires
  on every metadata read and every artifact download — rewrites the *whole* `DatasetMeta` document
  under `_version_lock`, while `PATCH /v1/datasets/{id}/tags` did its own read-modify-write across
  two `asyncio.to_thread` hops taking no lock at all, so the lock protected nothing against it. A
  plain `GET` could interleave between those hops and write back a pre-edit snapshot, discarding the
  tag change with no error anywhere — a silent lost write triggered by a *safe* method. New
  `DatasetStore.update_tags` does the whole read-modify-write inside that same lock in one thread
  hop, and the route delegates to it. The per-process caveat is unchanged (BUG-JD-05): this
  serialises threads within one process, not across a multi-process deployment.

## [0.11.0] - 2026-07-28

### Added

- **SEC-F01 boot-time auth-posture self-check (HO-2 class)**: the API lifespan now calls `enforce_auth_posture(settings.api_keys, require_auth=False, service_name="juniper-data")` from the new `juniper-service-core>=0.5.0,<0.6.0` dependency (`[api]` extra). An empty/blank `JUNIPER_DATA_API_KEYS` secret now produces a loud "running OPEN" WARNING at startup instead of silently serving unauthenticated behind a healthy health check. Escape hatch: `JUNIPER_SKIP_AUTH_POSTURE_CHECK=1`. A `JUNIPER_DATA_REQUIRE_AUTH` fail-closed flag is proposed as the Overtoad-approved follow-up.
- **SEC-F01 fail-closed flag `JUNIPER_DATA_REQUIRE_AUTH`** (`settings.require_auth`, default `false`): when `true`, the boot-time auth-posture check REFUSES startup (CRITICAL + `AuthPostureError`) if no real API key is configured, instead of only warning — the intended posture wherever secrets are provisioned (the composed juniper-deploy stack). The lifespan now passes `require_auth=settings.require_auth`.

## [0.10.0] - 2026-07-17

### Added

- **`[mnist]` extra ships real MNIST / Fashion-MNIST generation (plan unit D2, juniper-ml
  training-runtime-defects plan §4 I-5).** New optional dependency group `mnist = ["datasets[vision]>=4.0.0"]`
  (Hugging Face `datasets` + Pillow for image decode); included in `[all]`. The `requirements.lock`
  compile surface gains `--extra mnist` (lockfile-update workflow, CI freshness gate, and all
  documented copies of the command), so the service Docker image now ships the chain and MNIST
  generation works in containers out of the box. The image pins `HF_HOME=/app/data/hf-cache` so a
  mounted data volume can persist (or pre-seed, for offline deployments) the Hub download cache.
  Added a real-generation integration test (tiny `n_samples`, slow-marked) that asserts the NPZ
  contract shapes — `(n, 784)` float32 X, `(n, 10)` one-hot y — and skips cleanly when `datasets`
  is not installed or the Hub is unreachable with no cache.

- **Generator availability surfaced (D1 / I-5 of the training-runtime defects plan).** Every entry in
  `GET /v1/generators` and every `GET /v1/generators/{name}/schema` response now carries an additive
  `available: bool` reporting whether the generator's optional dependencies are importable in the
  running deployment. Generator classes may declare an `is_available()` hook: `mnist` reports the HF
  `datasets` package, `equities` / `equities_seq` report the `equities` extra; generators without the
  hook (the numpy-only synthetics, and `arc_agi` whose HF need is parameter-conditional with a
  local-file fallback) default to available.

### Fixed

- **MNIST generator now loads the canonical namespaced Hub repositories** (`ylecun/mnist`,
  `zalando-datasets/fashion_mnist`). Bare canonical names (`load_dataset("mnist")`) are rejected by
  the huggingface-hub 1.x URI layer used by `datasets>=5` ("Repository id must be
  'namespace/name'"), so the stable `MnistParams.dataset` values (`"mnist"` / `"fashion_mnist"` —
  the public parameter surface is unchanged) now map internally to the namespaced repos, which load
  identically on older `datasets` versions. Generator `VERSION` bumped 1.0.0 → 1.0.1.

- **`POST /v1/datasets` no longer masks a missing optional dependency as a generic 500.** A generator
  raising `ImportError` (e.g. `mnist` without the HF `datasets` package — observed live as 71 identical
  masked 500s) now returns **`501 Not Implemented`** with the generator's actionable install hint in
  `detail` (`pip install datasets`). The unknown-generator and invalid-params 400 contracts and the
  generic 500 handler for genuinely unexpected errors are unchanged. See juniper-ml
  `notes/JUNIPER_2026-07-11_JUNIPER-CANOPY_TRAINING-RUNTIME-DEFECTS-PLAN.md` §4 I-5.

### Changed

- **CI: per-file coverage is now a blocking gate (ecosystem per-file rollout C-5).** The unit-tests
  job's advisory per-module step — `scripts/check_module_coverage.py`, which only *warned* on modules
  below 85% — is replaced by the shared `juniper-coverage-gap-map --enforce` gate from
  `juniper-ci-tools>=0.6.0,<0.7.0`. CI now **fails** when any source file's statement coverage is
  below 90% or any packaged sub-module's pooled (statement-weighted) coverage is below 95%. The gate
  computes statement % itself from `reports/coverage.json`, so the `branch = true` coverage config
  does not change the gate basis. See juniper-ml
  `notes/JUNIPER_ECOSYSTEM_PER_FILE_COVERAGE_ROLLOUT_SCOPING_2026-06-30.md`. `check_module_coverage.py`
  is retained (still wired into the pre-push hook and `util/run_coverage.bash`).

### Tests

- **Lifted `unit and not slow` lane coverage of `juniper_data` from 86.8% to 98.3%** to satisfy the
  new gate, with no production-code changes. Existing but unmarked genuine unit tests were brought
  into the lane (`test_checkerboard/circles/csv_import/gaussian/moon_generator.py`,
  `test_cached_store.py` — the `@pytest.mark.unit` marker was missing so CI's `-m "unit"` selection
  silently excluded them), and new deterministic (no-sleep) tests were added for the API security
  module, the batch dataset endpoints, the sequence-windowing validation branches, the equities /
  windowed-equities generators' fetch/cache/conditioning helpers (SEC + yfinance mocked, offline),
  and the package `__init__` arc-agi import-fallback branch.

## [0.9.0] - 2026-06-22

### Added

- **New `delay_product` synthetic time-series generator (DP-3 capacity instrument).** An
  irregularly-sampled sinusoid superposition (the same non-uniform Δt sampling as `irregular_sine`)
  whose regression target is the **bilinear product of two delayed in-window values**,
  `y = x(t−τ₁)·x(t−τ₂)`, with `lag1` / `lag2` step-delays kept strictly inside the lookback. The
  product is a quadratic form in the (linear) LMU memory state, so a **linear readout provably cannot
  fit it** (r² bounded below 1) while a **non-linear (random-Fourier-feature) readout can** — making
  it the capacity-demonstrating dataset that exposes a clear nonlinear ≫ linear r² gap, complementing
  the near-linear synthetics where the linear readout is already at its ceiling. Emits the standard
  additive 3-D NPZ contract (`{X, y, dt, target_dt, observed_mask}_{train,test,full}`,
  `task_type="regression"`, `time_unit="steps"`) and reuses the leakage-safe `window_timed_series`
  windowing (the target reads only the emitted window contents; `y_full == concat(train, test)`).
  Registered as `delay_product`; numpy-only, no extra. See juniper-ml
  `notes/JUNIPER_RECURRENCE_DP3_READOUT_SPECTRUM_DESIGN_2026-06-20.md` §8a.

## [0.8.0] - 2026-06-19

### Added

- **Configurable equities regression target (`regression_target`).** `EquitiesParams` (inherited by
  `EquitiesSeqParams`) gains a `regression_target: "next_close" | "return" | "log_return"` option
  controlling the `y_reg_*` array representation:
  - `next_close` (default) — the raw next-day close price, **byte-identical** to prior output;
  - `return` — the simple next-day return `next_close / close - 1`;
  - `log_return` — the log next-day return `ln(next_close / close)`.

  The raw close is non-stationary (it trends with the price level), which a bounded-memory recurrent
  regressor extrapolates poorly; the return variants are stationary — the standard conditioning for
  forecasting on trending price data. Both the flat `equities` and the windowed `equities_seq`
  generators honor it via a shared `EquitiesGenerator._regression_target` helper. The one-hot
  `direction` target, the feature matrix, and every other array are unchanged, and the default keeps
  all existing artifacts byte-identical. Motivated by the juniper-recurrence Δt-LMU `equities_seq`
  finding (raw-close target → r² ≈ −50; see juniper-ml
  `notes/JUNIPER_RECURRENCE_EVALUATION_FINDINGS_2026-06-18.md`).

## [0.7.1] - 2026-06-19

### Fixed

- **Ship the equities S&P 500 constituents CSV inside the wheel.** 0.7.0 packaged only `*.py`, so
  `sp500_constituents.csv` was absent from the built wheel and the `equities` / `equities_seq`
  generators raised `FileNotFoundError` from a pip install of `juniper-data[equities]==0.7.0`. Adds
  a `[tool.setuptools.package-data]` entry (`juniper_data.generators.equities = ["*.csv"]`) so the
  constituents list ships, plus a CI build-step assertion that the CSV is present in the built wheel.
  No API change.

## [0.7.0] - 2026-06-19

### Added

- **Advisory `dt` / `target` scaling meta channel** (juniper-data#179 §A; Δt
  note §6.5): a generator may now report *how* its per-step `dt` and regression
  target should be standardized, via a reserved `"scaling"` key in the
  `generate()` return dict that the dataset route pops into two new optional
  `DatasetMeta` fields — `dt_scaling` and `target_scaling` (JSON-safe
  descriptors, e.g. `{"method": "standardize", "mean": …, "std": …, "min": …,
  "max": …}` or `{"method": "identity"}`; `target_scaling` is keyed by
  target-array name). The scaling is **advisory** — the NPZ keeps RAW arrays
  (every contract invariant, e.g. `dt[:, 0] == 0`, stays intact), so a consumer
  standardizes at ingestion and denormalizes for metrics using the persisted
  stats; nothing in the NPZ is transformed. New `core/scaling.py`
  (`standardize_descriptor` + the exact-inverse `standardize` /
  `inverse_standardize`, with a std≈0 guard for constant data) and
  `core/meta.py::pop_scaling_meta`. The four synthetic generators gain a
  `scaling: "identity" | "standardize"` parameter (default `identity`; the
  `standardize` descriptors are fit on the **train split** only, no test
  leakage). These stats are not derivable from the final arrays, so this is the
  non-derivable generator→meta path deferred from WS-1's lean scope; it closes
  the WS-1 §B denorm round-trip acceptance check. Adds `core/scaling.py` unit
  tests, a `pop_scaling_meta` channel test, a parametrized synthetic emission +
  denorm round-trip suite, and e2e route assertions.

- **Irregular-Δt synthetic generator** (`irregular_sine`): a fourth numpy-only
  regression generator (juniper-data#179 §A) that samples a continuous-time
  sinusoid superposition at **non-uniform** times — each inter-sample gap is
  `sample_dt · U[1 − jitter, 1 + jitter]` — so the windowed artifact carries a
  **genuinely non-uniform** per-step `dt` and a variable `target_dt`. It is the
  synthetic, offline, known-answer counterpart to `equities_seq`'s calendar-gap
  irregularity, exercising the irregular-Δt contract independently of real market
  data (the signal stays closed form at each irregular sample time, so it is
  deterministic given the seed). Backed by a new `window_timed_series(values,
  times, …)` helper (the irregular-Δt sibling of `window_regular_series`, deriving
  per-step `dt` from explicit sample times); `window_regular_series` is unchanged.
  New unit tests (non-uniform-`dt` contract, closed-form known answer at irregular
  times, `jitter` control, determinism), a `window_timed_series` Hypothesis
  property test, and an added `irregular_sine` end-to-end route +
  contract-validator case.

- **Synthetic time-series regression generators** (`multi_sine`,
  `mackey_glass`, `ar_p`): three numpy-only, deterministic, offline
  generators that emit the additive 3-D sequence NPZ contract (WS-1 /
  juniper-data#168) as `task_type="regression"` — the recurse CLI
  "hello-world" datasets ([OQ-5], juniper-data#179 §A). Each samples a
  process at a regular Δt and windows it into `(W, L, 1)` sequences with a
  per-step `dt`, a fixed `target_dt` forecast horizon, an all-ones
  `observed_mask`, and the regression target carried directly in `y_*`
  (no one-hot, so `compute_shape_meta` leaves `n_classes` /
  `class_distribution` None). `multi_sine` is a superposition of K sinusoids
  (closed-form known answer when noise-free); `mackey_glass` integrates the
  canonical chaotic delay-differential equation (β=0.2, γ=0.1, n=10, τ=17)
  by a discrete Euler scheme; `ar_p` is an autoregressive process with
  Gaussian innovations (default stable AR(2)). A new `window_regular_series`
  helper (the regular-Δt sibling of `window_one_ticker`) and a shared
  `SyntheticSequenceParams` base back all three. Unlike `equities` these
  need **no optional extra** (pure numpy) — the zero-dependency smoke
  datasets for the 3-D contract. Registered in the dataset route with
  `time_unit="steps"`; closes the WS-1 §B "pure-regression generator
  traverses the route end-to-end" acceptance check. Adds per-generator unit
  tests (determinism + known-answer + contract), a `window_regular_series`
  Hypothesis property test, and an end-to-end route + client-contract
  integration test.

- **Build provenance on `/v1/health` + `/v1/health/ready`.** The service now
  reports the source `git_sha` and ISO-8601 `build_date` baked into its image
  at build time. New `GIT_SHA` / `BUILD_DATE` / `APP_VERSION` Dockerfile
  build-args become OCI labels (`org.opencontainers.image.revision` /
  `.created` / `.version` — the hardcoded `version="0.6.0"` label is now driven
  by `APP_VERSION`) plus `JUNIPER_DATA_GIT_SHA` / `_BUILD_DATE` env vars; a new
  `juniper_data.provenance` accessor reads them back (both `null` outside a
  provenance-stamped image — local dev / a bare `docker build`). The values are
  also passed into `set_build_info(...)` (Prometheus `juniper_data_build` Info
  metric) and the shared `ReadinessResponse`. Foundation for the ecosystem
  stale-image-detection effort — see juniper-ml
  [`notes/BUILD_PROVENANCE_DESIGN_2026-06-14.md`](https://github.com/pcalnon/juniper-ml/blob/main/notes/JUNIPER_2026-06-14_JUNIPER-ECOSYSTEM_BUILD-PROVENANCE-DESIGN.md).
  Requires `juniper-observability>=0.4.0`.

- **Equities S&P 500 time-series generator** (`equities`): new dataset
  generator producing daily per-(ticker, day) records for S&P 500
  constituents from 2000 to the present. Sources daily OHLCV from Yahoo
  Finance (`yfinance`) and shares-outstanding history from SEC EDGAR XBRL
  (`dei:EntityCommonStockSharesOutstanding`, ~2009→present, forward-filled
  to daily); derives 52-week high/low (rolling 252-session), market
  capitalization (`close × shares`), and a configurable-purchase-date cost
  basis. Emits the canonical NPZ contract with **dual targets**: a one-hot
  next-day direction label (`y_*`, keeps `n_classes == 2`) plus an
  auxiliary next-day-close regression target carried in extra `y_reg_*`
  arrays, with compact row-aligned identifier arrays (`ticker_code_*` +
  `ticker_vocab`, `date_*` as YYYYMMDD ints) and a temporal (date-ordered)
  per-ticker train/test split. The universe and ticker → (name, CIK) map
  ship as a bundled `sp500_constituents.csv` snapshot (503 names). New
  optional extra `juniper-data[equities]` (`yfinance` + `pandas`); SEC
  access uses stdlib `urllib` with retry/backoff. 21 unit tests in
  `test_equities_generator.py` (network mocked). Pre-2009 fundamentals are
  unavailable and represented per a `fundamentals_fill` strategy
  (`zero` / `nan` / `drop`); the dataset is survivorship-biased by current
  constituents and non-deterministic for live ranges (documented).

### Changed

- **`.dockerignore` now also excludes nested `**/*.egg-info/` + `**/*.dist-info/`** (defense-in-depth). The existing `*.egg-info/` matched only the build-context root. juniper-data is **not** vulnerable to the build-provenance version-shadow — it runs `python -m juniper_data` off the installed package (no `/app/src` on `PYTHONPATH`) and its egg-info is at the repo root (already excluded) — so this is preventive consistency with the canopy [#362](https://github.com/pcalnon/juniper-canopy/pull/362) / cascor fixes, where a stale `src/*.egg-info` COPYed onto an import path shadowed `importlib.metadata`'s version.

- **`juniper_data.__version__` now derives from `importlib.metadata`** instead
  of a hardcoded literal (OQ-1 of the build-provenance effort), so it can no
  longer drift from `pyproject.toml`'s `[project].version`. Falls back to the
  literal only in a bare source checkout where the distribution is not
  installed.

- **SEC-16 / POC remediation §2.2**: `MetricsAuthMiddleware.trusted_ips`
  now accepts CIDR ranges (`"172.18.0.0/16"`) in addition to bare IP
  literals. IPv6 zone-ids are stripped (`fe80::1%eth0` → `fe80::1`) and
  IPv4-mapped IPv6 client addresses (`::ffff:172.18.0.5`) are unwrapped to
  IPv4 before the membership check, so a Docker container appearing as
  the v6-mapped form matches an IPv4 CIDR allowlist entry. Implementation
  switches from `frozenset[str]` literal-equality to
  `ipaddress.ip_network` membership; `Settings.metrics_trusted_ips` gains
  a fail-loud `field_validator` so unparseable entries (typos like
  `"172.18.0.0/164"`) raise at app startup instead of silently producing
  an empty allowlist that 403s every scrape. New regression class
  `TestMetricsAuthMiddlewareCIDR` in `test_phase1d_security.py` (8 tests)
  pins: CIDR v4 allow + miss, mixed CIDR + literal, CIDR v6 allow,
  IPv4-mapped IPv6 vs IPv4 CIDR (the docker-bridge regression), IPv6
  zone-id strip, invalid-CIDR raises at `Settings()`, and the default
  `["127.0.0.1", "::1"]` still works. Existing tests that spoofed the
  TestClient hostname `"testclient"` were updated to
  `client=("127.0.0.1", 12345)` so they pass under fail-loud validation.
  Closes the second half of
  [`notes/poc/POC_REMEDIATION_PLAN_2026-05-27.md`](https://github.com/pcalnon/juniper-deploy/blob/main/notes/poc/POC_REMEDIATION_PLAN_2026-05-27.md)
  Wave-1 (§2.1 shipped via #155).

### Added

- **`util/test_agents_md_version_drift.py`** -- portable port of juniper-ml's lint test pinning `AGENTS.md`'s `**Version**:` header to `pyproject.toml`'s `[project].version`. Catches the failure class where a `pyproject.toml` bump leaves the agent-facing contract stale. Bundled with a one-line `AGENTS.md` bump 0.5.0 → 0.6.0 to clear the pre-existing drift this lint surfaces. Wired into the CI tests job next to the existing `test_workflow_script_paths.py` lint.

- **METRICS-MON R3.7 (soak complete)**: macOS leg of the unit-tests CI matrix flipped from `experimental: true` → `experimental: false`, making the `macos-latest` (Python 3.12) leg **required**. Failures on macOS now block the job. The `continue-on-error: ${{ matrix.experimental == true }}` job-level guard is preserved as a future-proof escape hatch for future experimental matrix entries; with `experimental: false` it evaluates to `false`. Soak window 2026-05-01 → 2026-05-15 confirmed clean (per user direction). Closes the post-soak follow-up of the R3.7 fan-out.

- **METRICS-MON R3.7 / seed-(R1.3 design)**: macOS leg added to the unit-tests CI matrix. `.github/workflows/ci.yml::unit-tests` now runs on `${{ matrix.os }}` with a single new `macos-latest` (Apple Silicon / ARM) entry pinned to Python 3.12; Linux legs (Python 3.12 + 3.13 + 3.14) are unchanged. The macOS leg starts in **`continue-on-error: true`** mode for a 2-week soak (2026-04-30 → 2026-05-14) so platform-divergence failures (POSIX-only assumptions in dataset filesystem code, etc.) surface in CI without blocking PRs while environment-specific issues are identified. After the soak, flip the include block's `experimental` flag to `false` to make the macOS leg required. Closes the juniper-data leg of [METRICS_MONITORING_R3_ENTRY_PLAN_2026-04-30.md](https://github.com/pcalnon/juniper-ml/blob/main/notes/code-review/METRICS_MONITORING_R3_ENTRY_PLAN_2026-04-30.md) §3 Q1.

### Changed

- **METRICS-MON R2.1.2 / seed-06**: migrated to the shared `juniper-observability` package. `juniper-data[api]` now depends on `juniper-observability>=0.1.0a0`. The cross-cutting machinery (`DependencyStatus`, `ReadinessResponse`, `JuniperJsonFormatter`, `RequestIdMiddleware`, `PrometheusMiddleware`, `configure_logging`, `configure_sentry`, `get_prometheus_app`, `set_build_info`, `request_id_var`, the `UNMATCHED_ENDPOINT_LABEL` constant, and the `_strip_sensitive_headers` SEC-10 hook) now lives in the shared library and is re-exported from `juniper_data.api.observability` and `juniper_data.api.models.health` for backwards compatibility — every existing import path continues to work unchanged. `MetricsAuthMiddleware` (SEC-16, juniper-data-specific) and the dataset-generation Prometheus metrics (`record_dataset_generation`, `set_datasets_cached`) stay in this repo. New wire-compat snapshot test (`tests/unit/test_r2_1_2_wire_compat.py`) pins the externally-observable shape of `/v1/health/ready`. See [`notes/code-review/METRICS_MONITORING_R2.1_SHARED_OBSERVABILITY_DESIGN_2026-04-28.md`](https://github.com/pcalnon/juniper-ml/blob/main/notes/code-review/METRICS_MONITORING_R2.1_SHARED_OBSERVABILITY_DESIGN_2026-04-28.md) in juniper-ml. Companion PRs migrate juniper-cascor and juniper-canopy in dependency order.

### Changed (potentially breaking)

- **METRICS-MON R1.2 / seed-02 / seed-03**: `/v1/health/ready` now returns **HTTP 503** (not 200) when a required dependency is unhealthy, with body `status="not_ready"`. `/v1/health/live` runs an in-process liveness tick (storage directory check) within a 250 ms budget and returns **HTTP 503** on tick failure or budget exceedance. Both endpoints emit a new `X-Juniper-Readiness` / liveness body fields (`tick`, `duration_ms`) so probe diagnostics surface in orchestrator logs without body parsing. Operators relying on `kubectl` readiness probes pointing at `/v1/health/ready` will now see traffic withdrawn from pods whose storage path is unreachable. See [`notes/code-review/METRICS_MONITORING_R1.2_PROBE_DESIGN_2026-04-27.md`](https://github.com/pcalnon/juniper-ml/blob/main/notes/code-review/METRICS_MONITORING_R1.2_PROBE_DESIGN_2026-04-27.md) in juniper-ml for the cross-repo contract; companion PRs land in juniper-cascor, juniper-canopy, and juniper-deploy. `/v1/health` (the legacy combined endpoint) is unchanged.

### Security

- **SEC-01 / JD-SEC-02**: `APIKeyAuth.validate` now compares the presented API key against each configured key with `hmac.compare_digest`, eliminating the timing side-channel that Python's `in` set-membership comparison exposed. The loop deliberately does not short-circuit on first match.
- **JD-SEC-01**: `LocalFSDatasetStore` validates every `dataset_id` through an allowlist regex (`[A-Za-z0-9][A-Za-z0-9._\-]{0,127}`) and then checks that the resolved path stays within the configured base directory before any filesystem access. `ValueError` is raised for any traversal attempt and mapped to HTTP 400 by the existing exception handler; `DatasetStore.batch_delete` catches it so a single bad ID does not abort the batch.
- **JD-SEC-03 / SEC-02**: `RateLimiter._counters` replaced with `cachetools.TTLCache(maxsize=10_000, ttl=window_seconds)`, giving automatic entry eviction and a hard memory ceiling so rotating source IPs cannot exhaust memory. A one-shot warning is logged when the cache crosses 80% capacity. `cachetools>=5.3.0` added to base dependencies.
- **SEC-04** (Phase 1D, 2026-04-24): `POST /v1/datasets` now runs `generator_class.generate(params)` via `asyncio.to_thread`, moving the potentially CPU-bound generator call off the event-loop thread so concurrent HTTP requests are not blocked while a dataset is being synthesized.
- **SEC-10** (Phase 1D): `configure_sentry` now registers a `before_send` hook (`_strip_sensitive_headers`) that redacts `X-API-Key`, `Authorization`, and `Cookie` on every outbound event. `send_default_pii` still honors the operator-facing `JUNIPER_DATA_SENTRY_SEND_PII` setting (default `False`), but the filter acts as defense-in-depth so API keys never reach Sentry regardless of that flag.
- **SEC-16** (Phase 1D): `/metrics` mount is wrapped by a new `MetricsAuthMiddleware` ASGI shim that restricts access to a configurable trusted-IP allowlist (new setting `metrics_trusted_ips`, default `["127.0.0.1", "::1"]`). Unauthorized scrapers receive a plain-text 403 without hitting the Prometheus ASGI sub-app.

### Added

- Hardcoded-values refactor (Wave 1): three new layer-scoped constants modules — `juniper_data/api/constants.py` (32 symbols: header names, status code defaults, body/rate-limit limits, error message templates, exempt paths), `juniper_data/storage/constants.py` (16 symbols: filenames, metadata keys, table/column names), `juniper_data/core/constants.py` (11 symbols: encoding strings, magic numbers, fixed metadata keys). Per-generator `Field(default=...)` defaults moved from inline literals into named module constants in each generator's `params.py`.
- **XREPO-01b / DC-02**: new `MoonGenerator` (two interleaving half-moons) registered under the `"moon"` key in `GENERATOR_REGISTRY`, closing the client/server gap where `juniper_data_client.constants.GENERATOR_MOON` previously pointed at a generator that did not exist. Includes `MoonParams` (Pydantic), per-field defaults in `generators/moon/defaults.py`, and a full unit suite in `tests/unit/test_moon_generator.py` mirroring the circles generator's tests.

### Changed

- Hardcoded-values refactor (Wave 2 + Wave 3): replaced ~115 inline literals across 17 files in the api, storage, and core layers, plus all 7 generator parameter modules. Application code now imports from the new constants modules instead of embedding literals.
- HTTP status codes now use `starlette.status` constants (e.g., `HTTP_404_NOT_FOUND`) instead of integer literals across `routes/`, `middleware.py`, and `security.py`.
- Encoding literals (`'utf-8'`) consolidated into `core/constants.py` and reused across artifact, secrets, and storage modules.
- AGENTS.md "Code Style Conventions → Constants" section updated to document the layer-scoped constants module pattern and the `starlette.status` rule.

### Fixed

- **CONC-12 / BUG-JD-11** (Track 3 Phase 3D, 2026-04-27): `DatasetStore.record_access` (`juniper_data/storage/base.py`) now wraps the entire `get_meta` → in-memory increment → `update_meta` sequence inside `with self._version_lock:`, so two concurrent requests racing on the same dataset can no longer both read the same count, both increment locally, and both write back the same new value. The class-level `_version_lock` already exists for `save_versioned`; this reuses it. Per-process locking only — multi-process deployments still accept best-effort counting per the BUG-JD-05 caveat. Verified by `juniper_data/tests/unit/test_record_access_concurrency.py::TestRecordAccessAtomicity` (4 tests, including a deepcopy + sleep-widened concurrency test that fails on the pre-fix code with `1 == 16` lost-updates and a tracing-lock test that asserts the lock is held across both `get_meta` and `update_meta` calls).

### Notes

- Pydantic `Field` defaults remain literal-equivalent — Wave 5 verified that `SpiralParams`, `XorParams`, `CirclesParams`, `GaussianParams`, and `CheckerboardParams` produce SHA-256-identical `X_full` / `y_full` / split arrays at `seed=42` between this branch and `origin/main`.
- All existing tests pass without modification; pre-commit (19 hooks: ruff lint+format, mypy, bandit, yamllint, shellcheck) is clean.
- No public API changes; HTTP request/response shapes, settings prefix, and storage formats are unchanged.

## [0.6.0] - 2026-04-08

**Summary**: Dataset versioning, batch operations, systemd integration, PostgreSQL reliability fixes, and security hardening for CSV imports.

### Added: [0.6.0]

- **Dataset versioning support (CAN-DEF-005 Phase 1)**: Logical dataset names with auto-incrementing version numbers, `GET /v1/datasets/versions`, `GET /v1/datasets/latest`
- **Batch operations (CAN-DEF-006)**: `POST /v1/datasets/batch-create`, `PATCH /v1/datasets/batch-tags`, `POST /v1/datasets/batch-export`
- **Docker secrets support** via `get_secret()` utility (`juniper_data/core/secrets.py`)
- **Systemd service unit and management CLI** for juniper-data (`feature/systemd-phase2`)
- **CSV import path traversal protection** (`JUNIPER_DATA_IMPORT_DIR` setting)
- **Documentation link checker `--cross-repo skip` mode** for CI pipelines

### Fixed: [0.6.0]

- **Version synchronized** across `__init__.py`, `pyproject.toml`, and `Dockerfile` to 0.6.0
- **PostgreSQL metadata/artifact split-brain** on save failure — transaction now rolls back both atomically
- **PostgreSQL temp artifact race conditions** on concurrent saves — deterministic cleanup added
- **Advisory lock namespace collision** between dataset ID and version allocation — namespaced locks
- **PostgreSQL dataset versioning metadata persistence** — fields now correctly persisted across store operations
- **Dataset version allocation atomicity** — prevents race condition on concurrent version creation
- **Generic `n_classes` fallback** replacing spiral-specific `params.n_spirals` reference that would crash for non-spiral generators with empty training sets

### Changed: [0.6.0]

- **Updated GitHub Actions**: actions/checkout v4.2.2 -> v6.0.2, actions/setup-python v5.6.0 -> v6.2.0, actions/upload-artifact v4.6.0 -> v7.0.0, actions/cache v5.0.3 -> v5.0.4, codecov/codecov-action v5.5.2 -> v6.0.0, github/codeql-action v3.28.0 -> v4.35.1
- **AGENTS.md comprehensive audit and update** to reflect v0.5.0 conventions, conda environment prerequisites
- **Lockfile update workflow** improved for proper CI generation
- **Documentation suite updates**: developer cheatsheet, documentation overview, broken link fixes, version compatibility in REFERENCE.md

### Security: [0.6.0]

- CSV import generator now validates file paths against configurable `JUNIPER_DATA_IMPORT_DIR` directory to prevent path traversal attacks

### Technical Notes: [0.6.0]

- **SemVer impact**: MINOR — New versioning and batch endpoints, systemd integration, security hardening; backward compatible
- **PostgreSQL fixes**: 5 reliability improvements covering split-brain, race conditions, lock collisions, and metadata persistence

---

## [0.5.0] - 2026-03-03

**Summary**: Comprehensive security hardening — security headers middleware, request body limits, error response sanitization, restrictive CORS defaults, rate limiting enabled by default, /metrics authentication, conditional API docs, and scheduled security scanning.

### Security: [0.5.0]

- Added `SecurityHeadersMiddleware` — X-Content-Type-Options, X-Frame-Options, Referrer-Policy, Permissions-Policy, conditional HSTS
- Added `RequestBodyLimitMiddleware` with configurable max body size (default 10MB)
- Sanitized `ValueError` handler to return generic error messages; internal details logged at DEBUG level
- Changed CORS origins default from `["*"]` to `[]` (no origins allowed by default)
- Changed rate limiting default from disabled to enabled
- Added API key requirement for `/metrics` endpoint (removed from exempt paths)
- Added conditional API docs — `/docs`, `/redoc`, `/openapi.json` disabled when API keys are configured

### Added: [0.5.0]

- `.github/workflows/security-scan.yml` — Weekly scheduled security scanning (Bandit, pip-audit)

### Changed: [0.5.0]

- Updated test fixtures for new security defaults (rate limiting, CORS)

### Technical Notes: [0.5.0]

- **SemVer impact**: MINOR — New middleware, changed security defaults (non-breaking: configurable via env vars)
- **Test count**: 766 passed, 0 failed
- **Part of**: Cross-ecosystem security audit (7 repos, 24 findings)

---

## [0.4.2] - 2026-02-17

**Summary**: CI/CD workflow triggers expanded to cover all JuniperData branches, and `.gitignore` updated to properly exclude `__pycache__` directories.

### Changed: [0.4.2]

- **CI-003: CI workflow branch triggers** — Added `subproject.juniper_data.**` pattern to `.github/workflows/ci.yml` push triggers so CI runs automatically on all JuniperData feature and release branches
- **`.gitignore` cleanup** — Uncommented `__pycache__` exclusion patterns; removed tracked `__pycache__` files from repository

### Technical Notes: [0.4.2]

- **SemVer impact**: PATCH -- CI/CD and gitignore configuration only; no API or code changes
- **Test count**: 699 tests (658 service + 41 client), all passing

---

## [0.4.1] - 2026-02-17

**Summary**: Bug fixes for MNIST generator tests, Bandit security scan compliance, and arc-agi optional dependency. First official JuniperData release with all 699 tests passing and CI/CD pipeline fully green.

### Fixed: [0.4.1]

- **MNIST-001: 12 Failing MNIST Generator Tests**
  - Generator's `_load_and_preprocess` called `ds.with_format("numpy")` for bulk column access, but test mocks didn't configure `with_format()`, returning a generic `MagicMock` that produced empty arrays on `np.array()`
  - Fixed by adding `formatted_ds` mocks returning proper numpy data in `_make_mock_hf_dataset()` and `test_generate_image_without_convert()`
  - Added missing `n_samples` support via `ds.select(range(params.n_samples))` in the generator

- **SEC-007: Bandit B615 nosec Placement**
  - Moved `# nosec B615` from the comment line above `hf_load_dataset()` to inline on the call itself
  - Bandit only honors `# nosec` directives on the same line as the flagged code

- **DEP-001: arc-agi Optional Dependency**
  - Made `arc-agi` an optional dependency to prevent `ImportError` when importing `juniper_data` in environments without `arc-agi>=0.9.0` installed (e.g., juniper-cascor)

### Technical Notes: [0.4.1]

- **SemVer impact**: PATCH -- Bug fixes only; no API changes
- **Test count**: 699 tests (658 service + 41 client), all passing
- **CI/CD**: All jobs green across Python 3.12, 3.13, 3.14

---

## [0.4.0] - 2026-02-17

**Summary**: Integration Infrastructure & Extended Data Sources - Docker containerization, health probes, E2E testing, shared client package, dataset lifecycle management, 8 dataset generators, 7 storage backends, comprehensive CI/CD pipeline with security scanning, and full API documentation for ecosystem integration.

### Added: [0.4.0]

- **DATA-012: Shared JuniperData Client Package** (`juniper_data_client/`)
  - Standalone pip-installable package consolidating client code from juniper-cascor and JuniperCanopy
  - **Package files**: `client.py`, `exceptions.py`, `__init__.py`, `py.typed`, `pyproject.toml`, `README.md`
  - **JuniperDataClient class** with all API methods:
    - Health: `health_check()`, `is_ready()`, `wait_for_ready()`
    - Generators: `list_generators()`, `get_generator_schema()`
    - Datasets: `create_dataset()`, `create_spiral_dataset()`, `list_datasets()`, `get_dataset_metadata()`, `delete_dataset()`
    - Artifacts: `download_artifact_npz()`, `download_artifact_bytes()`, `get_preview()`
  - **Custom exceptions**: `JuniperDataClientError`, `JuniperDataConnectionError`, `JuniperDataTimeoutError`, `JuniperDataNotFoundError`, `JuniperDataValidationError`
  - **Enhanced features** over original implementations:
    - Automatic retry logic with configurable backoff (429, 5xx errors)
    - Connection pooling via `requests.Session` with `HTTPAdapter`
    - Context manager support (`with JuniperDataClient() as client:`)
    - Full type hints with mypy strict mode and `py.typed` marker
  - **Dependencies**: numpy>=1.24.0, requests>=2.28.0, urllib3>=2.0.0

- **DATA-013: Client Test Coverage** (`juniper_data_client/tests/`)
  - 35 comprehensive unit tests using `responses` library for HTTP mocking
  - 96% code coverage (no live service required)
  - Test classes: `TestUrlNormalization`, `TestClientConfiguration`, `TestHealthEndpoints`, `TestGeneratorEndpoints`, `TestDatasetCreation`, `TestDatasetRetrieval`, `TestArtifactDownload`, `TestPreview`, `TestDatasetDeletion`, `TestErrorHandling`

- **DATA-014: XOR Generator** (`juniper_data/generators/xor/`)
  - New classification dataset generator for XOR problem
  - `XorParams`: `n_points_per_quadrant`, `x_range`, `y_range`, `margin`, `noise`, `seed`
  - `XorGenerator`: Stateless generator following `SpiralGenerator` pattern
  - 4 quadrants around origin with opposite classes in diagonal quadrants
  - Registered in `GENERATOR_REGISTRY` alongside `spiral`
  - 18 unit tests with full coverage

- **Gaussian Blobs Generator** (`juniper_data/generators/gaussian/`)
  - Mixture-of-Gaussians classification dataset generator
  - `GaussianParams`: `n_blobs`, `n_points_per_blob`, `centers`, `std`, `seed`
  - Configurable cluster centers and covariance
  - Registered in `GENERATOR_REGISTRY`

- **Concentric Circles Generator** (`juniper_data/generators/circles/`)
  - Binary classification with inner and outer circle classes
  - `CirclesParams`: `n_points`, `inner_radius`, `outer_radius`, `noise`, `seed`
  - Registered in `GENERATOR_REGISTRY`

- **Checkerboard Generator** (`juniper_data/generators/checkerboard/`)
  - 2D grid pattern with alternating class squares
  - `CheckerboardParams`: `n_points`, `grid_size`, `noise`, `seed`
  - Registered in `GENERATOR_REGISTRY`

- **CSV Import Generator** (`juniper_data/generators/csv_import/`)
  - Import datasets from CSV or JSON files
  - `CsvImportParams`: configurable feature and label columns
  - Registered in `GENERATOR_REGISTRY`

- **MNIST Generator** (`juniper_data/generators/mnist/`)
  - MNIST and Fashion-MNIST dataset generator
  - Downloads and prepares standard handwritten digit or fashion item classification datasets
  - `MnistParams`: `variant`, `n_samples`, `seed`
  - Registered in `GENERATOR_REGISTRY`

- **ARC-AGI Generator** (`juniper_data/generators/arc_agi/`)
  - ARC-AGI (Abstraction and Reasoning Corpus) dataset generator
  - Visual reasoning tasks from the ARC benchmark
  - `ArcAgiParams`: task configuration parameters
  - Registered in `GENERATOR_REGISTRY`
  - Requires `arc-agi>=0.9.0` dependency

- **Extended Storage Backends** (`juniper_data/storage/`)
  - `CachedDatasetStore` (`cached.py`) — Caching layer wrapping any `DatasetStore` with error logging
  - `HuggingFaceDatasetStore` (`hf_store.py`) — HuggingFace Hub storage backend
  - `KaggleDatasetStore` (`kaggle_store.py`) — Kaggle Datasets storage backend
  - `PostgresDatasetStore` (`postgres_store.py`) — PostgreSQL storage backend
  - `RedisDatasetStore` (`redis_store.py`) — Redis storage backend

- **Environment Variable Management**
  - `.env` file support via `python-dotenv` / `load_dotenv()`
  - Refactored environment variable retrieval in `__init__.py` for clarity and consistency
  - Added `.env` to `.gitignore` for secret protection

- **Gitleaks Secret Scanning**
  - `.gitleaks.toml` configuration with allowlist for historical commits
  - Integrated into CI pipeline via `gitleaks-action`

- **Extended Test Suite** (15 new test files)
  - Generator tests: `test_gaussian_generator.py`, `test_circles_generator.py`, `test_checkerboard_generator.py`, `test_csv_import_generator.py`, `test_mnist_generator.py`, `test_arc_agi_generator.py`
  - Storage tests: `test_cached_store.py`, `test_hf_store.py`, `test_kaggle_store.py`, `test_postgres_store.py`, `test_redis_store.py`
  - Infrastructure tests: `test_init.py`, `test_middleware.py`, `test_security.py`
  - Integration: `test_security_integration.py`

- **DATA-016: Dataset Lifecycle Management**
  - Enhanced `DatasetMeta` model with lifecycle fields:
    - `tags: List[str]` - Dataset tagging/labeling
    - `ttl_seconds: Optional[int]` - Time-to-live configuration
    - `expires_at: Optional[datetime]` - Computed expiration time
    - `last_accessed_at: Optional[datetime]` - Access tracking
    - `access_count: int` - Usage counter
  - Enhanced `DatasetStore` with lifecycle methods:
    - `update_meta()`, `list_all_metadata()`, `record_access()`
    - `is_expired()`, `delete_expired()`, `filter_datasets()`, `batch_delete()`, `get_stats()`
  - New API endpoints:
    - `GET /v1/datasets/filter` - Filter datasets by generator, tags, dates, sample count
    - `GET /v1/datasets/stats` - Aggregate statistics
    - `POST /v1/datasets/batch-delete` - Bulk delete operation
    - `POST /v1/datasets/cleanup-expired` - Remove expired datasets
    - `PATCH /v1/datasets/{id}/tags` - Add/remove tags
  - 44 new tests (27 unit + 17 integration)

- **Integration Development Plan** (`notes/INTEGRATION_DEVELOPMENT_PLAN.md`)
  - Compiled 20 outstanding work items from 4 documentation files and source code analysis
  - 6 HIGH priority items now COMPLETE (mypy fixes, unused imports, Dockerfile, health checks, E2E tests)
  - 5 MEDIUM priority items remaining (API docs, parameter validation, client consolidation)
  - 6 LOW priority items (generators, storage, lifecycle, auth)
  - 3 DEFERRED items (IPC, GPU, profiling)
  - 10 cross-project references (juniper-cascor: 5, JuniperCanopy: 5)

- **DATA-006: Dockerfile for JuniperData Service**
  - Multi-stage build (builder + runtime) using `python:3.12-slim`
  - Installs with `pip install .[api]` for minimal dependencies
  - Non-root `juniper` user (UID 1000) for security
  - Exposes port 8100 with environment variable configuration
  - `.dockerignore` to exclude tests, docs, notes, and development files

- **DATA-007: Health Check Probes for Container Orchestration**
  - `HEALTHCHECK` instruction in Dockerfile (30s interval, 10s timeout, 5s start period, 3 retries)
  - `GET /v1/health/live` - Liveness probe (returns `{"status": "alive"}`)
  - `GET /v1/health/ready` - Readiness probe (returns `{"status": "ready", "version": "..."}`)
  - Original `/v1/health` endpoint preserved for backward compatibility

- **DATA-008: End-to-End Integration Tests**
  - `juniper_data/tests/integration/test_e2e_workflow.py` with 14 comprehensive E2E tests
  - **TestE2EModernAlgorithm**: create/download/verify flow, determinism, seed variation
  - **TestE2ELegacyCascorAlgorithm**: legacy algorithm flow, legacy vs modern comparison
  - **TestE2EDataContract**: NPZ keys, feature dimensions, one-hot labels, split ratios, metadata
  - **TestE2EErrorHandling**: invalid generator, invalid params, nonexistent dataset, delete verification
  - All tests marked with `@pytest.mark.integration` and `@pytest.mark.slow`

- **DATA-009: API Versioning Strategy Documentation**
  - Created `docs/api/JUNIPER_DATA_API.md` with comprehensive API reference
  - Documents versioning policy following SemVer principles
  - Specifies backward compatibility guarantees and deprecation policy

- **DATA-010: NPZ Artifact Schema Documentation**
  - Added dedicated "NPZ Artifact Schema" section in API documentation
  - Documents all 6 required array keys with shapes and dtypes
  - Includes Python and PyTorch loading examples

- **DATA-011: Parameter Validation Parity with Consumers**
  - Added parameter aliases using Pydantic `AliasChoices` in `SpiralParams`
  - `n_points` accepted as alias for `n_points_per_spiral`
  - `noise_level` accepted as alias for `noise`
  - Added 5 new unit tests verifying alias behavior

### Changed: [0.4.0]

- **GENERATOR_REGISTRY** expanded from 2 to 8 registered generators (spiral, xor, gaussian, circles, checkerboard, csv_import, mnist, arc_agi)
- **pyproject.toml** restructured — Python 3.11-3.14 support, new dependencies (`arc-agi>=0.9.0`, `python-dotenv>=1.0.0`), updated tool configuration
- **.pre-commit-config.yaml** restructured with updated hook versions
- **.gitignore** expanded and reorganized for JuniperData structure (added `.env`, extended exclusions)
- **.flake8** extracted to standalone configuration file
- **conf/ directory** cleaned up — removed ~20 obsolete juniper-cascor-era configuration files, reorganized remaining
- **CLAUDE.md** updated with Integration Context section
  - Added integration points documentation (port, feature flag, data contract, consumers)
  - Added key documentation reference table

### Fixed: [0.4.0]

- **DATA-001: mypy Type Errors in Test Files** (20 errors → 0)
  - Added type narrowing assertions (`assert x is not None`) in test_storage.py and test_storage_workflow.py
  - Added `# type: ignore[arg-type]` with explanation for negative test in test_spiral_generator.py
  - Used `getattr()` pattern for dynamic route/middleware attribute access in test_api_app.py

- **DATA-002: flake8 Unused Imports in datasets.py**
  - Removed unused `Any` and `Dict` imports from `typing` module

- **DATA-003: flake8 Issues in generate_golden_datasets.py**
  - Added `# noqa: E402` comments for late imports after `sys.path` manipulation
  - Converted f-strings without placeholders to regular strings (5 instances)

- **CI-001: pip-audit failing on local package**
  - Fixed grep pattern in CI pipeline to handle modern pip's underscore-normalized package names (`juniper_data` vs `juniper-data`)
  - Previous pattern `grep -iv "^juniper-data=="` missed `juniper_data==` format, causing `pip-audit --strict` to fail

- **CI-002: Bandit security scan format**
  - Resolved SARIF format iteration — installed `bandit[sarif]` dependency for proper SARIF report generation
  - Added `--exit-zero` for SARIF generation with separate blocking check for medium+ severity

- **14 CodeQL code scanning alerts resolved**
  - Assert statements with side-effects (alerts #6-11) — refactored assertions
  - Empty except blocks (alerts #5, #12) — added proper exception handling
  - Unused imports (alert #3) — removed unused import
  - `return`/`yield` outside function (alert #50) — fixed scope
  - Module imported with both `import` and `from import` (alert #51) — cleaned up imports
  - Commented-out code (alerts #52, #53) — removed dead code
  - Variable defined multiple times (alert #70) — removed redundant assignment

### Technical Notes: [0.4.0]

- **SemVer impact**: MINOR - New generators, storage backends, Docker infrastructure, API endpoints, parameter aliases, client package, lifecycle management; backward compatible
- **Source analysis findings**: 0 mypy errors, 14 CodeQL alerts resolved, 16 flake8 issues (B008 intentional FastAPI patterns + minor)
- **Generators**: 8 registered in `GENERATOR_REGISTRY` (spiral, xor, gaussian, circles, checkerboard, csv_import, mnist, arc_agi)
- **Storage backends**: 7 implementations (memory, local_fs, cached, hf_store, kaggle_store, postgres_store, redis_store)
- **JuniperData test count**: 658 tests (589 unit + 69 integration), all passing
- **juniper-data-client test count**: 41 tests (standalone package, 96% coverage)
- **Total test count**: 699 tests (658 service + 41 client), all passing
- **Unit test files**: 25 test files covering all generators, storage backends, API, middleware, security, and infrastructure
- **Integration test files**: 5 test files (API, E2E, lifecycle, storage workflows, security)
- **New package**: `juniper_data_client/` - standalone pip-installable client library
- **CI/CD**: Full pipeline with pre-commit (Python 3.12-3.14), unit tests (80% coverage gate), integration tests, security scanning (Gitleaks, Bandit SARIF, pip-audit, CodeQL), build verification

---

## [0.3.0] - 2026-02-04

**Summary**: Comprehensive Test Suite and CI/CD Enhancement - Security hardening, static analysis expansion, infrastructure improvements.

### Security: [0.3.0]

- **SEC-001: Bandit Security Scanning Now Blocking**
  - Replaced `|| true` with `--exit-zero` for SARIF generation
  - Added blocking check for medium+ severity findings

- **SEC-002: pip-audit Now Strict Mode**
  - Changed from warning-only to `--strict` flag to fail on vulnerabilities

- **SEC-003: Dependabot Configuration**
  - New `.github/dependabot.yml` for automated dependency updates
  - Configured for both pip and GitHub Actions ecosystems
  - Weekly schedule with grouped updates

- **SEC-004: GitHub Actions Pinned to SHA**
  - All GitHub Actions now pinned to specific commit SHAs for supply chain security
  - Includes: checkout, setup-python, cache, upload-artifact, codecov, codeql, gitleaks

### Added: [0.3.0]

- **CodeQL Analysis Workflow** (`.github/workflows/codeql.yml`)
  - Weekly semantic code analysis for security vulnerabilities
  - Runs on push to main/develop and on PRs

- **Codecov Integration**
  - Coverage reports now uploaded to Codecov for trend tracking
  - Added `codecov-action` step in unit-tests job

- **Slow Test Job**
  - New `slow-tests` job for tests marked with `@pytest.mark.slow`
  - Runs weekly and on manual trigger

- **Pre-commit Hooks**
  - Added `pyupgrade` hook for Python syntax modernization (py311+)
  - Added `shellcheck` hook for shell script linting

### Changed: [0.3.0]

- **Static Analysis Now Covers Tests**
  - Flake8 now lints test code (with relaxed SIM117 rules)
  - MyPy now type-checks test code (with `--allow-untyped-defs`)
  - Removed E722 and F401 from global Flake8 ignores

- **Pytest Warnings Configuration**
  - Removed global `-p no:warnings` suppression
  - Added targeted `filterwarnings` for expected dependency warnings
  - Removed `--continue-on-collection-errors` flag

- **MyPy Configuration** (`pyproject.toml`)
  - Tests now included in type checking
  - Added relaxed overrides for test modules
  - Removed test exclusion pattern

### Fixed: [0.3.0]

- **TST-001: Silent ImportError Test Pass**
  - Refactored `test_main.py` to use `pytest.skip()` instead of silent `pass`

- **CFG-003: MyPy Type Errors in Production Code**
  - Added type ignore comments for numpy stubs in `core/artifacts.py`, `storage/memory.py`, `storage/local_fs.py`
  - Fixed `Optional` type annotations in `api/routes/datasets.py` and `api/app.py`

- **Unused Imports** (7 fixed)
  - `tests/fixtures/generate_golden_datasets.py`: removed `os`
  - `tests/integration/test_storage_workflow.py`: removed `Dict`
  - `tests/unit/test_api_app.py`: removed `AsyncMock`
  - `tests/unit/test_api_routes.py`: removed `Dict`, `generators`, `io`
  - `tests/unit/test_main.py`: removed `MagicMock`

### Technical Notes: [0.3.0]

- **SemVer impact**: MINOR – Significant CI/CD infrastructure changes; no API changes
- **Test count**: 207 tests (unchanged, all passing)
- **Coverage**: 100% maintained
- **Documentation**: See `notes/TEST_SUITE_CICD_ENHANCEMENT_DEVELOPMENT_PLAN.md` for full implementation details

---

## [0.2.2] - 2026-02-02

**Summary**: Fixed code coverage configuration and achieved 100% test coverage across all source files.

### Fixed: [0.2.2]

- **Code Coverage Configuration** (`pyproject.toml`, `ci.yml`)
  - Changed from path-based `source` to package-based `source_pkgs = ["juniper_data"]`
  - Simplified CI coverage flags from three path-based `--cov` flags to single `--cov=juniper_data`
  - Coverage now correctly measures at 100% (was 0% due to path mismatch)

### Added: [0.2.2]

- **Comprehensive Unit Tests**
  - `test_main.py` - Tests for `__main__.py` entry point (argument parsing, uvicorn launch)
  - `test_api_app.py` - Tests for FastAPI app factory, lifespan, exception handlers
  - `test_api_routes.py` - Tests for datasets/generators/health route edge cases
  - `test_api_settings.py` - Tests for Settings class and get_settings function
  - Added tests for `get_schema()` in spiral generator
  - Added tests for split edge case when rounding exceeds sample count
  - Added tests for LocalFS storage edge cases (JSON serializer, partial file deletion)
  - Added tests verifying abstract base class behavior

### Technical Notes: [0.2.2]

- **SemVer impact**: PATCH – Configuration fix and test additions only; no API changes
- **Test count**: 207 tests (up from 141)
- **Coverage**: 100% across all 23 source files
- **Root cause**: Nested `juniper_data/juniper_data/` structure caused path-based coverage targets to not exist
- **Documentation**: See `notes/CODE_COVERAGE_FIX.md` for detailed analysis

---

## [0.2.1] - 2026-02-01

**Summary**: CI/CD parity achieved across juniper-cascor, JuniperData, and JuniperCanopy with standardized settings.

### Changed: [0.2.1]

- **CI/CD Configuration Parity**
  - `.pre-commit-config.yaml` (v0.1.1)
    - Line length: 512 for black, isort, flake8
    - Added yamllint hook (v1.35.1, relaxed config)
    - Enabled mypy in CI (fully active)
  - `.github/workflows/ci.yml` (v0.1.1)
    - Coverage threshold: 80% (up from 50%)
    - Added build job with package verification
    - Standardized artifact paths: reports/junit/, reports/htmlcov/, reports/coverage.xml
  - `pyproject.toml` (v0.1.1)
    - Line length: 512 for black/isort
    - Coverage fail_under: 80%

### Technical Notes: [0.2.1]

- **SemVer impact**: PATCH – Configuration changes only; no API changes
- **CI Parity**: All 3 Juniper applications now use identical CI/CD settings

---

## [0.2.0] - 2026-01-31

**Summary**: Added legacy parity mode for spiral generator to achieve statistical compatibility with juniper-cascor's SpiralProblem implementation.

### Added: [0.2.0]

- **Legacy Parity Mode** (`generators/spiral/`)
  - New `algorithm` parameter: `"modern"` (default) or `"legacy_cascor"`
  - New `radius` parameter: Maximum radius/distance (default: 10.0)
  - New `origin` parameter: Center point offset as `(x, y)` tuple (default: `(0.0, 0.0)`)

- **Legacy Cascor Algorithm** (`algorithm="legacy_cascor"`)
  - Sqrt-uniform radial sampling: `sqrt(random) * radius`
  - Distance-as-angle formula: `angle = direction * (distance + offset)`
  - Uniform noise in `[0, noise)` (not zero-centered)
  - Matches statistical properties of original juniper-cascor SpiralProblem

- **New Unit Tests** (8 tests for legacy mode)
  - `test_legacy_mode_generates_correct_shapes`
  - `test_legacy_mode_deterministic_with_seed`
  - `test_legacy_mode_different_from_modern`
  - `test_legacy_mode_uniform_noise_range`
  - `test_legacy_mode_radii_distribution`
  - `test_origin_offset_works`
  - `test_radius_parameter_controls_spread`
  - `test_algorithm_param_validation`

### Technical Notes: [0.2.0]

- **SemVer impact**: MINOR – New features added; backward compatible
- **Test count**: 84 tests passing (up from 76)
- Default behavior unchanged (`algorithm="modern"`)

### Usage: [0.2.0]

```python
# Modern mode (default, same as before)
params = SpiralParams(n_spirals=2, n_points_per_spiral=100)

# Legacy Cascor mode (for parity with juniper-cascor)
params = SpiralParams(
    n_spirals=2,
    n_points_per_spiral=100,
    algorithm="legacy_cascor",
    radius=10.0,
    origin=(0.0, 0.0),
)
```

---

## [0.1.2] - 2026-01-31

**Summary**: Added Conda environment configuration for JuniperData development.

### Added: [0.1.2]

- **Conda Environment** (`conf/conda_environment.yaml`)
  - Python >=3.11 with numpy, pytest, dev tools via conda-forge
  - Editable package installation with `pip install -e .[all]`
  - Full test suite validation (76 tests passing)

### Technical Notes: [0.1.2]

- **SemVer impact**: PATCH – Environment configuration only; no API changes
- **Environment name**: JuniperData
- **Test count**: 76 tests passing in new environment

---

## [0.1.1] - 2026-01-30

**Summary**: Added comprehensive CI/CD pipeline with pre-commit hooks, GitHub Actions workflow, and security scanning. Renamed source directory from `src/` to `juniper_data/` for proper package discovery.

### Added: [0.1.1]

- **CI/CD Pipeline** (`.github/workflows/ci.yml`)
  - Pre-commit job across Python 3.11-3.14 matrix
  - Unit tests with 50% coverage gate
  - Integration tests for PRs and main/develop
  - Security scanning: Gitleaks, Bandit SARIF, pip-audit
  - Quality gate aggregator with proper failure handling
  - pip-based (no conda required)

- **Pre-commit Configuration** (`.pre-commit-config.yaml`)
  - General file checks (YAML, TOML, JSON, merge conflicts)
  - Python formatting: Black (line-length=120)
  - Import sorting: isort (black profile)
  - Linting: Flake8 with bugbear, comprehensions, simplify
  - Type checking: MyPy
  - Security: Bandit SAST scanning

- **Enhanced pyproject.toml**
  - New `test` optional dependency group
  - Bandit configuration section
  - Updated pytest paths for new structure
  - Added dev tools: flake8, bandit, pip-audit, pre-commit

### Changed: [0.1.1]

- **Directory Structure**: Renamed `src/` to `juniper_data/` for proper package discovery
- **Test paths**: Updated from `tests/` to `juniper_data/tests/`

### Technical Notes: [0.1.1]

- **SemVer impact**: PATCH – CI/CD infrastructure only; no API changes
- **Pre-commit status**: All 16 hooks pass
- **Test count**: 76 tests passing

---

## [0.1.0] - 2026-01-29

**Summary**: Initial release of JuniperData - a standalone dataset generation and management service extracted from juniper-cascor as part of the Juniper ecosystem refactoring initiative.

### Added: [0.1.0]

- **Core Generator Module** (`juniper_data/generators/spiral/`)
  - `SpiralParams` - Pydantic model with comprehensive validation
  - `SpiralGenerator` - Pure NumPy N-spiral dataset generator
  - `defaults.py` - Default constants migrated from Cascor
  - Static methods: `generate()`, `_generate_raw()`, `_create_one_hot_labels()`
  - Deterministic reproducibility via `np.random.default_rng(seed)`

- **Core Utilities** (`juniper_data/core/`)
  - `split.py` - Dataset shuffle and split utilities
    - `shuffle_data()` - Shuffle X, y together
    - `split_data()` - Partition into train/test
    - `shuffle_and_split()` - Combined high-level function
  - `dataset_id.py` - Deterministic hash-based dataset ID generation
  - `models.py` - Pydantic models for API contracts
    - `DatasetMeta` - Dataset metadata schema
    - `CreateDatasetRequest/Response` - API request/response models
    - `GeneratorInfo`, `PreviewData` - Additional schemas
  - `artifacts.py` - NPZ artifact handling and checksums

- **Storage Layer** (`juniper_data/storage/`)
  - `DatasetStore` - Abstract base class for storage backends
  - `InMemoryDatasetStore` - In-memory storage for testing
  - `LocalFSDatasetStore` - File-based storage with JSON metadata + NPZ artifacts

- **REST API** (`juniper_data/api/`)
  - FastAPI-based service on port 8100
  - **Health**: `GET /v1/health`
  - **Generators**:
    - `GET /v1/generators` - List available generators
    - `GET /v1/generators/{name}/schema` - Get parameter schema
  - **Datasets**:
    - `POST /v1/datasets` - Create/generate dataset (with caching)
    - `GET /v1/datasets` - List all datasets
    - `GET /v1/datasets/{id}` - Get dataset metadata
    - `GET /v1/datasets/{id}/artifact` - Download NPZ file
    - `GET /v1/datasets/{id}/preview` - Preview samples as JSON
    - `DELETE /v1/datasets/{id}` - Delete dataset
  - Pydantic-settings configuration with `JUNIPER_DATA_` env prefix
  - CORS middleware support

- **Test Suite** (76 tests)
  - 60 unit tests covering generators, split, dataset_id
  - 16 integration tests covering all API endpoints
  - Golden dataset fixtures for parity testing

- **Project Infrastructure**
  - `pyproject.toml` with dependencies and tool configuration
  - `AGENTS.md` with build/test commands
  - `README.md` with installation and usage guide
  - CLI entry point: `python -m juniper_data`

### Technical Notes: [0.1.0]

- **Design Principle**: Pure NumPy core (no PyTorch dependency)
- **Artifact-First API**: Returns NPZ files instead of large JSON payloads
- **Deterministic IDs**: SHA-256 hash of generator + version + params
- **Python Version**: >=3.11
- **Key Dependencies**: numpy>=1.24.0, pydantic>=2.0.0, fastapi>=0.100.0

### Migration Notes: [0.1.0]

- This release corresponds to Phases 0-2 of the juniper-cascor refactoring plan
- Cascor integration (Phase 3) completed in juniper-cascor 0.6.0
- Canopy integration (Phase 4) pending

---

## Version History

| Version | Date       | Description                                             |
| ------- | ---------- | ------------------------------------------------------- |
| 0.7.1   | 2026-06-19 | Fix: equities constituents CSV now ships in the wheel    |
| 0.7.0   | 2026-06-19 | Synthetic dt-sequence generators + scaling meta channel  |
| 0.6.0   | 2026-04-08 | Versioning, batch ops, systemd, PostgreSQL fixes        |
| 0.5.0   | 2026-03-03 | Security hardening                                      |
| 0.4.2   | 2026-02-17 | CI branch triggers, gitignore cleanup                   |
| 0.4.1   | 2026-02-17 | Bug fixes: MNIST tests, Bandit scan, arc-agi dependency |
| 0.4.0   | 2026-02-17 | Integration infrastructure & extended data sources      |
| 0.3.0   | 2026-02-04 | Test suite & CI/CD enhancement                          |
| 0.2.2   | 2026-02-02 | Code coverage configuration fix                         |
| 0.2.1   | 2026-02-01 | CI/CD parity across Juniper                             |
| 0.2.0   | 2026-01-31 | Legacy parity mode for spiral                           |
| 0.1.2   | 2026-01-31 | Conda environment setup                                 |
| 0.1.1   | 2026-01-30 | CI/CD Pipeline & Pre-commit                             |
| 0.1.0   | 2026-01-29 | Initial release (Phases 0-2)                            |

---

## Related Changes

### juniper-cascor 0.6.0 (2026-01-30)

Phase 3 Cascor integration completed:

- Added `JuniperDataClient` for API communication
- Added `SpiralDataProvider` for torch tensor conversion
- Feature flag `JUNIPER_DATA_URL` enables JuniperData mode in SpiralProblem
