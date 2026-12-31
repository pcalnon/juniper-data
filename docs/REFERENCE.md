# Juniper Data Reference

**Version:** 0.4.16
**Status:** Active
**Last Updated:** December 12, 2026
**Project:** Juniper Data - Dataset Generation Service

---

## Table of Contents

- [API Reference](#api-reference)
- [DatasetMeta n_val and Three-Partition Counts](#datasetmeta-n_val-and-three-partition-counts)
- [Configuration Reference](#configuration-reference)
- [Rate-Limit Window](#rate-limit-window)
- [Failed-Auth Throttle Retention](#failed-auth-throttle-retention)
- [Non-ASCII API Keys](#non-ascii-api-keys)
- [Storage Backend Notes](#storage-backend-notes)
- [Postgres Model-Derived Schema](#postgres-model-derived-schema)
- [Command Reference](#command-reference)
- [Test Reference](#test-reference)
- [Running Tests Locally](#running-tests-locally)
- [Code Quality Tools](#code-quality-tools)
- [Project Structure](#project-structure)
- [Dependencies](#dependencies)
- [Error Codes](#error-codes)
- [CSV Import Byte Cap](#csv-import-byte-cap)
- [Project Architecture Reference](#project-architecture-reference)
- [API Package Import Graph](#api-package-import-graph)
- [API Design Reference](#api-design-reference)
- [Empty-Train Shape Metadata](#empty-train-shape-metadata)
- [Storage Backend Reference](#storage-backend-reference)
- [External Stores: Decision-11 Contract](#external-stores-decision-11-contract)
- [CSV Import Truncation Edges](#csv-import-truncation-edges)
- [Prometheus Collector Reference](#prometheus-collector-reference)
- [Observability Reference](#observability-reference)
- [FastAPI Native Telemetry](#fastapi-native-telemetry)
- [Artifact Streaming](#artifact-streaming)
- [Docker Reference](#docker-reference)
- [Equities Symbol Cap](#equities-symbol-cap)
- [Equities Sequence: Recurrence-Ready Parameters](#equities-sequence-recurrence-ready-parameters)
- [equities_seq Feature Set](#equities_seq-feature-set)
- [equities_seq Declared Regression](#equities_seq-declared-regression)
- [Sequence Windowing](#sequence-windowing)
- [ARC-AGI Artifacts](#arc-agi-artifacts)
- [CI/CD Pipeline Reference](#cicd-pipeline-reference)
  - [TestPyPI install check](#testpypi-install-check)
  - [Image serve-and-version gate](#image-serve-and-version-gate)
    - [Publish manifest gates](#publish-manifest-gates)
  - [Consumer release notification](#consumer-release-notification)
  - [Sequence Safety (required check)](#sequence-safety-required-check)
- [Worktree Quick Reference](#worktree-quick-reference)
- [Additional Resources](#additional-resources)

---

## API Reference

Full REST API documentation is in [JUNIPER_DATA_API.md](api/JUNIPER_DATA_API.md).

### Quick Endpoint Reference

| Endpoint | Method | Description | Auth Required |
|----------|--------|-------------|---------------|
| `/v1/health` | GET | Health check | No |
| `/v1/health/live` | GET | Liveness probe | No |
| `/v1/health/ready` | GET | Readiness probe | No |
| `/v1/generators` | GET | List generators | Yes* |
| `/v1/generators/{name}/schema` | GET | Generator schema | Yes* |
| `/v1/datasets` | POST | Create dataset | Yes* |
| `/v1/datasets` | GET | List datasets | Yes* |
| `/v1/datasets/filter` | GET | Filter datasets | Yes* |
| `/v1/datasets/versions` | GET | List versions by dataset name | Yes* |
| `/v1/datasets/latest` | GET | Get latest version by name | Yes* |
| `/v1/datasets/stats` | GET | Dataset statistics | Yes* |
| `/v1/datasets/batch-create` | POST | Batch create datasets | Yes* |
| `/v1/datasets/batch-delete` | POST | Batch delete datasets | Yes* |
| `/v1/datasets/batch-tags` | PATCH | Batch tag updates | Yes* |
| `/v1/datasets/batch-export` | POST | Batch export datasets | Yes* |
| `/v1/datasets/cleanup-expired` | POST | Cleanup expired datasets | Yes* |
| `/v1/datasets/{id}` | GET | Dataset metadata | Yes* |
| `/v1/datasets/{id}` | DELETE | Delete dataset | Yes* |
| `/v1/datasets/{id}/access` | GET | Access counters (APD-DATA-032) | Yes* |
| `/v1/datasets/{id}/artifact` | GET | Download NPZ | Yes* |
| `/v1/datasets/{id}/preview` | GET | Preview JSON | Yes* |
| `/v1/datasets/{id}/tags` | PATCH | Update dataset tags | Yes* |

*Auth required only when `JUNIPER_DATA_API_KEYS` is set.

### NPZ Artifact Keys

| Key | Shape | Dtype | Description |
|-----|-------|-------|-------------|
| `X_train` | `(n_train, n_features)` | `float32` | Training features |
| `y_train` | `(n_train, n_classes)` | `float32` | Training labels (one-hot) |
| `X_test` | `(n_test, n_features)` | `float32` | Test features |
| `y_test` | `(n_test, n_classes)` | `float32` | Test labels (one-hot) |

Live generator artifacts still write those six keys. `X_val` / `y_val` are carried by the store and by `DatasetMeta` (`n_val` defaults to `0` so a legacy two-partition `.meta.json` still loads). Generators emit them as of the three-partition work. See [DatasetMeta n_val and Three-Partition Counts](#datasetmeta-n_val-and-three-partition-counts).

---

## DatasetMeta `n_val` and Three-Partition Counts

The store carries a validation partition, and generators now emit one. `n_val` remains **defaulted** to `0` so an artifact written before the change still loads; a `0` therefore means "two-partition, pre-change", not "no validation rows were asked for".

This is the storage and metadata half of the val-first sequence (juniper-data#358), after the sizing primitives already on `main` (#353) and the client `NPZ_SPLITS` work (juniper-data-client#187). Generator wiring is a later PR; the REST size-knob vocabulary is not settled — do not invent `val_ratio` on generator params.

### Why `n_val` is defaulted (R-3)

`DatasetMeta.n_val: int = 0` in `core/models.py`. Existing `.meta.json` files are loaded with `DatasetMeta(**meta_dict)` from JSON written before the third partition existed (`storage/local_fs.py`; Redis and Postgres do the same). A required field with no default would make every stored artifact unreadable. `0` is the honest count for an artifact with no validation rows — not a placeholder.

### `compute_shape_meta` counts three partitions

`core/meta.py` (called from `POST /v1/datasets` / `batch-create` for every generator):

- `n_val = len(arrays["X_val"]) if "X_val" in arrays else 0` — presence-conditional. A two-partition artifact predating the third partition reports `0` rather than failing.
- `n_samples = n_train + n_val + n_test` — not train + test. A 6 / 3 / 2 artifact reports `n_samples=11`.
- The route passes `n_val=shape_meta["n_val"]` onto the constructed `DatasetMeta`.

This landed with #358: `n_samples` is `n_train + n_val + n_test`, and `DatasetMeta.n_val` is on `main` (`juniper_data/core/models.py`).

### Classification `class_distribution` without `y_full`

`_classification_meta` still prefers `y_full` when the artifact carries it. When `y_full` is absent, the fallback must stack **every partition present** (`y_train`, optional `y_val`, `y_test`). Omitting `y_val` silently drops those rows from the distribution — and only on artifacts without `y_full`, which is the path design decision 11 makes the normal case.

The pin puts an **entire class** in `y_val`, so the buggy stack (`y_train` + `y_test` only) drops class `1` from the dict outright rather than shifting a count. A test that only changed a count would be easier to mis-read as noise.

### Postgres

`n_val` is added to `_SQL_DEFAULTS` as `"0"` because it is non-nullable *with* a default — `ADD COLUMN … NOT NULL` against a populated table fails without one. The column itself is emitted by `build_schema_sql` iterating `DatasetMeta.model_fields` (juniper-data#343). Do not add a sixth hand-written `ALTER`. `test_postgres_schema_derivation.py` already asserts against `model_fields` rather than a hardcoded field count, so the new column is covered without a new test.

### Sizing primitives already on `main` (#353)

`core/split.py` already has additive three-way sizing. Generators do **not** call these yet; they still use two-way `split_data` / `shuffle_and_split`.

| Helper | Contract |
|--------|----------|
| `partition_row_counts(n_train, val_percent=40, test_percent=30)` | Train count is honoured literally. Val and test are *additional* rows, as percentages of train. Default `n_train=1000` yields `1000 / 400 / 300`. |
| `split_three_way` / `shuffle_and_split_three_way` | Contiguous, index-disjoint cuts. Rows beyond `n_train + n_val + n_test` are left unused, not folded into a partition. |

Percentages are absolute **rows** of the realised dataset, never per-spiral / per-quadrant / per-class units. Asking a generator for N+M rows does not reproduce the first N rows it would have produced for N — the train *count* is preserved; the train *content* is not.

### What not to do

- Do not make `n_val` required. Legacy `.meta.json` cannot load.
- Do not assume `X_val` is always in the NPZ. The read is presence-conditional.
- Do not compute `n_samples` as `n_train + n_test` once `X_val` exists.
- Do not stack only train + test for `class_distribution` when `y_full` is absent.
- Do not claim generators emit `X_val` / `y_val`. They do not. Live HTTP artifacts remain two-partition; `n_val` reads `0`.
- Do not invent the public REST size-knob vocabulary. That gates the generator half.
- Do not re-document the Postgres field-list derivation (owned by #344) or the empty-train `n_features` trailing-axis contract (owned by #341).

### Pins

These live in `tests/unit/test_meta_dispatch.py`, on `main` since #358. Reverting both shape-count and classification-fallback fixes is expected to fail `test_val_partition_counted_in_shape_meta` and `test_class_distribution_without_y_full_includes_val`; the other three stay green under that mutation because they do not touch what it breaks.

| Test | Property |
|------|----------|
| `test_val_partition_absent_reports_zero` | Two-partition artifact: `n_val=0`, `n_samples=n_train+n_test` |
| `test_val_partition_counted_in_shape_meta` | `n_samples` is train + val + test (`6+3+2=11`), not train + test |
| `test_class_distribution_without_y_full_includes_val` | A class that lives only in `y_val` is counted (`{"0": 4, "1": 3}`) |
| `test_class_distribution_prefers_y_full_when_present` | `y_full` still wins when the artifact carries it |
| `test_dataset_meta_n_val_is_defaulted` | Field is not required; default is `0` |

Three-way sizing pins are already on `main` in `tests/unit/test_split.py` (`partition_row_counts`, `split_three_way`, `shuffle_and_split_three_way`).

---

## Configuration Reference

### Environment Variables

All environment variables use the `JUNIPER_DATA_` prefix and are managed by Pydantic `BaseSettings` in `juniper_data/api/settings.py`.

#### Service Settings

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `JUNIPER_DATA_HOST` | string | `127.0.0.1` | Listen address |
| `JUNIPER_DATA_PORT` | int | `8100` | Service port |
| `JUNIPER_DATA_STORAGE_PATH` | string | `./data/datasets` | Artifact storage directory |
| `JUNIPER_DATA_LOG_LEVEL` | string | `INFO` | Log level, any case: TRACE, VERBOSE, DEBUG, INFO, STATUS, AUDIT, WARNING, ERROR, CRITICAL, FATAL. An unknown name stops startup |
| `JUNIPER_DATA_LOG_FORMAT` | string | `text` | `text` or `json` |
| `JUNIPER_DATA_LOG_MODE` | string | by context | `12factor` (stdout only) or `custom` (a per-process file and the console); see [Logging](#logging) |
| `JUNIPER_DATA_LOG_DIR` | path | `$XDG_STATE_HOME/juniper/data/logs` | Custom mode's directory |
| `JUNIPER_DATA_LOG_FILE` | string | `data.{pid}.log` | Custom mode's file name; it must contain `{pid}` |
| `JUNIPER_DATA_LOG_CONSOLE` | bool | `true` | Custom mode also writes the console |

#### Security Settings

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `JUNIPER_DATA_API_KEYS` | JSON list | *(none)* | `["key1", "key2"]` -- enables API key auth |
| `JUNIPER_DATA_RATE_LIMIT_ENABLED` | bool | `true` | Enable request rate limiting |
| `JUNIPER_DATA_RATE_LIMIT_REQUESTS_PER_MINUTE` | int | `60` | Max requests **per window** per client (name is historical) |
| `JUNIPER_DATA_RATE_LIMIT_WINDOW_SECONDS` | int | `60` | Length of that window (`Settings.rate_limit_window_seconds`) |
| `JUNIPER_DATA_CORS_ORIGINS` | JSON list | `["*"]` | Allowed CORS origins |

#### Observability Settings

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `JUNIPER_DATA_METRICS_ENABLED` | bool | `false` | Enable Prometheus metrics endpoint |
| `JUNIPER_DATA_SENTRY_DSN` | string | *(none)* | Sentry DSN for error tracking |

#### CSV / JSON import (`csv_import`)

On-disk sources, not the HTTP body. `file_path` is resolved inside `JUNIPER_DATA_IMPORT_DIR`. The 10 MB `RequestBodyLimitMiddleware` cap is a separate limit on the JSON request. See [CSV Import Byte Cap](#csv-import-byte-cap).

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `JUNIPER_DATA_IMPORT_DIR` | string | `/data/imports` | Root directory for `csv_import` files. Paths that resolve outside it are refused (path traversal). |
| `JUNIPER_DATA_CSV_IMPORT_MAX_BYTES` | int | `134217728` (128 MiB) | Deployment **ceiling**. Effective cap is `min(request, this)`. Must be `> 0` (`gt=0`): Python `read(n)` with `n < 0` means "read everything". |
| `JUNIPER_DATA_CSV_IMPORT_ALLOW_TRUNCATION` | bool | `false` | Deployment-wide opt-in to a partial import when the source exceeds the cap. The request `allow_truncation` flag is a **tri-state** and wins when it is not null: this value applies only when the request omits the field or sends `null`. A request **can** opt *out* of a deployment-wide opt-in by sending `false` (APD-DATA-052). |

#### Integration Variables (Used by Consumers)

| Variable | Used By | Default | Description |
|----------|---------|---------|-------------|
| `JUNIPER_DATA_URL` | juniper-cascor, juniper-canopy | `http://localhost:8100` | URL for this service |
| `JUNIPER_DATA_API_KEY` | juniper-cascor | *(none)* | API key for authentication |

### pyproject.toml Tool Configuration

#### Ruff (Linter + Formatter)

```toml
[tool.ruff]
line-length = 120
target-version = "py311"

[tool.ruff.lint]
select = ["E", "W", "F", "B", "C4", "I", "UP", "SIM", "T20"]
```

| Rule Set | Purpose |
|----------|---------|
| `E`, `W` | pycodestyle errors and warnings |
| `F` | pyflakes |
| `B` | flake8-bugbear |
| `C4` | flake8-comprehensions |
| `I` | isort (import sorting) |
| `UP` | pyupgrade |
| `SIM` | flake8-simplify |
| `T20` | flake8-print (catches print statements) |

#### Pytest

```toml
[tool.pytest.ini_options]
testpaths = ["juniper_data/tests"]
pythonpath = ["."]
addopts = ["-ra", "-q", "--strict-markers", "--strict-config", "--tb=short", "--benchmark-disable"]
timeout = 60
timeout_method = "signal"
```

#### Coverage

```toml
[tool.coverage.run]
source_pkgs = ["juniper_data"]
branch = true

[tool.coverage.report]
fail_under = 80
show_missing = true
```

#### mypy

```toml
[tool.mypy]
python_version = "3.14"
warn_return_any = false
warn_unused_configs = true
ignore_missing_imports = true
```

#### Bandit

```toml
[tool.bandit]
exclude_dirs = ["tests", "reports", "logs", "htmlcov", "data"]
skips = ["B101", "B311"]
```

- `B101`: Skip assert checks (used extensively in tests)
- `B311`: Skip random usage warnings (used for data generation)

---

## Rate-Limit Window

`RateLimiter` is a fixed-window, in-memory, single-process quota. It has always taken three constructor knobs — `enabled`, `requests_per_minute` (the count), and `window_seconds` (the duration) — and uses the window in three places: `self._window`, the `TTLCache` TTL, and the `window` property.

Until APD-DATA-033 / #297, `create_app` passed only the first two, so the window was pinned to `DEFAULT_RATE_LIMIT_WINDOW_SECONDS` (60). That constant was never unwired; the gap was the missing operator-facing setting.

`Settings.rate_limit_window_seconds` is now overridable as `JUNIPER_DATA_RATE_LIMIT_WINDOW_SECONDS`. The setting default is the same object as the `RateLimiter` constructor default, not a second literal.

### What the names actually mean

`rate_limit_requests_per_minute` is the **count per window**, not "per 60 seconds" when the window is not 60. Setting `JUNIPER_DATA_RATE_LIMIT_WINDOW_SECONDS=300` and leaving the count at 60 allows 60 requests every five minutes, not 60/min.

There is no `Field(gt=0)` on the window (unlike `csv_import_max_bytes`). Keep it a positive integer. `0` makes `now - window_start >= self._window` true on every check, so the window never holds.

### How a request is counted

1. Exempt paths (`EXEMPT_PATHS`: `/v1/health`, `/v1/health/live`, `/v1/health/ready`, `/metrics`, `/metrics/`) skip **both** this limiter and the failed-auth throttle. `/docs` / `/redoc` are not mounted when keys are configured; `/openapi.json` is mounted and authenticated like any other route (APD-DATA-024) — it consumes quota.
2. Key: `key:{api_key}` when a key authenticated the request, else `ip:{client_ip}`.
3. First hit in a window: count 1, remaining `limit - 1`, reset `window` seconds.
4. Over the count: HTTP **429** with `X-RateLimit-Limit`, `X-RateLimit-Remaining: 0`, `X-RateLimit-Reset`, and `Retry-After`. Allowed responses get the same three `X-RateLimit-*` headers. After the first hit, `X-RateLimit-Reset` and `Retry-After` are the seconds left in the window, rounded **up** and never below 1 (`RateLimiter._seconds_until_reset`, `max(1, math.ceil(window - elapsed))`): 9.4 s left is `10`, and the last fraction of a second is `1`. They used to truncate (`int(...)`), so the 429 in a window's last second said `Retry-After: 0`, which tells a client to retry at once into the same rejection.
5. Cache: `TTLCache(maxsize=10_000, ttl=window_seconds)`. A one-shot warning fires at 80% occupancy.

Default `rate_limit_enabled` is **true** (`_JUNIPER_DATA_API_RATELIMIT_ENABLED`). Disable with `JUNIPER_DATA_RATE_LIMIT_ENABLED=false`.

### Not this knob

`FailedAuthThrottle` is a separate pre-auth, IP-keyed budget (10 failures / 60 s). It is not wired to `Settings.rate_limit_window_seconds`. It only consumes budget on a **failed** credential. A 429 from the identity-keyed limiter is not recorded as an auth failure. A non-ASCII `X-API-Key` is one of those failures: it is a 401, and it consumes this budget. Retention, the 10,000-row cap, and what a rolled-over window does to the next failure are [Failed-Auth Throttle Retention](#failed-auth-throttle-retention). The 401 itself is [Non-ASCII API Keys](#non-ascii-api-keys).

### Operator usage

```bash
# Default: 60 requests per 60-second window, enabled.
export JUNIPER_DATA_RATE_LIMIT_ENABLED=true
export JUNIPER_DATA_RATE_LIMIT_REQUESTS_PER_MINUTE=60
export JUNIPER_DATA_RATE_LIMIT_WINDOW_SECONDS=60

# Stricter: 7 requests per 5-minute window (the pin in test_configured_window_reaches_the_live_rate_limiter).
export JUNIPER_DATA_RATE_LIMIT_REQUESTS_PER_MINUTE=7
export JUNIPER_DATA_RATE_LIMIT_WINDOW_SECONDS=300
```

In-process only. Multiple uvicorn workers do not share counters. Restarting the process resets every bucket.

### What not to do

- Do not treat `REQUESTS_PER_MINUTE` as a true per-minute rate when the window is not 60 s.
- Do not expect `JUNIPER_DATA_RATE_LIMIT_WINDOW_SECONDS` to change the failed-auth throttle.
- Do not set the window to `0` or a negative value — there is no settings-layer reject.
- Do not assume a second replica sees the first replica's counts.

### Pins (on `main`)

| Test | File | Guards |
|------|------|--------|
| `test_window_default_matches_the_limiter_constructor_default` | `tests/unit/test_api_settings.py` | Setting default is `DEFAULT_RATE_LIMIT_WINDOW_SECONDS`, not a second literal |
| `test_window_is_settable_from_the_environment` | same | `JUNIPER_DATA_RATE_LIMIT_WINDOW_SECONDS=300` parses |
| `test_configured_window_reaches_the_live_rate_limiter` | same | `create_app` passes the window onto the live `RateLimiter` (count 7, window 300) |
| `test_window_property_returns_configured_seconds` | `tests/unit/test_security.py` | Constructor window is readable |
| `test_check_resets_after_window_expiry` | same | Count resets once `now - window_start >= window` |
| `test_call_raises_429_when_over_limit` | same | Over-limit path is 429 |
| `TestRateLimiterResetRoundsUp`, `TestRateLimiterHeaders` | `tests/unit/test_retry_after_rounds_up.py` | With a frozen clock: a sub-second remainder is `1`, not `0`; 9.6 s and 9.4 s left are `10`; 6.0 s stays `6`; the allowed path rounds the same way; the 429's `Retry-After` and `X-RateLimit-Reset` carry the rounded value |

---

## Failed-Auth Throttle Retention

`FailedAuthThrottle` (`juniper_data/api/security.py`) is the pre-auth budget under [Rate-Limit Window](#rate-limit-window). It is a fixed window, in one process, under one lock. `create_app` installs the default: 10 failures / 60 seconds, keyed by client IP (`DEFAULT_FAILED_AUTH_MAX_FAILURES`, `DEFAULT_FAILED_AUTH_WINDOW_SECONDS`). `build_failed_auth_throttle` reads no `JUNIPER_DATA_*` setting. Each process keeps its own table, so the budget multiplies by the replica count. Restarting the process clears it.

`check()` does not consume budget and does not insert a row. An address with no row reads as not blocked. `record_failure` is what stores a failure. `SecurityMiddleware` calls it only for a 401. `reset()` clears the table; production does not call it. An instance built with `enabled=False` neither blocks nor records. Production does not pass that flag.

### When a window ends

`check()` treats the window as closed when `now - window_start >= window_seconds`. It returns not blocked and leaves the stored count in place. The next `record_failure` for that address writes count **1** and a new `window_start`. A time still inside the window, including half a second before the boundary, stays blocked. `Retry-After` is `max(1, math.ceil(window_seconds - elapsed))`: rounded up, with a floor of 1. A fraction of a second left is 1 second, and 9.4 seconds left is 10. At exactly 60 seconds the check is not blocked, and the old count stays in the table until that next failure replaces it or cleanup removes the row (below).

A constructor `window_seconds` of `0` makes every check and every record a new window. It cannot show a rollover that kept the old count.

### What cleanup keeps

Cleanup runs from `record_failure`, every `_CLEANUP_INTERVAL` recorded failures (100), and never from `check()`. The cutoff is `now - 2 * window_seconds`. A row is deleted only when its `window_start` is strictly older than that cutoff (`window_start < now - 2 * window_seconds`).

| Age of `window_start` | `check()` | Cleanup |
|-----------------------|-----------|---------|
| Younger than one window | Blocked once the count has reached 10 | Kept |
| From one window old through exactly two windows | Not blocked. The stored count is ignored | Kept (the grace row) |
| Strictly older than two windows | Not blocked | Deleted |

Deleting at one window would drop the grace row. Deleting every row older than `now` would drop a counter `check()` still has to honour.

### The 10,000-row cap

`_MAX_ENTRIES` is 10,000. The trim runs only on that 100-failure cadence, after the expiry prune. Between cleanups the table can grow past 10,000. When a cleanup finds more than 10,000 rows, it deletes the oldest by `window_start` until 10,000 remain. The failure being recorded is stored after that trim. Recording an address that is not already among those rows inserts it, so the length is 10,001. The rows left are those whose windows started most recently, which is not the same as those that failed most recently: a row's `window_start` is the first failure of its window, and later failures in that window do not move it. An address whose row was dropped is gone: its next failure starts at 1, and a `check()` of that address does not recreate the row.

A rotating-IP flood can therefore evict a source that was over its budget. The cap stops an attacker-supplied address from growing the dict without bound. It does not keep a blocked address blocked for the rest of its window once the row has been dropped.

### What not to do

- Do not expect `JUNIPER_DATA_RATE_LIMIT_WINDOW_SECONDS` to move this window.
- Do not read a 429 from the identity-keyed limiter as a failed login. It is not recorded here.
- Do not treat the 10,000-row cap as "the oldest attackers stay blocked". Past the cap, the oldest rows are the ones removed.
- Do not assume a second replica, or a restarted process, still has the first process's failures.

### Pins (on `main`)

| Test | File | Guards |
|------|------|--------|
| `test_check_never_allocates_an_entry` | `tests/unit/test_middleware.py` | A thousand distinct `check()` calls insert nothing; `record_failure` still records |
| `test_check_does_not_consume_budget` | same | Repeated `check()` does not block; one recorded failure does, with `Retry-After` at least 1 |
| `test_prunes_expired_entries` | same | After `_CLEANUP_INTERVAL + 10` records at `window_seconds=0` the table length is at most `_MAX_ENTRIES`. 110 rows never reach the 10,000 cap, so this does not run the trim |
| `test_a_rolled_over_window_records_the_next_failure_as_one` | same | Half a second left still reports `Retry-After` 1; at exactly the window the check is not blocked and the old count stays; the next failure records 1 |
| `test_cleanup_keeps_a_failure_until_two_windows_have_passed` | same | Cleanup keeps a live row and the grace row and deletes one older than two windows; `check()` ignores the grace row's count and deletes nothing |
| `test_the_entry_cap_drops_the_oldest_recorded_failures` | same | With `_MAX_ENTRIES` patched to 3, cleanup keeps the three newest rows by `window_start` and the new failure makes four; an evicted address is not blocked, and checking it does not insert it |

---

## Non-ASCII API Keys

`APIKeyAuth.validate` compares the presented `X-API-Key` with each configured key using `hmac.compare_digest` on UTF-8 bytes, encoded with the `surrogatepass` error handler (#440). Starlette decodes header bytes as latin-1, so a header with any byte above `0x7F` (including a key whose bytes are `b"\xa0"`) is a non-ASCII string. Against ASCII configured keys it is a mismatch: the method returns `False`. It does not raise.

The fix is on `main` after v0.16.0. The 0.16.0 wheel and image still compare `str`, so there a non-ASCII key is the 500 described below.

### Why bytes, and why `surrogatepass`

`hmac.compare_digest` raises `TypeError` when either argument is a `str` that holds a non-ASCII character. Before the byte compare, that exception left `SecurityMiddleware`. The client received **500**. `FailedAuthThrottle.record_failure` never ran, because the middleware records a failure only for an `HTTPException` whose status is 401. With `JUNIPER_DATA_SENTRY_DSN` set, the unhandled error was an event whose stack frame included `candidate`, a configured key: `configure_sentry` does not pass `include_local_variables`, and the SDK default sends locals.

`surrogatepass` is the built-in UTF-8 handler that is both total and injective:

- A lone surrogate (for example `\ud800` from a JSON-decoded `JUNIPER_DATA_API_KEYS` value) encodes. `strict` and `surrogateescape` both raise on it.
- `surrogateescape` maps `\xe9` and `\udcc3\udca9` to the same bytes, so two unequal strings would compare equal. `surrogatepass` does not.

The compare accepts a presented key exactly when the two strings are equal. A prefix of a configured key does not match. The loop calls `compare_digest` for every configured key.

### What the caller sees

`create_app` installs `SecurityMiddleware` without a custom throttle, so the default `FailedAuthThrottle` is on: 10 failures / 60 seconds, keyed by client IP (`DEFAULT_FAILED_AUTH_MAX_FAILURES`, `DEFAULT_FAILED_AUTH_WINDOW_SECONDS`). `build_failed_auth_throttle` reads no `JUNIPER_DATA_*` setting. There is no operator knob for this budget.

1. Exempt paths skip the throttle and authentication: `/v1/health`, `/v1/health/live`, `/v1/health/ready`, `/metrics`, `/metrics/`.
2. The throttle is checked first. An IP already at 10 failures in the open window receives **429** with `Retry-After` and does not reach the comparison. `Retry-After` is the rest of the window in seconds, rounded up (9.4 s left is `10`) and never below 1; `TestFailedAuthThrottleRoundsUp` in `tests/unit/test_retry_after_rounds_up.py` pins it. It used to truncate, so 9.4 s left said 9 and a client obeying it retried while the window was still closed.
3. A missing key is **401** `{"detail": "Missing API key. Provide X-API-Key header."}`.
4. Any other mismatch, including a non-ASCII header, is **401** `{"detail": "Invalid API key."}`.
5. `SecurityMiddleware` catches that `HTTPException`. Status 401 calls `record_failure`. The eleventh failure inside the window is the 429 in step 2.
6. A key that matches is not recorded.

```bash
# Auth on. One non-ASCII byte is a 401. The eleventh such request from the same IP is a 429.
curl -s -D - -o /dev/null \
  --header $'X-API-Key: \xa0' \
  http://127.0.0.1:8100/v1/generators
```

### Sentry

`lifespan` calls `configure_sentry` from `juniper-observability` 0.4.0 (the pin in `requirements.lock`). That `sentry_sdk.init` sets `send_default_pii` from `JUNIPER_DATA_SENTRY_SEND_PII` (default `false`) and `before_send` to `_strip_sensitive_headers`. The hook rewrites the request headers `X-API-Key`, `Authorization`, and `Cookie` to `[Filtered]`. It leaves other headers, and it does not delete stack-frame locals. The init call does not pass `include_local_variables`.

The non-ASCII path stays out of that event because `validate` returns `False` and `APIKeyAuth.__call__` raises a handled 401. The configured key is not placed on an error frame.

### What not to do

- Do not pass the header to `hmac.compare_digest` as `str`. A non-ASCII value raises `TypeError` again: the client sees 500, the throttle does not count it, and a Sentry event can contain `candidate`.
- Do not encode with `surrogateescape`. Unequal strings can compare equal (`\xe9` and `\udcc3\udca9`).
- Do not treat a non-ASCII 401 as a server fault. It is a failed credential, and it counts toward the 10-failure / 60-second IP budget.
- Do not expect `JUNIPER_DATA_RATE_LIMIT_WINDOW_SECONDS` to move that budget.

### Pins (on `main`)

| Test | File | Guards |
|------|------|--------|
| `test_non_ascii_presented_key_is_a_mismatch_not_an_exception` | `tests/unit/test_security.py` | `\xa0`, `\x85`, `\xff`, and mixed values return `False` |
| `test_validate_matches_exactly_when_the_strings_are_equal` | same | Match iff the strings are equal, including a lone surrogate and the `surrogateescape` collision pair |
| `test_call_raises_401_on_a_non_ascii_header` | same | A real `Request` (latin-1 header decode) raises 401 `Invalid API key` |
| `test_http_request_is_401_not_500` | same (`TestNonAsciiApiKeyThroughTheApp`) | `create_app` returns 401 for the raw header bytes |
| `test_failed_attempts_reach_the_throttle` | same | Ten `\xa0` attempts are 401; the eleventh is 429 |
| `test_before_send_redacts_sensitive_headers` | `tests/unit/test_phase1d_security.py` | `X-API-Key`, `Authorization`, and `Cookie` become `[Filtered]` |
| `test_configure_sentry_passes_send_pii_and_before_send` | same | Default init sets `send_default_pii=False` and `before_send=_strip_sensitive_headers` |

---

## Storage Backend Notes

### `PostgresDatasetStore` Write Consistency Model

`PostgresDatasetStore` stores metadata in PostgreSQL (`datasets` table) and artifacts as NPZ files on disk (`{artifact_path}/{dataset_id}.npz`).

When saving, it uses a staged write path to keep metadata and artifacts aligned:

1. Write NPZ bytes to a temp file: `{dataset_id}.npz.tmp`.
2. Start DB transaction and acquire advisory lock on `dataset_id`.
3. Resolve versioning metadata:
   - If `dataset_id` already exists, preserve stored `dataset_name` and `dataset_version`.
   - Else, if `dataset_name` is set, acquire advisory lock on `dataset_name` and assign `MAX(dataset_version) + 1`.
4. Upsert metadata row.
5. Atomically replace temp artifact with final `.npz`.
6. Commit transaction.

If artifact finalization fails, the transaction is rolled back and the temp file is removed. This prevents metadata-only commits (metadata/artifact split-brain).

### PostgreSQL Versioning Rules

| Scenario | Behavior |
|----------|----------|
| New persisted dataset with `dataset_name` | Allocates next integer version for that name in DB |
| Existing `dataset_id` upsert | Keeps canonical stored `dataset_name` + `dataset_version` |
| Request without `dataset_name` | Leaves `dataset_version` as `NULL` |
| Non-persisted named create (`persist=false`) | API previews next version but does not reserve or store it |

### Operational Constraints

- `artifact_path` must be writable by the service process.
- Temp and final artifact files must be on the same filesystem for atomic rename semantics.
- Install PostgreSQL backend dependency: `pip install psycopg2-binary`.
- The `datasets` table schema is derived from `DatasetMeta` — see [Postgres Model-Derived Schema](#postgres-model-derived-schema). Do not hand-maintain a column list.

---

## Postgres Model-Derived Schema

`PostgresDatasetStore` (`juniper_data/storage/postgres_store.py`) used to carry **five** hand-maintained copies of `DatasetMeta`'s field list: the DDL, `_meta_to_row`, `_row_to_meta`, the upsert, and the update. Each was transcribed independently, and every one had drifted (#320). #343 derives all five from `DatasetMeta.model_fields`.

`create_app` still constructs `LocalFSDatasetStore`. This store is opt-in via `get_postgres_store()` and is **not** on the serving path — the defects below were latent.

### Single source of truth

| Builder / mapper | What it emits |
|------------------|---------------|
| `build_schema_sql` | `CREATE TABLE IF NOT EXISTS` plus `ALTER TABLE ... ADD COLUMN IF NOT EXISTS` for every model field |
| `build_upsert_sql` | `INSERT ... ON CONFLICT DO UPDATE` naming every column |
| `build_update_sql` | `UPDATE ... WHERE dataset_id = ...` for every mutable column |
| `_meta_to_row` / `_row_to_meta` | write / read of every field |

Adding a field to `DatasetMeta` adds its column, INSERT, UPDATE, and read without a second edit. Do not re-introduce a hand-written column list. Deriving the mappers alone is not enough — the INSERT and UPDATE enumerate their own columns. Coverage assertions in `test_postgres_schema_derivation.py` are written against `DatasetMeta.model_fields`, not a hardcoded field count.

### Nullability and the fields that used to vanish

A column is nullable exactly when the model annotation admits `None`. Before #343:

- `n_classes` and `class_distribution` were `NOT NULL` after WS-1 / #168 made both optional. The first **regression** dataset written would have failed the INSERT.
- Seven fields were dropped on every round trip: `task_type`, `sequence`, `lookback`, `time_unit`, `dt_scaling`, `target_scaling`, `truncation`. Sequence and scaling metadata silently reset to defaults.
- `_row_to_meta` raised `TypeError` on a NULL `class_distribution` (`json.loads(None)`).

JSONB columns: `params`, `class_distribution`, `dt_scaling`, `target_scaling`, `truncation`. TEXT[]: `artifact_formats`, `tags`.

### Migration and code-ahead-of-schema

`SCHEMA_SQL` runs on every init when `auto_create_schema=True` (the default). Every non-PK column is emitted as `ADD COLUMN IF NOT EXISTS`, so a second boot does not error. A `NOT NULL` added column always carries a `DEFAULT` (`task_type`, `sequence`, `access_count`, `artifact_formats`, `tags`) — `ADD COLUMN ... NOT NULL` without one fails against a populated table.

`_row_to_meta` omits a column that is absent or NULL where the model does not admit `None`, so the model's default applies (`task_type="classification"`, `sequence=False`). That is what makes a code-ahead-of-schema deploy survivable in either direction.

`_meta_to_row` keeps Python `None` as SQL NULL. `json.dumps(None)` would store the string `"null"`.

An upsert does **not** overwrite `created_at` (or the PK). A re-save is not a re-creation.

### Identifier safety

The builders interpolate a table name (default `datasets`). Values cannot be parameterised into an identifier position, so `_safe_identifier` admits only `[A-Za-z_][A-Za-z0-9_]*` — no quote, semicolon, comment marker, or whitespace. A hostile name raises `ValueError`. Column names come from `model_fields` and are never request-derived; all values stay driver-bound through `%(name)s`.

### What not to do

- Do not hand-maintain a column list in the DDL, mappers, INSERT, or UPDATE.
- Do not put a `# nosec` comment on the `return f"""` line. That is inside the string and prepends the comment to every generated statement. Bind the string first; annotate the closing line.
- Do not emit `ADD COLUMN ... NOT NULL` without a `DEFAULT`.
- Do not `json.dumps(None)` for a JSONB field.

### Pins

These live in `juniper_data/tests/unit/test_postgres_schema_derivation.py`, on `main` since #343. The mappers are pure functions — the file needs no database.

| Test | Property |
|------|----------|
| `test_every_model_field_has_a_column` / `test_upsert_names_every_column` / `test_update_names_every_mutable_column` | every `DatasetMeta` field is in the DDL, INSERT, and UPDATE |
| `test_n_classes_and_class_distribution_are_nullable` | regression INSERT is not rejected |
| `test_meta_survives_a_round_trip` | `_row_to_meta(_meta_to_row(m)) == m` for classification and regression/sequence |
| `test_a_row_from_an_older_table_still_loads` | missing columns fall back to the model default |
| `test_a_not_null_added_column_always_carries_a_default` | migration-safe ALTER |
| `test_a_hostile_table_name_is_refused` | `_safe_identifier` rejects injection-shaped names |
| `test_no_python_comment_leaks_into_generated_sql` | `# nosec` cannot leak into SQL |

---

## Command Reference

### Service Commands

```bash
# Start development server (with auto-reload)
python -m juniper_data --reload

# Start production server
uvicorn --factory juniper_data.api.app:get_app --host 0.0.0.0 --port 8100

# Start with custom options
python -m juniper_data --host 0.0.0.0 --port 8101 --log-level DEBUG --storage-path ./tmp/datasets
```

### Test Commands

```bash
# CI's test jobs, as CI runs them, coverage gates included (see Running Tests Locally)
python3 util/run_tests.py

# Run all tests
pytest

# Run with verbose output
pytest -v

# Run specific test directory
pytest juniper_data/tests/unit/
pytest juniper_data/tests/integration/
pytest juniper_data/tests/performance/

# Run specific test file
pytest juniper_data/tests/unit/test_spiral_generator.py -v

# Run by marker
pytest -m unit
pytest -m integration
pytest -m performance
pytest -m spiral
pytest -m api
pytest -m generators
pytest -m storage

# Run with coverage
pytest juniper_data/tests/ --cov=juniper_data --cov-report=html --cov-report=term-missing --cov-fail-under=80

# Run performance benchmarks
pytest -m performance --benchmark-enable
```

### Code Quality Commands

```bash
# Lint
ruff check juniper_data

# Lint with auto-fix
ruff check --fix juniper_data

# Format check
ruff format --check juniper_data

# Format (apply)
ruff format juniper_data

# Type checking
mypy juniper_data --ignore-missing-imports

# Security scanning (SAST)
bandit -r juniper_data

# Dependency vulnerability scanning
pip-audit

# Pre-commit hooks (run all)
pre-commit run --all-files
```

### Dependency Management

```bash
# Install development
pip install -e ".[dev]"

# Install with API support
pip install -e ".[api]"

# Install everything
pip install -e ".[all]"

# Regenerate lockfile for Docker (same extras and --upgrade as lockfile-update.yml)
uv pip compile pyproject.toml --extra api --extra observability --extra mnist --extra equities --upgrade -o requirements.lock
```

---

## Test Reference

### Test Markers

| Marker | Description | Example |
|--------|-------------|---------|
| `@pytest.mark.unit` | Fast, isolated unit tests | `pytest -m unit` |
| `@pytest.mark.integration` | Full workflow tests with real storage | `pytest -m integration` |
| `@pytest.mark.performance` | Benchmark tests | `pytest -m performance` |
| `@pytest.mark.slow` | Tests > 1 second | `pytest -m slow` |
| `@pytest.mark.spiral` | Spiral generator tests | `pytest -m spiral` |
| `@pytest.mark.api` | API endpoint tests | `pytest -m api` |
| `@pytest.mark.generators` | All generator tests | `pytest -m generators` |
| `@pytest.mark.storage` | Storage backend tests | `pytest -m storage` |

### Test File Map

| Directory | Files | Focus |
|-----------|-------|-------|
| `tests/unit/` | 29 files (~7,000 lines) | Individual component tests |
| `tests/integration/` | 5 files | Full workflow tests |
| `tests/performance/` | 2 files | Benchmark tests |
| `tests/fixtures/` | 1 file | Golden dataset generation |

### Key Test Files

| File | Tests | Description |
|------|-------|-------------|
| `test_spiral_generator.py` | ~40 | Spiral generation, parameters, edge cases |
| `test_storage.py` | ~50 | Storage backend operations |
| `test_api.py` | ~30 | API endpoint integration |
| `test_security.py` | ~20 | Auth, rate limiting, CORS |
| `test_security_boundaries.py` | ~25 | Security boundary tests |
| `test_e2e_workflow.py` | ~15 | End-to-end dataset lifecycle |

### Coverage Configuration

- **Threshold:** 80% fail-under
- **Branch coverage:** Enabled
- **Source:** `juniper_data` package (tests excluded)
- **Report formats:** Terminal (term-missing) + HTML

---

## Running Tests Locally

`util/run_tests.py` runs any subset of this repo's tests with the commands CI runs. It reads them from the workflows on every run, so it cannot drift from CI. It installs nothing: install the `[test]` extra (`pip install -e ".[test]"`, or `".[all]"`, which CI installs and which pulls `[test]`) into the environment you run it with. The extra carries `juniper-ci-tools>=0.10.1,<0.12.0`, which is both the runner's engine and the per-file gate; without an engine in that range the script prints the `pip install` that adds one and exits `3`. 0.10.0 is refused too: it cannot read `slow-tests`' exit-code capture.

```bash
python3 util/run_tests.py                       # what a pull request gates on: unit-tests and integration-tests
python3 util/run_tests.py unit                  # the unit tests, then the coverage floor and the per-file gate
python3 util/run_tests.py split -- -x -vv       # juniper_data/tests/unit/test_split.py alone (gates off); after -- goes to pytest
python3 util/run_tests.py --changed             # the lanes and test files the branch touches (vs origin/main)
python3 util/run_tests.py --failed              # the failures of the last run, again
python3 util/run_tests.py --help                # every selector, option and exit code
```

**Lanes.** Each lane is a workflow job that runs pytest, named by its job id:

| Selector | What it runs |
|---|---|
| `unit-tests` (`unit`) | `ci.yml`'s unit tests: `pytest -m "unit and not slow" juniper_data/tests/unit` with coverage, then `coverage report --fail-under=${COVERAGE_FAIL_UNDER}` (80, from the workflow's `env:`) and `juniper-coverage-gap-map --enforce`. `juniper_data/tests/unit` names it too |
| `integration-tests` (`integration`) | `ci.yml`'s `pytest -m "integration and not slow" juniper_data/tests/integration`. `juniper_data/tests/integration` names it too |
| `security` | optional: the `Security Scans` job's test step, `juniper_data/tests/unit/test_gitleaks_config.py` with `GITLEAKS_PARITY_REQUIRED=1`, which makes its skip a failure. Needs the gitleaks binary on `PATH`, or named by `GITLEAKS_BIN`. The job's Gitleaks scan, Bandit and pip-audit are left out: they run no test |
| `slow-tests` (`slow`) | optional: `ci.yml`'s `Slow Tests`, `pytest -m slow`. CI runs it only on its schedule and by hand (the job's `if:`), so the runner leaves it out of `all` by itself. Exit 5 (no test selected) fails it, as in CI. Its MNIST test downloads from the Hugging Face Hub |
| `slow-or-integration-tests` (`slow-or-integration`) | optional: `scheduled-tests.yml`'s nightly `-m "slow or integration or performance"` run, which CI never runs on a pull request |
| `all` (the default) | `unit-tests` and `integration-tests`: every lane a pull request gates on that the `[test]` extra can run |
| `optional` | `security`, `slow-tests` and `slow-or-integration-tests`; each runs only when named |
| `unittest` | every suite a workflow runs with `python3 -m unittest`: none today, as every test here is pytest's |

A test file under `juniper_data/tests/unit` or `juniper_data/tests/integration` can be named by path, file name or stem (`juniper_data/tests/unit/test_split.py`, `test_split.py`, `test_split`, `split`), by a glob (`'*equities*'`), or narrowed to a class or test (`juniper_data/tests/unit/test_split.py::TestSplitData`, or `juniper_data.tests.unit.test_split.TestSplitData`). The lane that runs its directory then runs pytest on it alone, with the coverage gates off. A file under `juniper_data/tests/performance` cannot be named: no lane runs that directory, and `slow-or-integration-tests` reaches its benchmarks by their `performance` marker.

**How a lane is read.** A job's steps that run pytest, `coverage report` or a command given `--coverage-json` are its commands. `--list` names every other step as left out, and a left-out step that runs a test is refused instead, so no test is dropped unseen. The runner expands `${{ env.NAME }}`, `$NAME` and `${NAME}` from the workflow's, the job's and the step's `env:` blocks, runs each step with those variables set, and reads both rc-capture idioms: `set +e`, the command, `rc=$?`, `if [ "$rc" = "5" ]; then exit 0; fi`, `exit "$rc"` (exit 5 passes), and `slow-tests`' `rc=0`, the command `|| rc=$?`, an `if` block that only reports, `exit "${rc}"` (the command's own exit code stands). A command it still cannot run without a shell is a usage error that names the step: teach the runner that shape in the same change.

**How it runs.** Every selected job runs (CI stops at the first failure), each step in its own process group with stdin from /dev/null, `-j auto` jobs at a time. A job that fails alongside others is re-run alone, and passes as `RERUN-PASS` if it then passes. Each child gets `PYTHONPATH` set to this checkout, so a lane tests this checkout's code: the preflight refuses a lane whose package would import from somewhere else, and names any missing requirement with the `pip install` that adds it (the lane still runs). `TMPDIR` is never the system temp directory, `DISPLAY` and `WAYLAND_DISPLAY` are removed, and the D-Bus session address points nowhere. The coverage data, every `--cov-report` file and the `--junitxml` report go to the run directory, never into the checkout's `reports/`, where CI writes them.

| Option | Effect |
|---|---|
| `-k EXPR` | only tests whose name matches (pytest `-k` / unittest `-k`; repeatable). Turns the coverage gates off |
| `--changed`, `--base REF` | add what the branch touches, against the merge base with `--base` (default `origin/main`): each gating lane whose workflow, installed package, `pyproject.toml` or test directory a changed file is in, else the test files that name a changed file |
| `--failed`, `--lf` | add the jobs that failed or timed out in the last recorded run of this checkout |
| `-l`, `--list` | list what the selectors select, the steps left out and why a lane is optional, and exit |
| `-j N`, `--jobs N` | jobs at once (`auto`: half the CPUs, at most 8). `-j 1` runs them in order |
| `-x`, `--fail-fast` | start nothing new after the first failure |
| `--timeout SECONDS` | per step (default 900; `0`: none); the step's process group is killed when it expires |
| `--no-rerun` | do not re-run a failed job alone |
| `--no-coverage` | run pytest without coverage and skip the coverage gates |
| `--python PATH` | the interpreter for every command (default: the one running the script), for example `"$VIRTUAL_ENV/bin/python"` |
| `-n`, `--dry-run` | print the environment, the preflight and every command; run and write nothing |
| `--clean-env` | also remove `CLAUDE*`, `JUNIPER_*` and `WTC_*` variables from the children, as on a CI runner |
| `--tmpdir DIR` | the children's `TMPDIR` (default: the inherited one, else the primary checkout's `tmp/`) |
| `-s`, `--stream` | show each step's output live (the default when one job is selected) |
| `-q`, `--quiet` | print only failures and the summary |
| `--tail N` | lines of a failing step's output to print (default 30) |
| `--color WHEN` | `auto`, `always` or `never` |
| `--log-dir DIR` | where run directories go |
| `--checkout DIR` | the checkout to test (default: the one holding the script) |

Arguments after `--` go to the runner of the selected jobs (`-- -x -vv` for pytest).

**Records.** Each run writes one log per step, `summary.json` (schema 1) and `summary.txt` under the primary checkout's `tmp/run-tests/<checkout name>/<UTC stamp>/`, with a `latest` link, and each lane's coverage data, coverage reports and JUnit XML beside its logs. Nothing is pruned.

**Exit codes.** `0` passed; `1` a job failed or timed out; `2` a usage error, or a workflow the runner cannot read; `3` nothing failed, but a lane could not run (UNAVAILABLE), or the engine is missing or outside the spec's range; `5` `-k` matched no test; `130` interrupted.

`util/run_tests.py` is a thin spec over the shared engine, `juniper_ci_tools.run_tests` (juniper-ci-tools 0.10.1, whose canonical home is juniper-ml's `juniper-ci-tools/` tree). The spec declares this repo's lane strategies, the `OPT_IN` table and the `--help` text as a `RepoSpec`, and refuses an engine outside its `ENGINE_REQUIREMENT`; everything that runs is the engine's. `juniper_data/tests/unit/test_run_tests.py` pins the spec against the real workflows and this section, through the engine's public API only; it carries the `unit` marker, so the `unit-tests` job collects it with the rest of `juniper_data/tests/unit`. The engine's own suite is juniper-ml's `juniper-ci-tools/tests/test_run_tests.py`. Every job that runs pytest installs `.[all]`, which pulls `[test]`. The `[test]` extra and the two later `juniper-ci-tools` installs in such jobs (the per-file gate's, and `dependency-docs`') ask for the same range, the script's `ENGINE_REQUIREMENT`, so no later step replaces the engine a job's tests ran with. The jobs that install `juniper-ci-tools` alone, for its lints and screens (`ci.yml`'s `docs`, `sequence-safety.yml` and `main-verify.yml`), keep `>=0.9.0,<0.10.0`: no lane reads their installs, and 0.10.0 and 0.10.1 changed none of the modules they run. That range has no `run_tests`, so installing it into the environment you run the runner with removes the engine; `pip install -e ".[test]"` restores it. `util/run_coverage.bash` (`make coverage`) still reproduces `unit-tests` on its own.

---

## Code Style Conventions Reference

Relocated verbatim from `AGENTS.md` (P3 of the shared-session-memory plan) so it is read on demand rather than loaded into every session.

### Naming Conventions

**Constants**:

- Uppercase with underscores, prefixed by component: `_DATA_DEFAULT_NOISE`
- Hierarchical naming: `_SPIRAL_GENERATOR_DEFAULT_POINTS`
- Layer-scoped constants live in their layer's `constants.py`:
  - `juniper_data/api/constants.py` — header names, status code defaults, body/rate-limit limits, error message templates
  - `juniper_data/storage/constants.py` — filenames, metadata keys, table/column names, storage size limits
  - `juniper_data/core/constants.py` — encoding strings (`utf-8`), magic numbers, fixed metadata keys
  - `juniper_data/generators/<name>/params.py` — per-generator parameter defaults referenced by Pydantic `Field(default=...)`
- Application code (middleware, security, observability, storage backends, generators, route handlers) imports from these modules; inline literals are reserved for genuinely local one-shot values
- HTTP status codes use `starlette.status` constants instead of magic numbers (`HTTP_404_NOT_FOUND` rather than `404`)

**Classes**:

- PascalCase: `SpiralGenerator`, `DatasetStore`, `LocalFSDatasetStore`

**Methods/Functions**:

- snake_case: `generate_dataset`, `get_configuration`

**Private Members**:

- Single underscore prefix: `_internal_method`, `_private_attribute`

**Dunder Methods**:

- Double underscore: `__init__`, `__repr__`

### Code Formatting

- Line length: 320 characters (configured in `[tool.ruff] line-length` in pyproject.toml)
- Ruff formatter (replaces black) with `ruff>=0.9.0`
- Ruff isort rules for imports (profile: known-first-party = `juniper_data`)
- Quote style: double quotes, LF line endings
- Type hints required for all public methods
- Max cyclomatic complexity: 15

### Documentation

- Docstrings for all public classes and methods
- Google-style docstring format
- Type annotations in signatures, not docstrings

---

---

## Code Quality Tools

### Ruff

Ruff replaces black, isort, flake8, and pyupgrade in a single tool:

| Command | Purpose |
|---------|---------|
| `ruff check juniper_data` | Lint (find issues) |
| `ruff check --fix juniper_data` | Lint with auto-fix |
| `ruff format juniper_data` | Format code |
| `ruff format --check juniper_data` | Check formatting |

### mypy

Static type checking configured for Python 3.14:

```bash
mypy juniper_data --ignore-missing-imports
```

Test code has relaxed settings (`disallow_untyped_defs = false`).

### Bandit

Security-focused static analysis:

```bash
bandit -r juniper_data
```

Excludes test directories. Skips `B101` (assert) and `B311` (random).

### pip-audit

Dependency vulnerability scanning:

```bash
pip-audit
```

### Pre-commit

Git hook manager that runs all quality checks before commits:

```bash
# Install hooks (one-time)
pre-commit install

# Run manually on all files
pre-commit run --all-files
```

---

## Development Workflow Reference

Relocated verbatim from `AGENTS.md` (P3 of the shared-session-memory plan) so it is read on demand rather than loaded into every session.

### Adding New Features

1. Create feature in appropriate module
2. Add Pydantic models for validation
3. Add tests in `tests/unit/` or `tests/integration/`
4. Run security scanning (`bandit -r juniper_data`)
5. Run pre-commit hooks (`pre-commit run --all-files`)
6. Update documentation
7. Run full test suite with coverage

### Adding New Generators

1. Create new subpackage under `generators/` with `__init__.py`, `params.py`, and `generator.py`
2. Implement `params.py` with a Pydantic `GeneratorParams` model
3. Implement `generator.py` with a `@staticmethod generate(params)` method returning `dict[str, np.ndarray]`
4. Register generator in `GENERATOR_REGISTRY` in `api/routes/generators.py`
5. Add unit tests in `tests/unit/test_<generator>_generator.py`
6. Add integration test coverage
7. Run full test suite

---

---

## Project Structure

```
juniper-data/
├── juniper_data/                 # Main package
│   ├── __init__.py               # Package init, version (0.4.2)
│   ├── __main__.py               # CLI entry point (argparse)
│   ├── core/                     # Core functionality
│   │   ├── artifacts.py          # NPZ artifact operations
│   │   ├── dataset_id.py         # Deterministic ID generation
│   │   ├── models.py             # Pydantic data models
│   │   └── split.py              # Train/test splitting
│   ├── generators/               # 8 dataset generators
│   │   ├── spiral/               # Multi-spiral (primary)
│   │   ├── xor/                  # XOR classification
│   │   ├── gaussian/             # Gaussian mixture
│   │   ├── circles/              # Concentric circles
│   │   ├── checkerboard/         # 2D checkerboard
│   │   ├── csv_import/           # CSV/JSON import
│   │   ├── mnist/                # MNIST/Fashion-MNIST
│   │   └── arc_agi/              # ARC-AGI tasks
│   ├── storage/                  # 8 storage backends
│   │   ├── base.py               # Abstract DatasetStore
│   │   ├── local_fs.py           # Local filesystem
│   │   ├── memory.py             # In-memory
│   │   ├── cached.py             # Cached wrapper
│   │   ├── postgres_store.py     # PostgreSQL
│   │   ├── redis_store.py        # Redis
│   │   ├── hf_store.py           # HuggingFace Hub
│   │   └── kaggle_store.py       # Kaggle
│   ├── api/                      # FastAPI REST service
│   │   ├── app.py                # Factory-pattern app
│   │   ├── settings.py           # Pydantic BaseSettings
│   │   ├── middleware.py         # SecurityMiddleware
│   │   ├── security.py           # APIKeyAuth, RateLimiter
│   │   ├── observability.py      # Prometheus, Sentry
│   │   ├── models/               # API response models
│   │   └── routes/               # health, generators, datasets
│   └── tests/                    # Test suite (~9,000 lines)
│       ├── conftest.py           # Shared fixtures
│       ├── unit/                 # 29 test files
│       ├── integration/          # 5 test files
│       ├── performance/          # 2 benchmark files
│       └── fixtures/             # Golden dataset generation
├── docs/                         # Documentation
│   ├── DOCUMENTATION_OVERVIEW.md # This navigation index
│   ├── QUICK_START.md            # 5-minute setup
│   ├── ENVIRONMENT_SETUP.md      # Full environment config
│   ├── USER_MANUAL.md            # Comprehensive usage
│   ├── REFERENCE.md              # This file
│   ├── api/                      # API documentation
│   ├── testing/                  # Testing documentation
│   └── ci_cd/                    # CI/CD documentation
├── pyproject.toml                # Project configuration
├── requirements.lock             # Docker dependency lockfile
├── README.md                     # Project overview
├── AGENTS.md                     # Development guide
├── CHANGELOG.md                  # Version history
└── .pre-commit-config.yaml       # Pre-commit hooks
```

---

## Dependencies

### Core (always installed)

| Package | Version | Purpose |
|---------|---------|---------|
| `numpy` | >= 1.24.0 | Numerical computations, NPZ format |
| `pydantic` | >= 2.0.0 | Data validation, parameter models |
| `python-dotenv` | >= 1.0.0 | .env file loading |

### API (optional: `pip install -e ".[api]"`)

| Package | Version | Purpose |
|---------|---------|---------|
| `fastapi` | >= 0.100.0 | REST framework |
| `uvicorn[standard]` | >= 0.23.0 | ASGI server |
| `pydantic-settings` | >= 2.0.0 | Settings from env vars |

### Test (optional: `pip install -e ".[test]"`)

| Package | Version | Purpose |
|---------|---------|---------|
| `pytest` | >= 7.0.0 | Test framework |
| `pytest-cov` | >= 4.0.0 | Coverage |
| `pytest-timeout` | >= 2.2.0 | Timeout enforcement |
| `pytest-asyncio` | >= 0.21.0 | Async test support |
| `pytest-benchmark` | >= 4.0.0 | Benchmarking |
| `httpx` | >= 0.24.0 | Async HTTP testing |
| `coverage[toml]` | >= 7.0.0 | Coverage reporting |
| `juniper-data-client` | >= 0.3.0 | Client integration tests |
| `juniper-ci-tools` | >= 0.10.1, < 0.12.0 | `util/run_tests.py`'s engine, and CI's per-file coverage gate |

### Dev (optional: `pip install -e ".[dev]"`)

| Package | Version | Purpose |
|---------|---------|---------|
| `ruff` | >= 0.9.0 | Linting + formatting |
| `mypy` | >= 1.0.0 | Type checking |
| `bandit[sarif]` | >= 1.7.9 | Security scanning |
| `pip-audit` | >= 2.7.0 | Vulnerability scanning |
| `pre-commit` | >= 3.0.0 | Git hooks |

### Observability (optional: `pip install -e ".[observability]"`)

| Package | Version | Purpose |
|---------|---------|---------|
| `prometheus-client` | >= 0.20.0 | Metrics export |
| `sentry-sdk[fastapi]` | >= 2.0.0 | Error tracking |

FastAPI 0.142 can pull `opentelemetry-api` into `requirements.lock` (`# via fastapi`). That pin is not this extra and does not export. `create_app` turns FastAPI's own signals off. See [FastAPI Native Telemetry](#fastapi-native-telemetry).

### ARC-AGI (optional: `pip install -e ".[arc-agi]"`)

| Package | Version | Purpose |
|---------|---------|---------|
| `arc-agi` | >= 0.9.0 | ARC-AGI dataset access |

### MNIST (optional: `pip install -e ".[mnist]"`)

| Package | Version | Purpose |
|---------|---------|---------|
| `datasets[vision]` | >= 4.0.0 | MNIST / Fashion-MNIST from the Hugging Face Hub (`[vision]` pulls Pillow for image decode) |

Heavy chain (pyarrow, pandas, pillow, huggingface-hub); deliberately extra-gated. First generation
downloads from the Hub into the HF cache (`HF_HOME`); offline deployments need a seeded cache — see
the README section "MNIST / Fashion-MNIST (optional extra)". The Docker image ships this extra via
`requirements.lock`.

---

## Error Codes

### HTTP Status Codes

| Code | Meaning | Common Cause |
|------|---------|--------------|
| `200 OK` | Success | GET requests |
| `201 Created` | Resource created | POST /v1/datasets |
| `204 No Content` | Deleted | DELETE /v1/datasets/{id} |
| `400 Bad Request` | Invalid parameters | Bad generator params |
| `401 Unauthorized` | Missing or invalid API key, including a non-ASCII `X-API-Key` | Auth enabled. See [Non-ASCII API Keys](#non-ascii-api-keys). |
| `404 Not Found` | Resource not found | Unknown generator or dataset ID |
| `422 Unprocessable Entity` | Validation error, or `csv_import` source over its byte cap | Pydantic schema failure (`detail` is a list), or `InputTooLargeError` (`detail` is a string). See [CSV Import Byte Cap](#csv-import-byte-cap). |
| `429 Too Many Requests` | Rate limited | Exceeded requests/minute |
| `500 Internal Server Error` | Server error | Unexpected exception |

### Error Response Format

```json
{
  "detail": "Error message describing what went wrong"
}
```

Schema `422`s instead carry `detail` as a **list** of per-field objects. The over-cap `csv_import` refusal is a `422` with a **string** `detail` (the `InputTooLargeError` message). Check the type before iterating.

---

## CSV Import Byte Cap

Bound for on-disk `csv_import` sources (`APD-DATA-018`, landed with juniper-data#326). Generation runs **inside the request**, so a source large enough to outlive the client timeout cannot succeed however long the caller waits. The remedy is to bound the input, not to move generation to an async job.

This is **not** the HTTP body limit. `RequestBodyLimitMiddleware` rejects JSON bodies over 10 MB. `csv_import` reads a file under `JUNIPER_DATA_IMPORT_DIR`; `file_path` is relative to that directory (absolute paths outside it fail as path traversal).

### Why 128 MiB

`CSV_IMPORT_DEFAULT_MAX_BYTES` in `juniper_data/core/limits.py` is `128 * 1024 * 1024`. The figure is measured, not round: `util/ad-hoc/2026-09-04_measure_csv_import_throughput.py` timed the whole `generate()` path (parse **and** per-cell float conversion) at a median **14.4 MB/s**. 128 MiB is therefore ~8.9 s of parsing, inside a ~30 s client budget with room for split, checksum, and NPZ persist.

Above that size the binding constraint is memory, not time. `_parse_csv_stream` materialises one Python dict per row before any array exists, so raising the cap without a streaming loader trades a timeout for an OOM.

### Surfaces and precedence

| Surface | Cap (`max_bytes`) | Truncation opt-in (`allow_truncation`) |
|---------|-------------------|----------------------------------------|
| Request params (`CsvImportParams`) | May only **lower** the deployment ceiling: `min(requested, deployment)` | Per-request **tri-state** — `true` / `false` / `null` (default) |
| Environment / `.env` | `JUNIPER_DATA_CSV_IMPORT_MAX_BYTES` — **hard ceiling**, `gt=0` | `JUNIPER_DATA_CSV_IMPORT_ALLOW_TRUNCATION` — applies only when the request is `null` |
| Compiled default | 128 MiB | request `null`; deployment `false` |

Precedence is asymmetric on purpose. Neither field lets a request *weaken* what the operator chose — but they differ in which direction a caller may push, and that difference is the whole design:

- **`max_bytes`:** the effective cap is `min(requested, settings.csv_import_max_bytes)`. A request cannot raise the operator ceiling. Omitting the field uses the deployment value. `model_fields_set` still decides "was this sent", but even an explicit huge value is clamped. That clamp is load-bearing for generated clients: serialising schema defaults sends `max_bytes=134217728` on every request, which would otherwise override a *lower* operator ceiling with nobody intending it. The first design let an explicit request win outright (`max_bytes: 10000000000` skipped the cap), and a bound the bounded party can raise is not a bound.
- **`allow_truncation`:** **tri-state** since APD-DATA-052, a logical **OR** before it. `true` opts in for this request; `false` refuses truncation for this request *even where the deployment enabled it*; `null` — the schema default, and what an omitted field means — defers to `JUNIPER_DATA_CSV_IMPORT_ALLOW_TRUNCATION`. The Overtoad ruled that refusing partial data is a **caller** right, so the former "there is no way to opt *out* of a deployment-wide opt-in" rule is reversed, not merely relaxed.
  - **Why this is not a privilege escalation, and why `max_bytes` still clamps.** `max_bytes` is a resource bound, so a caller may only move it toward *more* safety (a lower cap) and the clamp blocks the other direction. `allow_truncation` is a data-quality stance whose safe direction *is* refusal, so a caller sending `false` is also asking for more safety and there is nothing to protect the deployment from.
  - **Why the stance rides in the value and not in `model_fields_set`.** `bind_deployment_defaults` ends in `model_copy(update=...)`, which *adds* the key to `model_fields_set`, and `POST /v1/datasets` binds before `generate` — so a presence check is constant-true downstream of the binder and cannot tell an omitted flag from an explicit `false`. A tri-state is also immune to the serialised-defaults hazard above: a generated client shipping schema defaults now sends `null`, which reads as "defer".
  - **No cache-key churn.** `bind_deployment_defaults` stores the *resolved* opt-in, exactly as before — an omitted flag used to resolve `false or settings.X` and now resolves to `settings.X`, the same value, so existing `dataset_id`s are unchanged. Only the case whose behaviour deliberately changed (explicit `false` against a deployment opt-in) hashes differently. **That caller regenerates once, and whether it gets an artifact depends on the input**: a request that would have truncated is now refused with 422 and mints nothing, while one already within the cap succeeds under the new id. (This read "and it mints no artifact at all" until 2026-09-22, when adversarial validation refuted it by execution -- the flag is hashed even when it is behaviourally inert.)

Constants live in `juniper_data/core/limits.py` (not `csv_import/defaults.py`) so `api/settings.py` can import them without a package cycle. `defaults.py` re-exports the names.

### The read is the bound

`stat().st_size` is a **cheap pre-check**, not the bound. It can refuse an obviously-oversized source without reading, but nothing is ingested on its authority. Every path then calls `_read_capped_bytes(path, cap_bytes + 1)` and re-checks `len(raw)`. The extra byte distinguishes "fits exactly" from "there is more".

An earlier draft trusted `stat` and, when it reported a size within the cap, read to EOF. Three bypasses that made the cap decorative:

- **TOCTOU.** `import_dir` is shared; a file can grow or be replaced between `stat` and `open`.
- **FIFOs report `st_size == 0`**, take the under-cap branch, then stream without limit.
- **A negative cap inverts `read()`.** Python treats `read(n)` with `n < 0` as "read everything". `Settings.csv_import_max_bytes` carries `gt=0` so a mistyped env var fails deployment loudly; `_read_capped_bytes` refuses `limit <= 0` as the second line of that defence.

There is no unbounded `_load_csv` / `_load_json` path. Those helpers were removed once the capped read replaced their only call sites. For a FIFO (or any source whose `stat` under-reports), `bytes_total` in the truncation descriptor is `max(stat_bytes, len(raw))` — a true lower bound.

### Refusal vs authorised truncation

Default is **refusal**. An over-cap source with neither opt-in raises `InputTooLargeError` (a `ValueError` subclass). `POST /v1/datasets` maps it to **HTTP 422** with a string `detail` that names the source size, the cap, and the remedy (`allow_truncation=true` or the env var). 422 is already on this API (schema validation); the string shape is the exception — schema 422s carry a list.

Subclassing `ValueError` is load-bearing: a call path that forgets the 422 mapping still lands on the app-level `ValueError` handler's **400**, not a 500. `batch-create` reuses `create_dataset`, so the same 422/`HTTPException` becomes the per-item `error` string.

### Record-boundary cuts

A byte offset almost always lands mid-record. The authorised path:

1. Reads at most `cap_bytes + 1` (`_read_capped_bytes`), then trims the first `cap_bytes` to a record boundary (`_trim_to_record_boundary`). Drops a split multi-byte UTF-8 sequence (`errors="ignore"`). Discards everything after the last newline. No newline inside the cap → empty text → existing "No data found in file".
2. **CSV:** `_parse_csv_stream(..., drop_trailing_partial=True)` also drops a final row whose values include `None`. A newline *inside a quoted field* is legal CSV, so the newline trim alone is not enough. `DictReader` reports a missing column as `None` and an empty field as `""`.
3. **JSON array:** `json.loads` cannot succeed without the closing `]`. `_decode_partial_json_array` uses `raw_decode` and keeps complete elements up to the first incomplete one.
4. **JSONL:** drops only an unparseable **final** line. A corrupt line mid-file still raises — otherwise a truncated import would launder a broken source into a short dataset.

### Permanent annotation

When a partial import is authorised, the generator places a descriptor on the reserved `"truncation"` channel (`TRUNCATION_META_KEY`). The route pops it with `pop_truncation_meta` **before** checksum and NPZ persist, so stored arrays stay array-only — the same discipline as `pop_scaling_meta`.

`DatasetMeta.truncation`:

| Field | Meaning |
|-------|---------|
| `None` | Complete. Absence, not `{"truncated": false}` — a reader must not distinguish "complete" from "the generator forgot to report". |
| dict | Partial. Keys: `truncated` (`true`), `reason` (`source_exceeded_byte_cap`), `bytes_read`, `bytes_total`, `cap_bytes`, `records_imported`. |

This is persisted metadata, not a transient warning. A trainer loading the artifact later, who never saw the HTTP response, still learns the data is a prefix of its source. `records_imported` matches `X_full.shape[0]`.

### What not to do

- Do not default truncation on. Silence is the failure mode this bound was warned about.
- Do not cut at an arbitrary byte and parse. The record-boundary trim is the product.
- Do not leave the reserved `"truncation"` key in the NPZ. Pop it before checksum.
- Do not store `{}` for "complete". `pop_truncation_meta` returns `None`.
- Do not raise the 128 MiB default without a streaming loader. The next bottleneck is peak objects, not parse time.
- Do not treat this cap as the 10 MB HTTP body limit, or as a substitute for `JUNIPER_DATA_IMPORT_DIR` path checks.
- Do not let a request `max_bytes` raise the deployment ceiling. The effective cap is `min(requested, deployment)`.
- Do not trust `stat().st_size` as the bound, or keep an under-cap path that reads to EOF. The read (`cap_bytes + 1`) is what enforces it.
- Do not accept a non-positive cap. `read(-1)` is unbounded.

### Pins

| Test | What it pins |
|------|----------------|
| `tests/unit/test_csv_import_generator.py` (`TestCsvImportByteCap`) | Under-cap has no channel key; over-cap without opt-in raises `InputTooLargeError`; request and deployment opt-in annotate; a request **cannot raise** the deployment cap; a lying `stat` (`st_size == 0`) still refuses; non-positive cap is refused; CSV/JSON/JSONL record boundaries; JSONL mid-file still raises; `pop_truncation_meta` returns `None` when absent |
| `tests/unit/test_api_routes.py` | `POST /v1/datasets` over-cap is **422** not 500; authorised truncation reaches `meta.truncation`; within-cap stores `None` |
| `util/ad-hoc/2026-09-04_apd_data_018_mutation_check.py` | Mutation matrix (8/8), including M7 (request can raise the cap) and M8 (`stat` trusted over the read) |

---

## Project Architecture Reference

Relocated verbatim from `AGENTS.md` (P3 of the shared-session-memory plan) so it is read on demand rather than loaded into every session.

### Directory Structure

```bash
juniper-data/
├── juniper_data/                   # Main Python package
│   ├── __init__.py                 # Package init, version, ARC-AGI env helpers
│   ├── __main__.py                 # CLI entry point (python -m juniper_data)
│   ├── core/                       # Core domain logic
│   │   ├── constants.py            # Core-layer constants (encoding, magic numbers, fixed metadata keys)
│   │   ├── models.py               # Pydantic models (DatasetMeta, request/response types)
│   │   ├── dataset_id.py           # Deterministic SHA-256 dataset ID generation
│   │   ├── split.py                # Train/test data splitting
│   │   ├── artifacts.py            # NPZ artifact handling and checksums
│   │   └── secrets.py              # Docker secrets management
│   ├── generators/                 # Dataset generators (10 types)
│   │   ├── spiral/                 # Multi-spiral classification (configurable arms)
│   │   ├── xor/                    # XOR classification
│   │   ├── gaussian/               # Mixture of Gaussians
│   │   ├── circles/                # Concentric circles
│   │   ├── moon/                   # Two interleaving half-moons
│   │   ├── checkerboard/           # 2D checkerboard pattern
│   │   ├── csv_import/             # CSV/JSON file import
│   │   ├── equities/               # S&P 500 equities time-series (Yahoo Finance + SEC EDGAR)
│   │   ├── mnist/                  # MNIST / Fashion-MNIST (HuggingFace)
│   │   └── arc_agi/                # ARC-AGI visual reasoning (optional)
│   ├── storage/                    # Dataset persistence (7 backends)
│   │   ├── constants.py            # Storage-layer constants (filenames, metadata keys, table/column names)
│   │   ├── base.py                 # Abstract DatasetStore interface
│   │   ├── local_fs.py             # Local filesystem (default)
│   │   ├── memory.py               # In-memory (testing)
│   │   ├── cached.py               # Composable caching wrapper
│   │   ├── redis_store.py          # Redis backend
│   │   ├── postgres_store.py       # PostgreSQL backend
│   │   ├── hf_store.py             # Hugging Face Hub integration
│   │   └── kaggle_store.py         # Kaggle dataset integration
│   ├── api/                        # FastAPI application
│   │   ├── app.py                  # Factory-pattern app creation with lifespan
│   │   ├── constants.py            # API-layer constants (header names, status codes, defaults, error messages)
│   │   ├── settings.py             # Pydantic BaseSettings (JUNIPER_DATA_ prefix)
│   │   ├── middleware.py           # Security headers, body limits, rate limiting
│   │   ├── security.py             # API key auth (APIKeyAuth) and RateLimiter
│   │   ├── observability.py        # Prometheus metrics, JSON logging, Sentry, request IDs
│   │   ├── models/                 # Response models
│   │   │   └── health.py           # DependencyStatus, ReadinessResponse
│   │   └── routes/                 # API route handlers
│   │       ├── health.py           # /v1/health, /v1/health/live, /v1/health/ready
│   │       ├── generators.py       # /v1/generators, /v1/generators/{name}/schema
│   │       └── datasets.py         # /v1/datasets (CRUD, batch, versioning, lifecycle)
│   └── tests/                      # Test suite (835+ tests)
│       ├── conftest.py             # Shared fixtures
│       ├── unit/                   # Unit tests (30+ files)
│       ├── integration/            # Integration tests (5 files)
│       ├── performance/            # Benchmarks via pytest-benchmark (41 tests)
│       └── fixtures/               # Golden dataset fixtures (NPZ + metadata)
├── docs/                           # User and developer documentation
│   ├── QUICK_START.md              # 5-minute setup guide
│   ├── USER_MANUAL.md              # Full user documentation
│   ├── REFERENCE.md                # API, config, and command reference
│   ├── DEVELOPER_CHEATSHEET.md     # Quick reference for developers
│   ├── ENVIRONMENT_SETUP.md        # Environment configuration guide
│   ├── DOCUMENTATION_OVERVIEW.md   # Documentation navigation guide
│   ├── api/                        # API documentation
│   ├── testing/                    # Testing documentation
│   └── ci_cd/                      # CI/CD documentation
├── scripts/                        # Coverage gate and systemd service files
│   ├── check_module_coverage.py    # Pre-push coverage hook (80% aggregate; warns below 85% per module)
│   ├── juniper-data-ctl            # systemd user-service management CLI
│   ├── juniper-data.service        # systemd user unit
│   └── juniper-data@.service       # systemd system unit; logs to /var/log/juniper
├── notes/                          # Development notes, procedures, roadmaps
├── conf/                           # Shell and logging configuration files
├── util/                           # Bash utility scripts (40+ scripts)
├── .github/                        # GitHub Actions workflows and config
│   ├── workflows/                  # CI, CodeQL, security, publish, lockfile, sequence-safety, main-verify
│   ├── CODEOWNERS                  # Code ownership rules
│   └── dependabot.yml              # Automated dependency updates
├── Dockerfile                      # Multi-stage production build (Python 3.14-slim)
├── pyproject.toml                  # Project configuration (authoritative)
├── .pre-commit-config.yaml         # Pre-commit hooks (ruff, mypy, bandit, yamllint, shellcheck)
├── .env.example                    # Environment variables template
├── requirements.lock               # Pinned dependency versions for Docker builds
├── CHANGELOG.md                    # Version history (0.1.0 to 0.5.0)
├── README.md                       # Project overview and PyPI landing page
├── AGENTS.md                       # This file
└── CLAUDE.md                       # Symlink to AGENTS.md
```

### Component Overview

| Component | Purpose |
|-----------|---------|
| `core/constants.py` | Core-layer constants (encoding strings like `utf-8`, magic numbers, fixed metadata keys) |
| `core/limits.py` | `csv_import` byte-cap defaults, `InputTooLargeError`, reserved `"truncation"` channel (`TRUNCATION_META_KEY`) |
| `core/models.py` | Pydantic models: DatasetMeta, CreateDatasetRequest/Response, batch models, filters, stats |
| `core/dataset_id.py` | Deterministic SHA-256 based dataset ID generation |
| `core/split.py` | Shuffle and split data into train/test sets |
| `core/artifacts.py` | NPZ save/load, array-to-bytes conversion, SHA-256 checksums |
| `core/secrets.py` | Docker secrets and environment variable secret loading |
| `generators/` | 10 dataset generator implementations (each with `generator.py` + `params.py`) |
| `generators/spiral/` | Multi-spiral classification dataset (configurable arms, noise, rotation) |
| `generators/xor/` | XOR 4-quadrant binary classification |
| `generators/gaussian/` | Mixture-of-Gaussians multivariate classification |
| `generators/circles/` | Concentric circles binary classification |
| `generators/moon/` | Two interleaving half-moons binary classification |
| `generators/checkerboard/` | 2D grid pattern with alternating classes |
| `generators/csv_import/` | Import datasets from CSV/JSON files (on-disk sources bounded; over-cap refused unless truncation is opted in) |
| `generators/equities/` | S&P 500 equities daily time-series (OHLCV + SEC fundamentals; dual next-day targets) |
| `generators/mnist/` | MNIST and Fashion-MNIST via HuggingFace Hub |
| `generators/arc_agi/` | ARC-AGI visual reasoning tasks (optional dependency) |
| `storage/constants.py` | Storage-layer constants (filenames, metadata keys, table/column names, default size limits) |
| `storage/base.py` | Abstract `DatasetStore` interface with versioning and lifecycle |
| `storage/local_fs.py` | Local filesystem storage (atomic writes, compressed NPZ) |
| `storage/memory.py` | In-memory storage for testing |
| `storage/cached.py` | Composable caching wrapper (read-through, write-through) |
| `storage/redis_store.py` | Redis storage backend (optional) |
| `storage/postgres_store.py` | PostgreSQL storage with JSONB metadata (optional) |
| `storage/hf_store.py` | Hugging Face Hub read-only integration (optional) |
| `storage/kaggle_store.py` | Kaggle dataset download integration (optional) |
| `api/app.py` | FastAPI application factory with lifespan management |
| `api/constants.py` | API-layer constants (HTTP header names, default body limits, rate-limit defaults, error message templates, exempt paths) |
| `api/settings.py` | Pydantic BaseSettings with `JUNIPER_DATA_` prefix |
| `api/middleware.py` | SecurityHeadersMiddleware, RequestBodyLimitMiddleware |
| `api/security.py` | APIKeyAuth authentication, RateLimiter |
| `api/observability.py` | Prometheus metrics, JSON logging, Sentry, RequestIdMiddleware |
| `api/models/health.py` | DependencyStatus, ReadinessResponse models |
| `api/routes/health.py` | Health, liveness, and readiness endpoints |
| `api/routes/generators.py` | Generator listing and schema endpoints |
| `api/routes/datasets.py` | Dataset CRUD, batch, versioning, lifecycle, filtering |

---

## API Package Import Graph

`create_app` is exposed **lazily** from `juniper_data.api` (PEP 562 `__getattr__` in `api/__init__.py`). Eagerly importing it there made `juniper_data.generators.csv_import` unimportable on its own (juniper-data#316 / #333).

The cycle:

```
csv_import/__init__
  -> csv_import.generator          imports juniper_data.api.settings
  -> juniper_data.api/__init__     eagerly imported .app
  -> api.app                       imports .routes.datasets / .routes.generators
  -> api.routes.generators         imports juniper_data.generators.csv_import  (still initialising)
  -> ImportError: cannot import name 'VERSION'
```

Importing any submodule initialises its parent package first. So `from juniper_data.api.settings import get_settings` — a leaf import — dragged in the FastAPI app and every route.

`csv_import.generator` imports `get_settings` because `_load_and_preprocess` resolves `file_path` against `Settings.import_dir`. That leaf import is legitimate. The defect was the parent package pulling routes.

### Why it was invisible in production

Service startup imports the routes long before anything touches `csv_import`. The cycle fires only when the generator subpackage is imported **first**: a test file collected in isolation, a script, or an external consumer. It broke `pytest juniper_data/tests/unit/test_csv_import_generator.py` as a standalone collection.

### The bargain

| Name | When it loads | Why |
|------|---------------|-----|
| `Settings`, `get_settings` | Eager, from `api/__init__.py` | Leaves. `api.settings` imports only `api.constants` and `core.secrets`. |
| `create_app` | Lazy, via `__getattr__` | Importing `.app` pulls every route, which pull every generator. |
| `from juniper_data.api import create_app` | Still works | Public surface. Callers today import `juniper_data.api.app` directly. `__dir__` lists it for tab-completion. |

Deferring `create_app` closes the **class**, not just the `csv_import` instance: nothing that merely wants settings pulls the routes any more. Today only `csv_import` of the 16 registered generators imports `api.settings`. A later generator that does the same stays importable as long as this bargain holds.

### What not to do

- Do not restore `from .app import create_app` in `api/__init__.py`. That re-opens the cycle for every generator that touches settings.
- Do not import `juniper_data.api.app` or `juniper_data.api.routes` from a generator. `api.settings` is the allowed API surface from generator code.
- Do not "fix" a collection-order `ImportError: cannot import name 'VERSION'` by pre-importing `api.routes.generators` in the test. That workaround landed in `test_normaliser_fit_scope.py` and is gone; bringing it back hides the cycle.
- Do not assert import-graph properties in-process. Once `juniper_data` is in `sys.modules`, a same-process import succeeds with the defect fully present.

### Pins

`tests/unit/test_no_import_cycles.py` runs every assertion in a **subprocess**:

- all 16 registered generator subpackages (`ar_p`, `arc_agi`, `checkerboard`, `circles`, `csv_import`, `delay_product`, `equities`, `equities_seq`, `gaussian`, `irregular_sine`, `mackey_glass`, `mnist`, `moon`, `multi_sine`, `spiral`, `xor`) import standalone
- `csv_import` public names (`VERSION` was the one that failed) resolve
- importing `api.settings` does **not** load `api.routes.generators`
- `create_app` remains importable from the package; `Settings` / `get_settings` stay eager
- a genuine typo still raises `AttributeError` (the module `__getattr__` must not swallow it)

On #333, reverting `api/__init__.py` to the eager import failed exactly three: the `csv_import` standalone import, its public-name resolution, and the routes-not-loaded property. The other 15 subpackages stayed green.

---

## API Design Reference

Relocated verbatim from `AGENTS.md` (P3 of the shared-session-memory plan) so it is read on demand rather than loaded into every session.

### REST Conventions

- Use nouns for resources: `/datasets`, `/generators`
- All endpoints prefixed with `/v1/`
- Use HTTP methods appropriately: GET, POST, PATCH, DELETE
- Return proper status codes (200, 201, 204, 400, 404, 413, 422, 429, 500, 501)
- Include pagination for list endpoints (limit, offset)

### Endpoint Catalog

**Health Endpoints**:

| Method | Path | Description |
|--------|------|-------------|
| GET | `/v1/health` | Health check (status + version) |
| GET | `/v1/health/live` | Liveness probe |
| GET | `/v1/health/ready` | Readiness probe with dependency status |

**Generator Endpoints**:

| Method | Path | Description |
|--------|------|-------------|
| GET | `/v1/generators` | List all generators with info (name, version, description, schema) |
| GET | `/v1/generators/{name}/schema` | Get JSON schema for generator parameters |

**Dataset Endpoints**:

| Method | Path | Description |
|--------|------|-------------|
| POST | `/v1/datasets` | Create dataset (returns 201) |
| GET | `/v1/datasets` | List dataset IDs (paginated) |
| GET | `/v1/datasets/{dataset_id}` | Get dataset metadata (strong `ETag`; `If-None-Match` → 304, `If-Match` → 412) |
| GET | `/v1/datasets/{dataset_id}/access` | Access counters (`access_count`, `last_accessed_at`), `no-store` |
| DELETE | `/v1/datasets/{dataset_id}` | Delete dataset (returns 204) |
| GET | `/v1/datasets/{dataset_id}/artifact` | Download NPZ artifact (weak `ETag` over the stored checksum; `If-None-Match` → 304, `If-Match` → 412) |
| GET | `/v1/datasets/{dataset_id}/preview` | Preview first N samples as JSON |
| GET | `/v1/datasets/filter` | Advanced filtering (generator, tags, dates, sample count) |
| GET | `/v1/datasets/stats` | Aggregate statistics |
| GET | `/v1/datasets/versions` | List all versions of a named dataset |
| GET | `/v1/datasets/latest` | Get latest version of a named dataset (`Content-Location` names the canonical URI) |
| PATCH | `/v1/datasets/{dataset_id}/tags` | Update tags on a dataset (`If-Match` → optimistic concurrency, 412 when stale) |
| POST | `/v1/datasets/cleanup-expired` | Delete all expired datasets |

**Batch Endpoints**:

| Method | Path | Description |
|--------|------|-------------|
| POST | `/v1/datasets/batch-create` | Create multiple datasets (max 50; 201 when at least one was created, 200 when none was) |
| POST | `/v1/datasets/batch-delete` | Delete multiple datasets (max 100) |
| POST | `/v1/datasets/batch-export` | Export multiple datasets as ZIP (max 50) |
| PATCH | `/v1/datasets/batch-tags` | Add/remove tags from multiple datasets |

### Middleware Stack

Middleware executes in LIFO order (last added = first to execute):

| Order | Middleware | Purpose |
|-------|-----------|---------|
| 1 | `CORSMiddleware` | Cross-origin resource sharing (if configured) |
| 2 | `RequestIdMiddleware` | Inject/propagate X-Request-ID header |
| 3 | `PrometheusMiddleware` | HTTP request metrics (if enabled) |
| 4 | `SecurityMiddleware` | API key auth + rate limiting |
| 5 | `SecurityHeadersMiddleware` | Security response headers (CSP, HSTS, etc.) |
| 6 | `RequestBodyLimitMiddleware` | Reject bodies > 10 MB |

**`CORSMiddleware` must stay outermost.** A browser preflight carries no
`X-API-Key` -- the browser generates it, and author-defined headers ride only on
the actual request that follows -- so any layer that puts `SecurityMiddleware`
outside CORS answers every preflight to a non-exempt path with 401, and no
browser client can reach a protected endpoint. Running outermost also attaches
the CORS headers to error responses (401/429), so a browser surfaces the real
status instead of an opaque CORS failure.

Note this is a stronger requirement than an `OPTIONS` bypass in
`SecurityMiddleware._is_exempt`: CORS short-circuits only a *genuine* preflight
(one carrying `Access-Control-Request-Method`), so a plain `OPTIONS` request
still authenticates. Pinned by `TestCorsPreflight` in
`juniper_data/tests/unit/test_api_app.py`.

FastAPI's OpenTelemetry wrapper is not a row in this stack. `create_app` turns it off. See [FastAPI Native Telemetry](#fastapi-native-telemetry).

### Response Models

Responses use typed Pydantic models (defined in `core/models.py` and `api/models/`):

- `CreateDatasetResponse` -- dataset_id, generator, meta, artifact_url
- `DatasetListResponse` -- datasets (list of `PublicDatasetMeta`), total, limit, offset
- `DatasetVersionListResponse` -- dataset_name, versions, total, latest_version
- `BatchCreateResponse` -- results, total_created, total_failed
- `BatchDeleteResponse` -- deleted, not_found, total_deleted
- `DatasetStats` -- total_datasets, total_samples, by_generator, by_tag
- `ReadinessResponse` -- status, version, service, timestamp, dependencies
- `DatasetAccessStats` -- dataset_id, access_count, last_accessed_at

Every model that embeds dataset metadata is typed `PublicDatasetMeta`, never `DatasetMeta`. The
stored `DatasetMeta` is a subclass that adds the two access counters, and Pydantic v2 serializes
a subclass instance by the ANNOTATED type's schema, so stores can keep handing responses a
`DatasetMeta` and the counters drop out with no conversion anywhere. See
[Conditional Requests and Validators](#conditional-requests-and-validators).

### Conditional Requests and Validators

APD-DATA-017 / -029 / -032, Overtoad-ruled 2026-09-11: an `ETag` derived from the stored SHA-256,
the access counters moved out of the representation so metadata can carry a strong one too, and
`Content-Location` on `/latest`. Rejected: ETags on artifacts only; a weak validator that churns on
every read; a `307` from `/latest`. Re-ruled 2026-09-23: the ARTIFACT's tag is WEAK, because that
SHA-256 covers the arrays, not the bytes served (see **Why the artifact `ETag` is weak** below); the
metadata tags stay strong. Helpers live in `juniper_data/api/http_cache.py`, whose docstring is the
long form of this section.

| Route | `ETag` | Preconditions | Also |
|-------|--------|---------------|------|
| `GET /v1/datasets/{dataset_id}` | SHA-256 of the exact body | `If-Match` → 412; `If-None-Match` → 304 | a 304 is recorded as an access; a 412 is not |
| `GET /v1/datasets/latest` | same as the canonical route's | as above | `Content-Location: /v1/datasets/<dataset_id>`; records no access, 200 or 304 |
| `GET /v1/datasets/{dataset_id}/artifact` | WEAK, `W/"<checksum>"`; none if the metadata has no checksum | as above, for a target `store.exists()` confirms; an orphaned artifact is judged against no validator | a confirmed target's 304 is decided before the artifact is opened; a 412 is not an access |
| `PATCH /v1/datasets/{dataset_id}/tags` | the NEW representation's | `If-Match` failing, `If-None-Match` matching, or either malformed → 412, nothing written | evaluated inside `update_tags`' locks, which every route that creates, edits or deletes a dataset takes; `Content-Location` names `/v1/datasets/<dataset_id>` |

All three reads send `Cache-Control: private, no-cache`. `private` because the key travels in
`X-API-Key`, which RFC 9111 §3.5 does not oblige a shared cache to treat as authentication.
`no-cache` — revalidate before every use — because none of these URIs is immutable: metadata
changes with a tag edit, and **the artifact is not content-addressed**. `dataset_id` hashes the
REQUEST, so a dataset deleted (or expired and cleaned up) and then re-created serves whatever the
generator now produces at the same URI (`equities` defaults `end_date` to today). The API primer
(`juniper-ml/notes/JUNIPER_2026-08-13_JUNIPER-ECOSYSTEM_API-DESIGN-AND-IMPLEMENTATION-PRIMER.md`)
prescribes `immutable` for the artifact on the content-addressed premise; that is rejected here —
it would serve stale data for as long as it lasted. A 304 is cheap on the wire, not on the server:
on `/{dataset_id}` and the artifact it is still an access, which on LocalFS rewrites the metadata
document. The CORS middleware exposes none of these headers, so cross-origin browser JavaScript
cannot read them; no browser client of this service exists today.

**Preconditions follow RFC 9110 §13.2.2.** `If-Match` is evaluated first, with the STRONG
comparison (a `W/` tag never satisfies it). `If-None-Match` uses the weak comparison; `*` matches
any current representation, including an artifact with no checksum. A list header sent on several
lines is one list (§5.3), so the routes take it as `list[str]` and join the lines.
`If-Modified-Since` / `If-Unmodified-Since` are not evaluated: nothing here carries a
`Last-Modified`.

**A field the server cannot read is resolved in each direction's safe way.** A field is malformed
when it is not `*` or a well-formed entity-tag list (a tag embedded in garbage, `foo"<etag>"bar`, is
not a list element), or when it is longer than 8192 characters (`MAX_PRECONDITION_FIELD_LENGTH`,
counted over the joined lines). Only spaces and tabs -- RFC 9110 OWS -- may surround either, so a
`*` wrapped in anything else is malformed. `str.strip()`, which removes every Unicode whitespace
character, read `*` wrapped in NBSP or NEL (obs-text any server passes through) or, under h11, in
one of the separators 0x1C-0x1F, as `*`. On a read, a malformed
`If-None-Match` names nothing and the full body is served: a wrong 304 would leave a client on data
it should not use. A malformed `If-Match`
fails, read or write, and so does a malformed `If-None-Match` on `PATCH .../tags`: a 412, nothing
written, because performing a method under a condition the server could not read is the unsafe
direction. The grammar is matched in linear time: it runs on the event loop for a GET and under
`_version_lock` for a PATCH. The length cap is defence in depth, not what makes it linear.

**On LocalFS a precondition is never answered for a target that would 404** (§13.2.1), **and never
ignored for one that would be served** (§13.1.1). The metadata routes decide only after the metadata
is found. The artifact route gates the precondition branch on the store's own `exists()` — LocalFS
checks metadata AND artifact on disk and reads no bytes — so a deleted artifact 404s even when
`If-None-Match` names it. The in-memory, Redis and Postgres stores' `exists()` checks metadata only,
so on them a metadata-without-artifact corruption can still 304. An **orphaned** artifact —
`exists()` denies it, yet the artifact opens (on LocalFS, its metadata is gone) — is judged after
the open, against no validator: `If-Match: *` holds and `If-None-Match: *` answers 304, because a
representation exists; no listed tag can name it, so any other `If-Match` is a 412. A stream opened
and then not sent is closed. A dataset with neither metadata nor artifact is a 404 under every
precondition. A metadata document that cannot be read does not cost the download: the artifact is
served without an `ETag`, as it was before validators existed, and a conditional request skips the
`exists()` gate -- which consults the same metadata -- and is judged after the open, as for an
orphan. That covers a corrupt document and a metadata file that leads out of the storage root:
LocalFS refuses to follow it and raises `StorageContainmentError`, a storage fault. The fallback's
warning names only the exception type, because a message or traceback can carry the
caller-controlled id (ERR-08). No access is recorded for a download whose metadata the store
refused (`StorageContainmentError`): `record_access` reads the same metadata and would only fail
again -- it used to, inside an event-loop callback that logged a traceback naming the id on every
200 and 304. Any other failure may be transient, so the access is still handed to the recorder,
which logs a failure by type only. A malformed `dataset_id` is not unreadable metadata:
`InvalidDatasetIdError`, a `ValueError`, takes the same 400 every other route gives it.
`StorageContainmentError` is a `ValueError` too, as the plain `ValueError` that check raised through
0.15.0 was, so batch delete still reports such an id as not found, and batch-create reports the
item failed and goes on with the rest. Everywhere else the app's `ValueError` handler answers it as the server fault
it is -- a generic 500, logged by type only -- where it used to answer 400 and blame the caller;
and `/filter` no longer echoes its message, which named the id, as a 400 detail. The artifact route
degrades only for its metadata: an `.npz` that leads out of the root is a 500 too. One such file
fails `/filter`, `/stats`, `/versions`, `/latest`, expired-dataset cleanup and every named create
for the whole store, since each reads every dataset's metadata. **Known issue:** only a file that
leads out of the root is answered as a storage fault. A metadata document that does not parse
raises the parser's `ValueError`, which the app still answers 400 "Invalid request parameters" --
now with a generic detail -- on every route that reads it.

**`PATCH .../tags` is an optimistic-concurrency write.** `update_tags` takes an optional
`precondition`, evaluated against the CURRENT metadata inside its `_version_lock` and cross-process
write lock, before anything is written; the route passes one that recomputes the representation's
`ETag` exactly as the reads do, and a `False` raises `PreconditionFailedError` → 412. A check made in
the route, outside those locks, could pass and then lose the race to another writer. So could a
check inside them, if the other writer took neither: `PATCH /batch-tags` read and wrote in two
unlocked hops, `DELETE` took no lock, and a create saved with neither lock after checking, seconds
earlier, that the dataset did not exist. Each could land between the check and the write, and the
PATCH answered 200 over a lost edit, over a lost create, or for a deleted dataset. Every route that
creates, edits or deletes a dataset now takes the same two locks in the same order: batch-tags
through `update_tags`; `DELETE`, batch delete and expired-dataset cleanup through
`DatasetStore.delete_under_lock`, which wraps the store's own `delete`; and `POST /v1/datasets` and
`/batch-create` through `save_versioned`, which re-checks existence under the locks and, when the
dataset is already there, writes nothing and returns it -- so a create no longer overwrites another
create either. The locks are taken there and never inside a `delete` or `save` override:
`_version_lock` is one non-reentrant lock shared by every store, and `CachedDatasetStore` calls two
other stores' methods. A dataset removed by something outside the locks between the read and the
write makes `update_meta` return `False`, and `update_tags` then returns `None` -- a 404, not a 200
with an `ETag` -- unless, on LocalFS, the removal lands between `update_meta`'s own existence check
and its rename: that one is still answered as applied, and leaves metadata without an artifact.
`TestConditionalWriteIsAtomic` pins each part: the precondition runs under `_version_lock` and under
the cross-process lock; a writer that lands after the route has decided still gets the 412;
batch-tags, `DELETE` and a create, sent while a PATCH is held between its check and its write, wait
for its lock; every route that deletes, and `save_versioned` for a named and an unnamed dataset,
holds both locks; every lock taker enters `_version_lock` before the file lock; and a dataset gone
by the write is a 404.

**The cost of the locks.** `_version_lock` is process-global, and each of these store calls holds it
for its whole length: a delete for its unlinks, batch-tags for each dataset's edit, and a create for
its commit. A create compresses and writes its artifact to a temporary file BEFORE it takes either
lock (`stage_save`), and under them only re-checks existence, allocates a named dataset's version,
writes the metadata and renames both files: on LocalFS a few file operations, not the seconds a
large save takes -- plus, for a named create, the listing that allocates its version
(`list_versions`), which reads every dataset's metadata unless it is cached. A store that stages
nothing -- every one but LocalFS -- still saves whole under the locks, as a named create always did.
Every other lock taker in the process waits for the holder; so does one in another process on the
same lock stripe (below).

**Nothing on the event loop waits for a lock.** Every `GET /{dataset_id}` and artifact download
records an access, and `record_access` takes both locks. It used to run on the event loop
(`call_soon`), so while a writer held `_version_lock` one read stalled the loop, and every request
with it, `/v1/health` included, until every save queued ahead of the read had finished -- measured,
before the staging above, at 6.6 s for one 80 MB create and 10.5 s for two. A read now hands its
access to the access recorder, one thread of its own (`juniper_data/api/routes/datasets.py`), and
answers without waiting for it. A recording rewrites a whole metadata document, so it is slower than
a read: reads of a dataset that is already waiting are added to its count and share one write, and
at most one entry per dataset is ever queued. The recorder logs a failure
by type only (ERR-08), and is shut down, after recording what is queued, when the app stops. It is
not the loop's default executor: that pool serves the routes' own store I/O, and accesses queued
behind a held lock would take its threads. `GET /{dataset_id}/access` waits for the accesses already
handed over, so the counters it serves include every read answered before it. It awaits them, and
holds no thread of that pool while it does; there is no time limit, so while another process holds a
lock, `/access` waits as long as a write would.
`TestAccessRecordingNeverBlocksTheLoop` pins it: reads and `/v1/health` answer at once while another
thread holds `_version_lock`.

**It is the only write that honours preconditions today.** A `DELETE /v1/datasets/{dataset_id}`
does not evaluate its `If-Match`, although that target now carries a strong `ETag` a client could
send back: the delete proceeds whatever the header names. `PATCH /v1/datasets/batch-tags` and every
other write ignore both headers too. That is a recorded follow-up, not behaviour to rely on.

**The atomicity is per host.** `_version_lock` orders threads within one process. What extends it
across processes is the store's cross-process write lock, and only LocalFS overrides the base
class's no-op one, with `flock`: advisory, per host, and no guarantee across hosts or over NFS. Its
lock files are a fixed set of sixteen stripes in `<storage_path>/locks/`, created with the store; a
dataset locks stripe `sha256(id)` mod 16. The store opens the storage root and `locks/` once, when
it opens, `locks/` without following a symlink, and keeps both descriptors -- it opens the root
again only if its path comes to name another directory (checked at each lock, because everything
else finds the root by path), and makes a root that is gone again; a stripe is opened
THROUGH `locks/`'s descriptor, with `O_NOFOLLOW` and without `O_CREAT`. So a symlink planted at a
stripe is refused, a `locks` swapped for a symlink after startup is never followed, and taking a
lock needs no free inode. Anything at `locks` that is not a real directory -- a symlink, even one
pointing inside the root, or a file -- stops the store from opening; the service used to start over
a file there and answer every write with a 500. Creating the stripes is best effort, stripe by
stripe: one that cannot be made does not stop the others, and a stripe missing then is created
when first locked, once the directory is writable. A lock whose stripe cannot be opened or
created -- on a volume already out of inodes when the store opened, `locks/` itself could not be
made; and one run as another user, root say, leaves entries this one may not open -- is taken on the
storage root instead, exclusively, which needs no inode; every stripe lock
holds the root shared, so the two exclude each other. The root lock waits until nobody holds a
stripe, so other processes writing without a pause can hold it off: a warning in the log says when
`locks/` cannot be used, and the remedy is to fix its owner or the volume. The first form created a lock file per
dataset id on first use and never removed it, so every write request naming an absent id left one behind,
and `DELETE` needed a free inode before it could free anything -- on a volume out of inodes, deletes
answered 500. The lock files an earlier version left directly in the root, `<dataset_id>.meta.json.lock`,
are removed when the store opens. Two processes of different versions on one directory do not
exclude each other: stop the old one first. Stripes cost something across processes: a second
process on the directory, holding the lock of any dataset on a stripe, delays this process's lock
takers on every dataset of that stripe, one in sixteen, until it lets go. `TestLockStripes` pins the
stripes: absent ids leave no file; the delete paths work with no free inode (simulated), after an
upgrade on a full volume too; a symlink planted at a stripe, before or after the store opens, is
refused; a `locks` swapped after startup is not followed; a `locks` that is not a directory fails
the store; an unwritable directory still opens; a stripe that cannot be made, or that the service may not open,
is replaced by an exclusive lock on the root, which excludes every stripe lock; a `locks/` removed while the store
runs is made again; the locks follow a storage root that is removed or replaced; and an earlier
version's lock files are removed.
The Redis and Postgres stores inherit the no-op, so for them the check and the write are
atomic within one process only. **`CachedDatasetStore` is not covered at all**: a cache fill on an
artifact miss, and `warm_cache`, write a primary snapshot into the cache without either lock, and
`get_meta` reads the cache first. The service wires LocalFS alone today (`juniper_data/api/app.py`).

**Known issue: expired-dataset cleanup decides expiry outside the locks,** on a metadata snapshot
up to five seconds old, which another process's writes never refresh. A dataset deleted and
re-created without a TTL after that snapshot was taken is still deleted. This predates the locks;
closing it means re-reading the metadata and re-deciding expiry under them.

**Known issue: a dataset with metadata but no artifact stays that way.** The window noted above --
a removal between `update_meta`'s existence check and its rename -- leaves the metadata document
without its `.npz`. Both the create route's existence check and `save_versioned`'s re-check read the
metadata alone (`get_meta`), so a create of that id is answered as a cache hit and repairs nothing,
while its artifact answers 404. Checking with `exists()`, which on LocalFS wants both files, would
let a create replace it; that is not done here.

**Why the artifact `ETag` is weak** (Overtoad ruling 2026-09-23, overturning the 2026-09-11 "strong"
on its premise). The ruling assumed, with the API primer, that `checksum` hashes the served NPZ
bytes. It does not: it is `compute_checksum`'s SHA-256 over a canonical serialization of the ARRAYS
(uncompressed `np.savez`, keys sorted), and every store serves a compressed one, so
`sha256(served bytes) != checksum`. Identical arrays re-serialized — another numpy or zlib, or
another key order: `InMemoryDatasetStore` sorts keys where LocalFS, Redis and Postgres keep the
generator's, so a `CachedDatasetStore` over an in-memory cache serves a hit and a miss as two byte
sequences — keep one checksum. RFC 9110 §8.8.1 names that case: "a validator is weak if it is
shared by two or more representations of a given resource at the same time, unless those
representations have identical representation data". So the tag is `W/"<checksum>"`. Revalidation is
unaffected (`If-None-Match` compares weakly); `If-Match`, which compares strongly, can match the
artifact only through `*`.

**Known gap, recorded for future work: a truly strong artifact validator.** It needs each store to
record the SHA-256 of the exact bytes it writes — a change to every save path (storage work that
collides with APD-DATA-019's pushdown), plus a fallback for artifacts written before it.

**What not to do:**

- Do not annotate a response field `DatasetMeta` or `SerializeAsAny[...]`: the counters return to
  the representation and the metadata `ETag` churns on every read again.
- Do not render the metadata body with `JSONResponse(content=model.dump_python(mode="json"))`.
  `json.dumps` writes `1e-07` where FastAPI's `response_model` path (pydantic-core) writes `1e-7`,
  so that changes the wire format and hashes bytes FastAPI would not send.
  `test_bytes_match_fastapi_rendering_of_the_public_model` pins the equality.
- Do not read `GET /{dataset_id}/access` as an access, or count it as one.
- Do not evaluate a write precondition in the route. It has to run inside `update_tags`' lock, or
  it can pass and then lose the race it exists to prevent.
- Do not add a route that creates, edits or deletes a dataset without the store's two locks: go
  through `save_versioned`, `update_tags` or `delete_under_lock`, or a conditional PATCH can lose
  the race to it. And do not take `_version_lock` inside a store's own `save`, `delete` or
  `update_meta` -- it is not reentrant, and the cached store calls those methods on the stores it
  wraps. Take it before the file lock, never after: the reverse order deadlocks against
  `record_access`.
- Do not create a lock file per dataset id: the stripes exist so that no lock needs a new inode.
  And do not open a stripe by path: open it through the held `locks/` descriptor, so a `locks`
  swapped for a symlink is never followed.
- Do not call `record_access` -- or anything else that takes the store's locks -- on the event loop,
  or hand it to the loop's default executor. Hand it to the access recorder
  (`record_access_later`): a writer can hold the locks for as long as it likes, and the loop must
  not wait with it.
- Do not do a create's expensive work under the locks: stage it (`stage_save`) and commit under
  them.
- Do not `strip()` a precondition field to find `*`: `str.strip()` removes every Unicode whitespace
  character, and only spaces and tabs are OWS. Strip those only (`_OWS`).
- Do not let `_ENTITY_TAG_LIST` match an element's whitespace two ways, as in
  `[ \t]*(?:tag)?[ \t]*`. An element with no tag can then split its whitespace between the two
  runs, and a failing match tries every split of every element: exponential time on the event
  loop. The first form of the grammar did exactly that (`", " * 22 + "x"` took about 1.8 s,
  doubling per element). `TestEntityTagListRunsInLinearTime` parses hostile fields in a subprocess
  with a timeout, so a return of that form fails in seconds instead of hanging the suite.

`HEAD` answers 405 on all three reads, before and after this work: FastAPI routes declared with
`@router.get` do not add it. Out of scope here.

Non-vacuity: `util/ad-hoc/2026-09-22_verify_conditional_request_tests_are_not_vacuous.py` applies
eighty-nine mutations, one behaviour each, and requires the tests named for each to go red while
a named control stays green. Every test in `test_conditional_requests.py` is named by an arm, 100 of
its 111 as a test that must go red; its docstring lists the 11 named only as controls.
`util/ad-hoc/2026-09-23_verify_entity_tag_list_regex_equivalence.py` checks that the linear grammar
accepts exactly the language the backtracking one did, over an exhaustive sweep, a random one and a
structured sweep of lists of up to twelve elements, whitespace-only elements at every position
among them.

---

## Empty-Train Shape Metadata

`compute_shape_meta` (`juniper_data/core/meta.py`) derives the shape fields `POST /v1/datasets` writes onto `DatasetMeta` for **every** generator. `n_features` is the **trailing** axis of `X_train`: `shape[-1]` for both 2-D tabular `(N, F)` and 3-D sequence `(W, L, F)`. That matches `derive_sequence_meta`, which already reads rank from an empty `X_train` because an empty split still has a defined shape.

Before #365, empty train (`n_train == 0` — a `train_ratio` that rounds to zero rows, or a generator that emits an empty train split) abandoned that contract and hardcoded `n_features = 2`:

- a 2-D import with F=5 persisted `n_features=2`
- a 3-D sequence with lookback 7 and F=3 persisted `n_features=2` (neither lookback nor F)

That wrong count is stored in metadata and served to every consumer. The route uses this helper for every artifact it creates, so the empty-train arm is not a niche path.

#340 uses `int(x_train.shape[-1])` unconditionally. Empty `(0, 5)` reports 5; empty `(0, 7, 3)` reports 3.

### Classification `n_classes` on empty train

`_classification_meta` already falls back to `y_test.shape[1]` when `n_train == 0`. That is existing behaviour; #340 pins it so a later "simplify" cannot turn a 4-class empty-train artifact into `n_classes=2`. The remaining last-resort `n_classes = 2` applies only when **both** splits are empty — #340 does not change that arm.

Regression artifacts still leave `n_classes` / `class_distribution` as `None`.

### What not to do

- Do not restore `n_features = … if n_train > 0 else 2`. Empty arrays still have `shape[-1]`. Mutation: putting `else 2` back fails the two new n_features tests (`2 == 5` and `2 == 3`) and leaves the rest of `test_meta_dispatch.py` green.
- Do not use `shape[1]` (lookback) as `n_features` for 3-D artifacts. The trailing axis is F.
- Do not special-case empty train in the route. The helper is the single derivation; `create_dataset` already calls it for every generator, including `batch-create`.

### Pins

These live in `tests/unit/test_meta_dispatch.py`, on `main` since #365 (which superseded the still-open #340). The existing `test_classification_3d_uses_trailing_feature_axis` only covers **non-empty** train, which is why the narrower `if n_train > 0 else 2` stayed green before these pins. `main` keeps an `else 2` arm for rank < 2 -- a 1-D empty array has no meaningful trailing axis -- so the mutation to guard against is dropping the `or x_train.ndim >= 2` disjunct, not the `else 2` itself.

| Test | Property |
|------|----------|
| `test_empty_train_2d_uses_trailing_feature_axis` | `(0, 5)` reports `n_features=5`, not 2 |
| `test_empty_train_3d_uses_trailing_feature_axis` | `(0, 7, 3)` reports `n_features=3`, not lookback 7, not 2 |
| `test_empty_train_classification_reads_n_classes_from_y_test` | empty-train 4-class artifact reports `n_classes=4` from `y_test` |

---

---

## Storage Backend Reference

Relocated verbatim from `AGENTS.md` (P3 of the shared-session-memory plan) so it is read on demand rather than loaded into every session.

JuniperData supports 7 storage backend implementations with a composable architecture.

### Abstract Interface

`DatasetStore` (in `storage/base.py`) defines the standard interface:

- **Core**: `save()`, `get_meta()`, `get_artifact_bytes()`, `exists()`, `delete()`, `list_datasets()`
- **Streaming**: `open_artifact_stream()` — not abstract; see [Artifact Streaming](#artifact-streaming)
- **Versioning**: `list_versions()`, `get_latest_version()`, `next_version_number()`, `save_versioned()`
- **Lifecycle**: `record_access()`, `is_expired()`, `delete_expired()`, `filter_datasets()`
- **Batch**: `batch_delete()`, `get_stats()`

### Implementations

| Backend | Module | Use Case | Dependencies |
|---------|--------|----------|--------------|
| **LocalFS** | `storage/local_fs.py` | Default production storage | None (stdlib) |
| **InMemory** | `storage/memory.py` | Testing and development | None (stdlib) |
| **Cached** | `storage/cached.py` | Composable cache wrapper | None (wraps another store) |
| **Redis** | `storage/redis_store.py` | Distributed caching | `redis` |
| **PostgreSQL** | `storage/postgres_store.py` | Persistent metadata with JSONB | `psycopg2` |
| **HuggingFace** | `storage/hf_store.py` | Read-only HF Hub load | `datasets` |
| **Kaggle** | `storage/kaggle_store.py` | Read-only Kaggle CSV load | `kaggle` |

Hugging Face and Kaggle are library adapters. A load emits the [decision-11 contract](#external-stores-decision-11-contract). The API process does not construct either store.

### Composable Caching

`CachedDatasetStore` wraps any primary store with a cache store:

```python
primary = LocalFSDatasetStore(path="./data")
cache = InMemoryDatasetStore()
store = CachedDatasetStore(primary=primary, cache=cache)
```

---

## External Stores: Decision-11 Contract

`HuggingFaceDatasetStore.load_hf_dataset` and `KaggleDatasetStore.load_kaggle_dataset` are library loaders (`storage/external_partition.py`; issue juniper-data#411, fixed by #422 and first released in 0.16.0). They are not registered generators, and `create_app` does not construct them. `POST /v1/datasets` cannot name `huggingface` or `kaggle`.

They used to cut two ways (`X[:n_train]` / the rest), emit `X_full` / `y_full`, and stamp `generator_version="1.0.0"`. The id was `hf-<name>-<rows>`: no version and no parameters, so two partitionings of one dataset collided, and a cached two-way artifact answered a three-way request. The generator sweep in `test_val_emission_guards.py` still walks only `juniper_data.generators`, which is why `1.0.0` survived decision 11. Each store now publishes a module-level `VERSION = "3.0.0"`. `TestExternalStoresAtTheDecision11Floor` imports that constant and requires a major of at least 3. The same constant is `generator_version`, and it is hashed into the id.

### What a load returns

Exactly six keys, all `float32`: `X_train`, `y_train`, `X_val`, `y_val`, `X_test`, `y_test`. No `*_full`.

| Field | Value |
|-------|-------|
| `generator` | `"huggingface"` or `"kaggle"` |
| `generator_version` | `"3.0.0"` (`EXTERNAL_STORE_VERSION`), hashed into the id |
| `n_train` / `n_val` / `n_test` | Match the array lengths |
| `n_samples` | Rows actually emitted (`n_train + n_val + n_test`) |
| `class_distribution` | Counts those emitted rows only |

`params["n_samples"]` is the row count **after** the caller's `n_samples` limit and **before** the carve. When the ratios sum to less than 1 it is larger than `meta.n_samples`.

### Carve

Defaults are `0.8` / `0.1` / `0.1`, the same carve as `mnist`, `csv_import`, and `arc_agi`. Rows are cut in their current order. The only shuffle is the one a **non-`None` seed** requests, and it happens before the cut. A ratio sum below 1 leaves the tail out of every partition and out of `meta.n_samples`.

A small corpus can leave a partition empty. At the defaults, two rows carve to `2 / 0 / 0` and five to `4 / 0 / 1` (`resolve_partition_counts`, whole-dataset remainder absorbed by test).

`validate_carve_ratios` runs **before** any Hub or Kaggle fetch, and the carve calls it again:

- each ratio is in `[0, 1]` (NaN fails)
- `train_ratio` is greater than 0
- the three sum to at most `1.0 + 1e-9`

Ratios are converted with `float()` first, so the early check and the carve see the same numbers. `np.float32(0.8) + np.float32(0.1) + np.float32(0.1)` widens past 1 and is a `ValueError` with no download.

### Identity

`external_dataset_id` builds `<prefix>-<generator>-3.0.0-<hash>` via `generate_dataset_id`.

| Store | Prefix | Example stem |
|-------|--------|----------------|
| Hugging Face | `hf-<dataset_name>` plus `-<config_name>` when set | `hf-mnist-huggingface-3.0.0-…` |
| Kaggle | `kaggle-<ref>` with `/` replaced by `-` | `kaggle-owner-iris-kaggle-3.0.0-…` |

The same parameters hash to the same id. A different ratio, seed, or column list hashes to a different id.

An omitted seed does **not** shuffle, so the load is repeatable. `generate_dataset_id` would otherwise add a per-call nonce when `seed` is `None` (BUG-JD-04: for a generator, no seed means a fresh draw). These stores hash that `None` as the fixed marker `"unshuffled"`. `DatasetMeta.params["seed"]` stays `None`. Without the marker, every identical call would add a full copy to the default in-memory cache, which does not evict.

An `np.int64` seed hashes as a Python `int`. On the Hugging Face path, a non-`str` split is passed through `str()` (so a `NamedSplit` becomes `"train"`) and a column array becomes a list of strings, both before the hash and before the Hub call.

### Scaling (decision 7)

Statistics are fit on **train only** and applied unchanged to val and test. Held-out values may leave `[0, 1]`. Fitting on every row before the cut leaked val and test into the scale.

| Store | Knob | Default | Fit |
|-------|------|---------|-----|
| Hugging Face | `normalize` | `True` | Images: constant `/ 255` on every row, not a fit. Tabular: divide by `X_train.max()` when that max is greater than 1; otherwise leave the values. An empty train (`size == 0`) skips the scale. |
| Kaggle | `normalize_features` | `False` | Per-column min-max on train. A zero range becomes 1. An empty train is left raw (nothing to fit). |

### Where the bytes go

Both loaders `save` into `cache_store`. The default is a new `InMemoryDatasetStore`. `save`, `get_meta`, `get_artifact_bytes`, `exists`, `delete`, and `list_datasets` delegate there. A load writes the cache store directly and then invalidates this store's metadata cache.

Kaggle's `download_dataset` also writes files under `download_path` (default `./data/kaggle`). That directory is the extracted CSV, not the NPZ. Credentials are `~/.kaggle/kaggle.json` or `KAGGLE_USERNAME` and `KAGGLE_KEY`. A missing `kaggle` package raises `ImportError` at init. A download with no API client raises `RuntimeError`. If `file_name` is not in the extract, the first `*.csv` found under it is used; if there is none, `FileNotFoundError`. An empty CSV raises `ValueError` (`No data found in CSV file`). A non-numeric feature cell becomes `0.0`.

A missing `datasets` package raises `ImportError` from `HuggingFaceDatasetStore`. `cache_dir` is the Hub cache, separate from `cache_store`.

```python
from juniper_data.storage import get_hf_store, get_kaggle_store

dataset_id, meta, arrays = get_hf_store().load_hf_dataset(
    "mnist",
    feature_columns=["image"],
    label_column="label",
    n_samples=100,
    seed=7,
)
assert set(arrays) == {"X_train", "y_train", "X_val", "y_val", "X_test", "y_test"}
assert meta.generator == "huggingface" and meta.generator_version == "3.0.0"
assert "X_full" not in arrays

# Kaggle: credentials required. normalize_features defaults to False.
dataset_id, meta, arrays = get_kaggle_store().load_kaggle_dataset(
    "owner/dataset-name",
    file_name="data.csv",
    label_column="label",
    seed=7,
)
```

### What not to do

- Do not read `X_full` or `y_full` off a new load. Concatenate `train`, then `val`, then `test` if you need the emitted rows.
- Do not cache on `hf-<name>-<rows>`. That id no longer exists, and it could not tell two partitionings apart.
- Do not treat an omitted seed as a fresh draw, and do not write the `"unshuffled"` marker into `params`.
- Do not fit a scale on all rows before the cut, and do not require val and test to stay inside `[0, 1]`.
- Do not validate ratios after the download. A `float32` `0.8 / 0.1 / 0.1` already fails the pre-check.
- Do not equate `params["n_samples"]` with `meta.n_samples`.
- Do not expect `GET /v1/generators` to list these stores.

### Pins

| Test | Property |
|------|----------|
| `test_load_emits_three_partitions_at_the_decision_11_version` | HF: 20 rows at the defaults are `16 / 2 / 2`, version `3.0.0`, no `X_full` |
| `test_load_csv_dataset` | Kaggle: six keys, `generator_version` `3.0.0`, id contains `-kaggle-3.0.0-` |
| `test_load_carves_three_partitions` | Kaggle: 20 rows at the defaults are `16 / 2 / 2` |
| `test_ratios_are_honoured_and_unused_rows_are_left_out` | A `0.5 / 0.2 / 0.1` cut leaves the tail out of meta and arrays (both stores) |
| `test_invalid_ratios_raise` | HF: over-sum, zero train, and negative val raise `ValueError` |
| `test_invalid_ratios_fail_before_the_download` | HF over-sum does not call the Hub. Kaggle over-sum and widened `float32` `0.8 / 0.1 / 0.1` do not call `download_dataset` |
| `test_float32_ratios_are_judged_as_the_carve_sees_them_before_the_download` | HF widened `float32` `0.8 / 0.1 / 0.1` fails before the Hub call |
| `test_dataset_id_carries_version_and_params` | Same request, same id; a different ratio, a different id |
| `test_unseeded_loads_reuse_one_id_and_one_cache_entry` | Three unseeded loads share one id; recorded `seed` stays `None` |
| `test_load_with_normalization` | Train-only scale; HF val/test and Kaggle val/test can exceed 1 |
| `test_image_normalisation_is_the_constant_not_a_fit` | Image `/ 255` is not a train-fit; the fixture's max stays below 1 |
| `test_empty_train_partition_is_left_unscaled` | Kaggle empty train stays raw |
| `test_store_version_is_at_or_above_the_floor` | `hf_store.VERSION` and `kaggle_store.VERSION` have major ≥ 3 |

Hugging Face tests live in `juniper_data/tests/unit/test_hf_store.py`. Kaggle tests live in `juniper_data/tests/unit/test_kaggle_store.py`. The version floor lives in `juniper_data/tests/unit/test_val_emission_guards.py`.

---

## CSV Import Truncation Edges

Authorised `csv_import` truncation (`allow_truncation` / `JUNIPER_DATA_CSV_IMPORT_ALLOW_TRUNCATION`) still had three silent failure modes on the #326 path. #372 closes them (harvested from the never-merged #336). This section is only those edges — not the 128 MiB ceiling, the refusal default, or the read-enforced bound.

### Newline trim is CSV-only

On the #326 path, `_load_and_preprocess` always ran `_trim_to_record_boundary` on the capped prefix, then parsed CSV or JSON. `json.dumps` / `JSON.stringify` emit **one line**. `rfind("\n")` then returns `-1` and the helper returns empty text, so `_convert_to_arrays` raises `No data found in file`. The decoder never sees the complete objects that fit.

#372 keeps the byte prefix for JSON / JSONL and lets `_parse_json_text(..., tolerate_truncated=True)` decode complete elements (`raw_decode` for arrays; drop only a final unparseable JSONL line). CSV still trims to the last newline. A CSV source with no newline inside the cap still yields empty text — that remains the correct CSV outcome, because not one whole record fits.

### Unclosed quotes are not a short row

`drop_trailing_partial` dropped a last CSV row only when some value was `None` (`DictReader`'s missing-column sentinel; an empty field is `""`). A 2-column file whose unclosed `"` swallows later lines still fills every column — the short-row guard cannot see it — and the fabricated `value` is later coerced to `0.0`.

#372 scans `source_text` with `_has_unclosed_quote`. Doubled quotes (`""`) are the RFC 4180 escape and do not toggle state. The capped path passes `source_text`; the whole-file path does not (`drop_trailing_partial=False`).

### Bind the effective policy before the cache key

`POST /v1/datasets` hashes `params.model_dump()` via `generate_dataset_id`. Dump fills Field defaults, so an omitted `max_bytes` is stored as 128 MiB (`CSV_IMPORT_DEFAULT_MAX_BYTES`) even when generation used a tighter deployment ceiling. The same dump stores the caller's raw `allow_truncation` stance — `null` since APD-DATA-052, `false` before it — when the operator opted in globally. Binding replaces both with the resolved values, and the resolved opt-in is the same value it was before the tri-state, so existing `dataset_id`s did not churn.

Raising the cap — or turning truncation off — then reuses the truncated artifact for the "same" request.

#372 adds `CsvImportGenerator.bind_deployment_defaults`, which copies `_resolve_bounds` onto the params object. `create_dataset` calls it via `getattr(generator_class, "bind_deployment_defaults", None)` **before** hashing. Generators without the method are unchanged. `batch-create` reuses `create_dataset`.

### What not to do

- Do not run `_trim_to_record_boundary` on JSON / JSONL. One-line minified arrays become empty text.
- Do not treat `DictReader` `None` as sufficient to drop a capped CSV row. An unclosed quote can populate every column.
- Do not hash unbound params. Omitted `max_bytes` becomes 128 MiB in the dump.
- Do not make `bind_deployment_defaults` a required generator ABC method. The route uses `getattr`.

### Pins

| Test | Property |
|------|----------|
| `test_truncated_minified_json_array_keeps_complete_elements` | A one-line `json.dumps` prefix imports complete elements, not empty text |
| `test_unclosed_quote_drops_last_row_even_when_all_fields_are_present` | A 2-column dangling `"` is dropped even when every field is populated |
| `test_bind_deployment_defaults_puts_effective_policy_in_dump` | Omitted `max_bytes` and the schema default both dump as the deployment ceiling; global `allow_truncation` appears in the dump |
| `test_create_dataset_cache_does_not_reuse_tight_cap_after_operator_raises_it` | Tight then wide deployment caps produce different `dataset_id`s; the wide call is complete |

These live in `tests/unit/test_csv_import_generator.py` and `tests/unit/test_api_routes.py` on main, landed by #372 and #373. They are not on `main` until that PR lands.

---

---

## Prometheus Collector Reference

Relocated verbatim from `AGENTS.md` (P3 of the shared-session-memory plan) so it is read on demand rather than loaded into every session.

For any new `prometheus_client` `Counter` / `Gauge` / `Histogram` / `Summary` / `Info` / `Enum` registration, use the canonical helpers from `juniper-observability` (`>=0.2.0`):

- `register_or_reuse(factory, name, *args, **kwargs)` — adopt-existing on duplicate (the default for almost every call site; preserves accumulated samples across in-process re-init).
- `register_fresh(...)` — drop-and-recreate on duplicate (only when args genuinely differ).
- `register_info_or_update(name, description, **labels)` — sugar for the `Info` two-step register-then-`.info({...})` pattern.
- `lazy_register_or_reuse(...)` — for the lazy-init-with-`None`-sentinel pattern.

Tests touching these collectors should use `juniper_observability.testing.reset_prometheus_registry`. Existing examples in this repo: `juniper_data/api/observability.py:_ensure_dataset_metrics`. See [the design doc in juniper-ml](https://github.com/pcalnon/juniper-ml/blob/main/notes/observability/JUNIPER_2026-05-05_JUNIPER-ML_REGISTER-OR-REUSE-HELPER-DESIGN.md) for the rationale.

---

## Observability Reference

Relocated verbatim from `AGENTS.md` on 2026-10-26, to pay for the resident `/tmp` rule's section, so it is read on demand rather than loaded into every session.

### Prometheus Metrics

Enabled via `JUNIPER_DATA_METRICS_ENABLED=true`. Exposed at `/metrics`.

| Metric | Type | Labels |
|--------|------|--------|
| `juniper_data_http_requests_total` | Counter | method, endpoint, status |
| `juniper_data_http_request_duration_seconds` | Histogram | method, endpoint |
| `juniper_data_dataset_generations_total` | Counter | generator, status |
| `juniper_data_dataset_generation_duration_seconds` | Histogram | generator |
| `juniper_data_datasets_cached` | Gauge | -- |
| `juniper_data_build` | Info | version, python_version |

### Logging

The app's lifespan sets logging up through juniper-observability's `configure_logging`, which runs on juniper-logging.
Its first record names the mode, format, level, directory and file it chose.

- **Modes** (`JUNIPER_DATA_LOG_MODE`). `12factor` writes every record as one line to stdout and opens no file.
  `custom` writes the process's own file, `data.<pid>.log`, in `JUNIPER_DATA_LOG_DIR` (default
  `$XDG_STATE_HOME/juniper/data/logs`, on macOS `~/Library/Logs/Juniper/data`), and the console unless
  `JUNIPER_DATA_LOG_CONSOLE=false`. Unset, the mode is `12factor` in a container, under Kubernetes or under systemd,
  and `custom` elsewhere. The image therefore logs to stdout only. A log directory inside the interpreter's prefix,
  site-packages or a system temp directory is refused.
- **systemd units.** `scripts/juniper-data.service` is a user unit: it runs in `12factor` mode and the journal keeps its records
  (`journalctl --user -u juniper-data`). `scripts/juniper-data@.service` is a system unit whose instance is the account it runs as
  (`juniper-data@alice`); it appends stdout and stderr to `/var/log/juniper/juniper-data.log`. Create that directory before the first
  start, as the unit's header shows: systemd opens the file before it creates `LogsDirectory`, and the start fails with status
  `209/STDOUT` otherwise. Nothing rotates the file. Both units set `JUNIPER_DATA_LOG_MODE`; a value in `.env` overrides it.
- **Levels**: TRACE (1), VERBOSE (5), DEBUG (10), INFO (20), STATUS (22), AUDIT (25), WARNING (30), ERROR (40),
  CRITICAL (50), FATAL (60), in any case. An unknown name, such as `WARN`, stops startup; it is never read as INFO.
- **Format** (`JUNIPER_DATA_LOG_FORMAT`): `text`, or `json` for one object per record through `JuniperJsonFormatter`
  (timestamp, level, logger, message, service, the call site and `request_id`). Timestamps are ISO 8601 UTC with
  milliseconds in both.
- **Precedence**, highest first: `--log-level` (or a `Settings(log_level=...)` argument), `JUNIPER_DATA_LOG_<PARAM>`,
  `JUNIPER_LOG_<PARAM>`, juniper-logging's default. `<PARAM>` is `LEVEL`, `FORMAT`, `MODE`, `DIR`, `FILE` or
  `CONSOLE`. `JUNIPER_DATA_LOG_LEVEL` and `JUNIPER_DATA_LOG_FORMAT` may also come from `.env`. An empty variable is
  unset. juniper-data has no logging config file.
- **uvicorn's own loggers** (`uvicorn.error`, `uvicorn.access`) get the same level from `python -m juniper_data`, but
  keep uvicorn's handlers and line format: their records go to the terminal, not to the log file, and are not JSON.

### Sentry Integration

- Optional via `JUNIPER_DATA_SENTRY_DSN`
- Automatic release tagging, log capture, and trace collection

### Request ID Propagation

- `RequestIdMiddleware` injects `X-Request-ID` (UUID if not provided by caller)
- Propagated via `ContextVar` for correlation across log entries

---

## FastAPI Native Telemetry

FastAPI 0.142 added native OpenTelemetry and a `telemetry` argument on `FastAPI()`. `requirements.lock` pins FastAPI 0.142.2 since the python-minor bump ([#446](https://github.com/pcalnon/juniper-data/pull/446)); the v0.16.0 lock pinned 0.141.1, which has neither. Keys you omit keep the library defaults: `tracing`, `metrics`, `logs`, `operation_spans`, and `auto_configure` are all `True` (`fastapi/applications.py`).

[#454](https://github.com/pcalnon/juniper-data/pull/454) makes `create_app` in `juniper_data/api/app.py` pass an explicit opt-out. On FastAPI 0.141 and earlier the keyword does not raise: `FastAPI.__init__` keeps unknown keywords in `app.extra`, so it is ignored there.

```python
telemetry={
    "tracing": False,
    "metrics": False,
    "logs": False,
    "operation_spans": False,
    "auto_configure": False,
}
```

FastAPI merges that dict over its defaults. `tracer_provider`, `meter_provider`, `logger_provider`, and `exclude` stay `None`. There is no `JUNIPER_DATA_` setting that forwards `telemetry`.

| Flag | Effect when `False` |
|------|---------------------|
| `tracing`, `metrics`, `logs` | `NativeTelemetry.enabled()` is false, so the ASGI wrapper does not run |
| `operation_spans` | No child spans for dependencies, the endpoint, serialization, or background tasks |
| `auto_configure` | Lifespan setup returns before it reads OTLP endpoint variables |

With the three signal flags false, a later real provider does not turn the wrapper back on. Under the library defaults, a provider other than the API proxies (`ProxyTracerProvider`, `_ProxyMeterProvider`, `ProxyLoggerProvider`) does. The logs signal, when it is on, records validation failures and unhandled exceptions, including exception messages and stack traces. HTTP metrics FastAPI would register are `http.server.request.duration` and `http.server.active_requests`.

`operation_spans` is unused on the request path while `tracing` is false. The factory still sets it so turning tracing back on does not also enable child spans.

The opt-out is a pin, not a leak fix. Without it, this service's own configuration still leaves the wrapper off: `sentry-sdk` 2.71.0, initialised the way `configure_sentry` does it, installs no OpenTelemetry provider, so the global providers stay the API proxies and `NativeTelemetry.enabled()` is false. What the opt-out removes today is the startup warning when an OTLP endpoint is set. What it guards against is a later dependency that installs a real global provider, which would otherwise switch on per-request spans and the logs signal silently.

`auto_configure: False` skips `OTEL_EXPORTER_OTLP_ENDPOINT` and `OTEL_EXPORTER_OTLP_{TRACES,METRICS,LOGS}_ENDPOINT`. FastAPI does not import `opentelemetry-sdk`, does not replace the global providers, and does not log `FastAPI automatic telemetry configuration failed`. `OTEL_SDK_DISABLED` has nothing left to skip. The lifespan wrapper is still installed; its startup hook returns immediately, then the app lifespan runs `configure_logging`, `configure_sentry`, and (when metrics are on) `set_build_info`.

What still observes the process:

| Surface | Switch | Default |
|---------|--------|---------|
| Prometheus (`PrometheusMiddleware`, `/metrics`) | `JUNIPER_DATA_METRICS_ENABLED` | `false` |
| Sentry (`configure_sentry` in the app lifespan) | `JUNIPER_DATA_SENTRY_DSN` | unset (`sentry_traces_sample_rate` default `0.1`) |
| Logs and `X-Request-ID` | `JUNIPER_DATA_LOG_FORMAT`, `JUNIPER_DATA_LOG_LEVEL`, `JUNIPER_DATA_LOG_MODE` | `text` / `INFO` / by context |

The 0.142 lock records `opentelemetry-api` (`# via fastapi`) and does not install `opentelemetry-sdk` or the `fastapi[opentelemetry]` / `fastapi[standard]` extras. That API package is not an exporter.

### Constraints

- Leave all five flags `False`. The pin below fails if any one flips.
- Prometheus and Sentry are the export path. An OTLP endpoint in the environment does not start FastAPI export.
- The warning `FastAPI automatic telemetry configuration failed` is the omitted-argument path (endpoint set, SDK missing). FastAPI 0.142.2 logs it and continues startup. This service does not take that path once the opt-out is in place.

### Pin

`TestCreateApp.test_create_app_disables_fastapi_native_telemetry` in `juniper_data/tests/unit/test_api_app.py` asserts `app._telemetry` for the five keys above.

---

## Artifact Streaming

`GET /v1/datasets/{id}/artifact` (`download_artifact` in `api/routes/datasets.py`) used to wrap `get_artifact_bytes(...)` in `io.BytesIO` and return a `StreamingResponse`. That bounds the **socket buffer**, not process memory: the whole NPZ sat in RAM before the response existed, once per concurrent download. Peak RSS scaled with artifact size × concurrency while the name "streaming" invited the opposite assumption (APD-DATA-016 / #313).

The route now calls `DatasetStore.open_artifact_stream`. The memory bound is a property of the **store**, not of the route.

### Interface

`open_artifact_stream(dataset_id, chunk_size=ARTIFACT_STREAM_CHUNK_SIZE)` is **deliberately not** `@abstractmethod`. The base implementation reads via `get_artifact_bytes` and yields `iter((payload,))` — one chunk, the whole blob. All seven backends keep working without a flag day. Only a backend that can read incrementally should override it.

| Backend | Streaming behaviour |
|---------|---------------------|
| `LocalFSDatasetStore` | Overrides: reads the NPZ file in `chunk_size` blocks (default **1 MiB**, `storage/constants.py`) |
| InMemory, Cached, Redis, Postgres, HuggingFace, Kaggle | Inherit the base whole-read |

`create_app` constructs `LocalFSDatasetStore` directly, so the default serving path is incremental. Wrapping LocalFS in `CachedDatasetStore` silently reverts to a whole read: Cached does not override, so the call hits `Cached.get_artifact_bytes`.

### Absence is decided eagerly

A generator body does not run until first iteration. An `exists()` check placed *inside* the generator defers the `None`/404 until after the route has already committed to 200 and sent headers — the client sees **200 with an empty body**. LocalFS checks `npz_path.exists()` *before* returning `_chunks()`. The route branches on `is None` after `asyncio.to_thread(store.open_artifact_stream, ...)` — only the open (existence + handle) is off-thread; later chunk reads are pulled by the ASGI server.

The LocalFS handle is opened inside the generator and closed by its `with` block, so a client disconnect mid-stream releases the file when the generator is finalised.

### Wire

- **Content-Type:** `application/zip` (`BINARY_MEDIA_TYPE` in `api/constants.py`). Both binary routes derive from that name. Do not spell `application/octet-stream` inline — that is the RFC 9110 §8.3 fallback, not this service's published type. Changing the value is a wire change (`test_binary_media_types.py`).
- **Content-Disposition:** `attachment; filename={dataset_id}.npz`.
- Bytes are identical to `get_artifact_bytes`. The change is a memory profile, not a payload change.
- **`ETag`** is WEAK, `W/"<checksum>"` — the stored `checksum`, **not** a hash of these bytes. A matching `If-None-Match` is a 304 and a failing `If-Match` a 412, both decided before the stream opens for a dataset `store.exists()` confirms. An orphaned artifact (`exists()` false, yet the stream opens) is judged after the open against no validator, and the stream is closed on a 412 or 304. See [Conditional Requests and Validators](#conditional-requests-and-validators).

### What not to do

- Do not wrap `get_artifact_bytes` in `io.BytesIO` and call it streaming.
- Do not move the existence check inside the generator.
- Do not make `open_artifact_stream` abstract — that is a flag day across seven stores.
- Do not ignore `chunk_size` in an override. Overriders must honour it.
- Do not assume wrapping LocalFS in Cached (or any inheriting store) keeps incremental reads.

### Pins

These live in `juniper_data/tests/unit/test_artifact_streaming.py` (on `main`). A whole-file read still round-trips, so the decisive LocalFS arm is that a small `chunk_size` yields **more than one** chunk.

| Test | Property |
|------|----------|
| `test_small_chunk_size_yields_many_chunks` | LocalFS is incremental; one chunk means a whole read |
| `test_chunk_size_is_honoured` | every chunk but the last is exactly `chunk_size` |
| `test_bytes_are_identical_to_the_materialised_read` | memory-profile change is not a wire change |
| `test_inheriting_backend_yields_exactly_one_chunk` | base default is an honest whole read |
| `test_local_fs_returns_none_not_a_generator` / `test_default_returns_none_not_a_generator` | absence is `None` from the *call*, not from first iteration |
| `test_binary_media_types.py` | published type is `application/zip`; no inline media-type literals |

---

---

## Docker Reference

Relocated verbatim from `AGENTS.md` (P3 of the shared-session-memory plan) so it is read on demand rather than loaded into every session.

### Dockerfile

- **Build**: Multi-stage (builder -> runtime) using `python:3.14-slim`
- **User**: Non-root `juniper:juniper` (UID 1000, GID 1000)
- **Port**: 8100 (exposed)
- **Health Check**: the image `HEALTHCHECK` is `python -c` plus `urllib` against `http://localhost:8100/v1/health` (30s interval, 10s timeout, 5s start period, 3 retries). The publish workflow's serve-and-version gate is a separate check; see [Image serve-and-version gate](#image-serve-and-version-gate).
- **Command**: `CMD ["python", "-m", "juniper_data"]`. There is no `ENTRYPOINT`, so `docker run IMG python -c ...` replaces that command. The serve check starts the image with no command override, which is how a deployment runs it.

### Environment Variables

All `JUNIPER_DATA_*` variables (see [Configuration](../AGENTS.md#configuration)) are supported in the container.

### Docker Compose

Full-stack orchestration is in the `juniper-deploy` repository. JuniperData runs as a service alongside juniper-cascor and JuniperCanopy.

---

## Equities Symbol Cap

Bound for `equities` / `equities_seq` (`APD-DATA-018` second half, landed with juniper-data#354). Generation runs **inside the request**. The previous default was `EQUITIES_DEFAULT_MAX_SYMBOLS = None` — all **503** bundled S&P 500 names, 18–34 minutes against a ~30 s client budget — and the only cut was a bare `ordered[: params.max_symbols]` that recorded nothing. #354 deletes that silent slice.

`equities_seq` reuses `EquitiesGenerator._resolve_symbols` and must therefore carry the same annotation. Inheriting the bound while dropping the record is the worse half to skip.

### Why symbols, not bytes

Call count is `O(symbols)`, not `O(rows)`. Horizon grows the Yahoo payload; it does not add requests. Measurement (`util/ad-hoc/2026-09-04_measure_equities_payloads.py`, shipped in #348):

| Request | Wire bytes | Wall time |
|---------|-----------:|----------:|
| 1 symbol × 26 years | 210 KB | ~2 s |
| Russell 3000 × 1 day | 92 KB | 1.7–3.2 h |

163× the payload cost 1.16× the time. A byte cap would admit the expensive request and refuse the cheap one.

**14 = 30 s ÷ 2.1 s per symbol** (`EQUITIES_DEFAULT_MAX_SYMBOLS` in `juniper_data/core/limits.py`). A second measurement implied ~7; the Overtoad took the optimistic end on 2026-09-04. `defaults.py` re-exports the constant so `api/settings.py` can import it without a generator-package cycle.

### Surfaces and precedence

Same privilege model as `csv_import`'s byte cap:

| Surface | Cap (`max_symbols`) | Truncation opt-in (`allow_truncation`) |
|---------|---------------------|----------------------------------------|
| Request params (`EquitiesParams`) | May only **lower** the deployment ceiling: `min(requested, deployment)` | Per-request **tri-state** — `true` / `false` / `null` (default) |
| Environment / `.env` | `JUNIPER_DATA_EQUITIES_MAX_SYMBOLS` — hard ceiling, `gt=0` | `JUNIPER_DATA_EQUITIES_ALLOW_TRUNCATION` — applies only when the request is `null` |
| Compiled default | **14** | request `null`; deployment `false` |

- **`max_symbols`:** omit the field (or send `None`) to inherit the deployment ceiling. That is **not** unbounded — a caller cannot raise the operator cap, including via `max_symbols=9999` or `max_symbols=None`. `Settings.equities_max_symbols` rejects non-positive values at boot (`gt=0`).
- **`allow_truncation`:** **tri-state** since APD-DATA-052, a logical **OR** before it. `true` opts in for this request; `false` refuses truncation for this request *even where the deployment enabled it*; `null` — the schema default, and what an omitted field means — defers to `JUNIPER_DATA_EQUITIES_ALLOW_TRUNCATION`. The Overtoad ruled that refusing partial data is a **caller** right, so the former "a client cannot opt *out* of the operator's choice" rule is reversed. See the `csv_import` section above for why this is not a privilege escalation while `max_symbols` still clamps, and why the stance rides in the value rather than in `model_fields_set`.
- **The flag governs two gates, and `false` closes both.** `_resolve_bounds` reads it for the symbol cap; `_resolve_incomplete_policy` reads it again as the gate on unresolvable-fundamentals rows. A caller sending `false` therefore reaches the spec's **option 3** — fail the load completely — on either trigger.

`_resolve_bounds` imports `get_settings` **inside the method**, not at module scope, so this generator does not join `csv_import`'s settings cycle.

### What `_resolve_symbols` does

1. If `params.symbols` is set: strip, uppercase, keep **caller order**. Unknown tickers get a CIK from SEC `company_tickers.json` (cached) or `cik=None`.
2. Else: bundled `generators/equities/sp500_constituents.csv` (**503** names), ordered by `sorted(constituents)` — alphabetical ticker, not market cap.
3. If `len(ordered) <= cap`: return the list, `truncation=None`.
4. Else if truncation is not allowed: raise `InputTooLargeError` (a `ValueError` subclass).
5. Else: keep the leading `cap` symbols and return a `build_truncation_meta(...)` descriptor (`records_imported=-1` until `generate()` fills the real row count).

The silent prefix slice is gone. Default `EquitiesParams()` against the bundled 503 names **refuses**.

`POST /v1/datasets` maps `InputTooLargeError` to **HTTP 422** with a string `detail` that names the actual count, the cap, and the remedy (`allow_truncation=true` or `JUNIPER_DATA_EQUITIES_ALLOW_TRUNCATION`). Schema 422s still carry a list; check the type before iterating. Subclassing `ValueError` is load-bearing: a missed catch lands on the app-level **400**, not a 500. `batch-create` reuses `create_dataset`, so the same 422 becomes the per-item `error` string.

### Permanent annotation

When a cut is authorised, the generator places the descriptor on the reserved `"truncation"` channel (`TRUNCATION_META_KEY`). The route pops it with `pop_truncation_meta` **before** checksum and NPZ persist — same discipline as `pop_scaling_meta`. `generate()` fills `records_imported` after conditioning (`len(full)` for `equities`; `X_full.shape[0]` for `equities_seq`), so it counts rows that survived, not `symbols × sessions`.

`DatasetMeta.truncation` (one shape for every generator):

| Field | Meaning |
|-------|---------|
| `None` | Complete. Absence, not `{}` — a reader tests the field's presence alone. |
| dict | Partial. Keys: `truncated` (`true`), `reason` (`universe_exceeded_symbol_cap`), `unit` (`symbols`), `cap`, `requested`, `imported`, `records_imported`. |

#354 also replaced the earlier byte-specific `cap_bytes` / `bytes_total` / `bytes_read` keys with this shared shape (`unit` is `bytes` or `symbols`). Unreleased-to-unreleased; no published artifact carries the old keys.

14 of 14 is complete (`truncation is None`). Which symbols survive is deterministic: sorted constituents, or the caller's own sequence. Dict-iteration / download-completion order must not change the prefix.

### Per-symbol work (cold cache)

For each remaining ticker, `_condition_one` does one `yf.download` (class shares mapped `BRK.B` → `BRK-B`) plus, if a CIK is known, 1–2 SEC GETs (`dei` then `us-gaap` shares-outstanding), spaced by `_SEC_MIN_INTERVAL = 0.12` s.

`use_cache` defaults `True` (`~/.cache/juniper_data/equities`, override `JUNIPER_DATA_EQUITIES_CACHE_DIR`). Yahoo is `download` only — not `Ticker.info`. Missing SEC facts under `fundamentals_fill="zero"` write `0.0`; the default is `"nan"` (since 2026-09-05), which leaves NaN. A later download failure still skips with a warning; only an empty conditioned set raises `ValueError`. Extra: `pip install "juniper-data[equities]"`; missing extra → `501`.

### Operator usage

```python
from juniper_data.generators.equities.params import EquitiesParams
from juniper_data.generators.equities.generator import EquitiesGenerator

# Default universe is 503 names — this 422s / raises InputTooLargeError.
# EquitiesParams()

# Explicit list under the cap: complete, no annotation.
EquitiesGenerator.generate(EquitiesParams(symbols=["AAPL", "MSFT"], start_date="2024-01-01", end_date="2024-06-01"))

# Authorised cut of the bundled snapshot: first 14 alphabetical tickers + meta.truncation.
EquitiesParams(allow_truncation=True)

# Tighten further (caller order, then prefix): AAPL, MSFT — not AMZN.
EquitiesParams(symbols=["AAPL", "MSFT", "AMZN"], max_symbols=2, allow_truncation=True)
```

Via `POST /v1/datasets`: `"generator": "equities"` / `"equities_seq"` with `"params": {"symbols": ["AAPL", "MSFT"]}` or `"params": {"allow_truncation": true}`. Deployment-wide: `JUNIPER_DATA_EQUITIES_MAX_SYMBOLS` / `JUNIPER_DATA_EQUITIES_ALLOW_TRUNCATION`.

### What not to do

- Do not add a byte cap to this generator. Wire size and wall time do not scale together.
- Do not treat omitted `symbols` / omitted `max_symbols` as an unbounded S&P 500 pull. The default universe is 503 names and **refuses**.
- Do not treat `max_symbols=None` as unbounded. It means "no request-side limit"; the deployment ceiling still applies.
- Do not let a request raise the deployment ceiling. The effective cap is `min(requested, deployment)`.
- Do not restore `ordered[: params.max_symbols]` without the refusal / annotation pair. Silence is the failure mode this bound was warned about.
- Do not default `allow_truncation` on.
- Do not leave `"truncation"` in the NPZ. Pop it before checksum.
- Do not store `{}` for "complete". `pop_truncation_meta` returns `None`.
- Do not add a second resolver in `equities_seq`. Inherit both the bound and the record.
- Do not assume the default-universe prefix is the largest names — it is alphabetical.
- Do not call `Ticker.info`. The Yahoo path is `yf.download` only.
- Do not take `total_shares == 0` as "the company has no shares" under `fundamentals_fill="zero"`.

### Pins (land with #354)

| Test | File | Guards |
|------|------|--------|
| `TestUniverseSymbolCap.test_oversized_universe_is_refused_by_default` | `tests/unit/test_equities_generator.py` | 40 names, no opt-in → `InputTooLargeError` (unit `symbols`, cap 14) |
| `test_opt_in_truncates_and_annotates` | same | Authorised cut writes `universe_exceeded_symbol_cap` + `imported == 14` |
| `test_the_kept_prefix_is_deterministic` | same | Reversed dict order still yields `sorted(universe)[:14]` |
| `test_request_cannot_RAISE_the_deployment_cap` | same | `max_symbols=9999` and `None` still clamp to 14 |
| `test_generate_puts_the_annotation_on_the_returned_arrays` | same | Channel key reaches `generate()` output; `records_imported` is a real row count |
| `test_generate_refuses_an_oversized_universe` | same | Refusal survives the full `generate()` path |
| `test_generate_omits_the_key_entirely_when_nothing_was_cut` | same | Under-cap has no `"truncation"` key |
| `test_default_cap_matches_the_measured_budget` | same | Constant stays 14; truncation default stays `false` |
| `util/ad-hoc/2026-09-04_apd_data_018_mutation_check.py` | ad-hoc | Mutation matrix spanning both generators |

`equities_seq` is covered by calling `EquitiesGenerator._resolve_symbols` and then attaching the same channel key. Re-measure with `util/ad-hoc/2026-09-04_measure_equities_payloads.py` before moving the constant. Keep SEC spacing at `_SEC_MIN_INTERVAL`. Full analysis: juniper-ml `notes/JUNIPER_2026-09-04_JUNIPER-DATA_EQUITIES-INGEST-SIZING-AND-FIELD-AVAILABILITY.md`.

---

## Equities Data Quality Annotation

`DatasetMeta.data_quality` is the permanent record of *what is wrong with what is present* for `equities` / `equities_seq` (APD-DATA-018 follow-up; W5.7 of juniper-ml `notes/JUNIPER_2026-10-03_JUNIPER-RECURRENCE_EQUITIES-END-TO-END-AUDIT-AND-DEVELOPMENT-PLAN.md` added the last two categories). It is **absent when nothing is wrong** — the same contract as `truncation` — so its presence alone answers "is anything degraded here". Built by `EquitiesGenerator._apply_incomplete_policy` through `build_data_quality_meta` (`juniper_data/core/limits.py`), popped from the arrays by the create route before checksum and persist.

| Key | Meaning |
|-----|---------|
| `complete` | Always `false` when the block exists. |
| `unrescued` | symbol → reason: no share count from any rescue path; `total_shares` / `market_cap` would be fabricated. Governs the fail / accept / drop gate. |
| `degraded` | symbol → source quality: a value WAS recovered, from a weaker source (`period_average`, `issued_includes_treasury`) or one that went `stale`. |
| `dropped_symbols` | symbol → reason (**W5.7, F-P5**): a resolved symbol that is **absent from the arrays** — its download raised (`conditioning failed: …`), returned nothing usable (`no usable price data in range`), or, for `equities_seq`, conditioned to too few rows for one window (`… need more than lookback+1=N: no window`; it stays in `ticker_vocab` with zero windows, so the code allocation and every existing `dataset_id`'s arrays are unchanged). |
| `actions_present` | symbol → bool (**W5.7, F-P8**), for every symbol in the arrays: whether the price response carried the `dividend` / `split_ratio` columns. yfinance adds both, zero-filled, under `actions=True`, so `false` is an **anomalous response** — or a cache file written from one — that the generator zero-filled with a WARNING. It cannot tell that from "no actions in range", so this is recorded, never refused. An artifact whose block has no `actions_present` key was minted before the field existed. |
| `rows_affected` | rows the `unrescued` symbols account for (`0` under `drop`, and for lost symbols, which are not in the dataset to be affected). |
| `policy` | `fail` / `accept` / `drop`, as resolved for this request. |

### A lost requested symbol is refused by default (W5.7, F-P5)

Both generators used to let the universe shrink in silence: a ticker whose download raised was logged at WARNING and skipped, one that returned nothing was logged at INFO and skipped, and the artifact was indistinguishable from a complete one. Now `EquitiesGenerator._condition_universe` (the one conditioning loop both generators share) records every lost ticker with its reason, and the gate treats it like an unrescued fundamental:

| Request | Gate shut (default) | Gate open (`allow_truncation=true` or `JUNIPER_DATA_EQUITIES_ALLOW_TRUNCATION`) |
|---------|---------------------|-----------------------------------------------------------------------------------|
| `symbols` named | **422** `IncompleteDataError` naming the symbols and reasons; `rows_affected` is 0 and the message offers only `allow_truncation` (there are no rows for `incomplete_rows` to accept or drop) | minted without them; `dropped_symbols` records each with its reason; WARNING |
| default universe | annotated, never refused — nothing was asked for by name | same |

A request every one of whose symbols is lost still fails with the older `No data could be retrieved` (400) before the policy runs. An unrescued fundamental and a lost symbol under the shut gate raise the fundamentals refusal (its remedy differs); the lost symbol is still in the log.

An explicit `allow_truncation=false` shuts this gate even where `JUNIPER_DATA_EQUITIES_ALLOW_TRUNCATION` is on. `incomplete_rows='drop'` does not reopen it: drop runs only after the gate is open, and a lost symbol has no rows to drop. The 422 body (`str(IncompleteDataError)`, which is what the create route echoes) names at most eight symbols — alphabetically, with reasons in the detail and an ellipsis on the `Affected` list. `IncompleteDataError.unrescued` still lists every one.

### The close guard (W5.7, F-P6)

`regression_target` `return` divides by `close` and `log_return` takes the log of the ratio, so a zero, negative or non-finite `close` / `next_close` yields ±Inf / NaN in `y_reg` — which the recurrence reader refuses as non-finite, but only after the artifact is minted and cached under its `dataset_id`. `EquitiesGenerator._check_return_target_inputs` runs per ticker before the target is computed and refuses with a **400** `ValueError` naming the symbol, the row count and the first offending session (`equities: AAPL has 2 row(s) with a non-positive or non-finite close (first 2008-05-21); regression_target='log_return' would be non-finite there`). `next_close` is not guarded: a zero price is then a value, not a divisor. This is a plain `ValueError`, not the 422 `IncompleteDataError` — a bad price is not caller-fixable by opting in.

### `dataset_id` is request-addressed (W5.7, F-P8)

`dataset_id` hashes the generator, its `VERSION` and the request params — never the arrays — so two mints of one id differ whenever the upstream response does. The 2026-10-05 consensus review (juniper-ml `notes/JUNIPER_2026-10-04_JUNIPER-RECURRENCE_EQUITIES-CV-BLOWUP-INVESTIGATION.md` §1.1) found a second mint of `equities_seq-6.0.0-15505731cba5b86d` 85 s after a complete one whose response had no action columns: all-zero `dividend`, no 2020-08-31 AAPL split, served as complete. The meta `checksum` **is** the content fingerprint (sha256 over an uncompressed `np.savez` of the arrays, sorted keys); a consumer that needs "the same data" compares checksums, not ids (see also § Conditional Requests above: the artifact is not content-addressed). Refusing a mint whose actions *may* be missing is a request-level choice the generator cannot make for the caller.

**`generator_version` is not bumped** (`equities` 5.0.0, `equities_seq` 6.0.0), as for W1.8: a refused request mints nothing, and every request that still mints emits the arrays it emitted before — the annotation and the WARNING are the only additions.

### Pins

| Test | File | Guards |
|------|------|--------|
| `TestActionColumns` (7) | `juniper_data/tests/unit/test_equities_producer_guards.py` | a mint without the action columns carries `actions_present: false` and a WARNING (both generators); a complete response carries no block and no WARNING; the zero-fill is byte-identical; every symbol is listed; the flag never trips the gate |
| `TestLostRequestedSymbols` (11) | same | refused by default (both generators; a `ValueError` subclass; `rows_affected` 0; no `fabricated` / `incomplete_rows` in the message); open gate mints, records the reason and warns; a conditioning exception records its text; the seq no-window loss is refused under the shut gate and the ticker keeps its vocab slot; the default universe is recorded, never refused; the deployment gate opens it; the fundamentals refusal takes precedence; all-lost is still `No data` |
| `TestCloseGuard` (11) | same | zero / negative / inf close under `return` and `log_return` refused naming ticker, count and first session (both generators); `next_close` unguarded; a plain `ValueError`, not the 422 |
| `TestDescriptorAndError` (6) | same | `build_data_quality_meta` is `None` only when every category is clean; the old callers' shape; `IncompleteDataError` wording follows `rows_affected` |
| `TestLostSymbolGate` (4) | `juniper_data/tests/unit/test_equities_lost_symbol_gate.py` | explicit `false` refuses a lost requested symbol on both generators when the deployment opted in, including with `incomplete_rows='drop'`; eight names fit in the 422 body and the ninth stays only on `unrescued` |
| `test_absent_action_columns_mean_zero_not_missing` | `juniper_data/tests/unit/test_equities_generator.py` | the zero-fill stays, now annotated |
| `test_unknown_symbol_skipped_not_fatal`, `test_generate_skips_ticker_whose_download_raises`, `test_generate_handles_ticker_with_no_data`, `test_generate_skips_ticker_shorter_than_lookback` | `test_equities_generator.py`, `test_equities_seq_generator.py` | the skip branches, reached with the gate open, record the loss |

The OHLCV fixtures in the equities test modules carry `Dividends` / `Stock Splits` (zero) columns — the real shape of a yfinance response under `actions=True` — so a fixture *without* them is the anomaly under test, not the baseline.

---

## Equities Sequence: Recurrence-Ready Parameters

`equities_seq` at its bare defaults produces windows juniper-recurrence refuses to train on. The request below is the documented **recurrence-ready bundle**:
work item W1.1(a) of juniper-ml `notes/JUNIPER_2026-10-03_JUNIPER-RECURRENCE_EQUITIES-END-TO-END-AUDIT-AND-DEVELOPMENT-PLAN.md`,
with the values fixed by the 2026-10-04 measurement in juniper-ml `notes/JUNIPER_2026-10-04_JUNIPER-RECURRENCE_EQUITIES-CV-BLOWUP-INVESTIGATION.md` §3.3.
It is a convention for callers, not a preset: the service applies none of it for you, and an omitted key falls back to the default in the table.

### Dataset half — `POST /v1/datasets`

```json
{"generator": "equities_seq", "params": {"symbols": ["AAPL"], "fundamentals_fill": "drop", "normalize_features": false, "regression_target": "log_return"}}
```

| Param | Bundle value | Default (`generators/equities/defaults.py`) | Allowed (`generators/equities/params.py`) |
|-------|--------------|---------------------------------------------|-------------------------------------------|
| `fundamentals_fill` | `"drop"` | `"nan"` (`EQUITIES_DEFAULT_FUNDAMENTALS_FILL`) | `"zero"`, `"nan"`, `"drop"` |
| `normalize_features` | `false` | `false` (`EQUITIES_DEFAULT_NORMALIZE_FEATURES`) | `true`, `false` |
| `regression_target` | `"log_return"` | `"next_close"` (`EQUITIES_DEFAULT_REGRESSION_TARGET`) | `"next_close"`, `"return"`, `"log_return"` |
| `symbols` | an explicit list, at most 14 names | `null`: the 503 bundled S&P 500 names, which the 14-symbol cap refuses | a list of tickers |

`normalize_features: false` restates the default. It hashes to the same `dataset_id` as omitting it, because the id hashes `params.model_dump()`, which fills defaults; it is written so the request says what it relies on.

**Why.** At the bare defaults (`fundamentals_fill="nan"`, `regression_target="next_close"`) columns 7, 8 and 14 of `X` (`total_shares`, `market_cap`, `days_since_report`) carry NaN
before each ticker's first SEC filing, which the recurrence service refuses as non-finite `X_train` (F-P1, juniper-data#409).
Producer normalisation is a convenience for the happy path, not a cross-validation control — it is fitted on the pooled `train` partition, and the walk-forward folds inside
that partition inherit its statistics (the plan's R4 note) — and the 2026-10-04 measurement gave no reason to enable it (RFF at ridge 1.0: aggregate cross-validated r² −0.115 raw against −0.142 normalised).

### Model half — the juniper-recurrence request

The bundle does not stop at the dataset. These four go in the juniper-recurrence `POST /v1/train` or `POST /v1/crossval` body (`TrainRequest` / `CrossValRequest` in `juniper_recurrence/schemas.py`):

```json
{"readout": "rff", "ridge": 1.0, "rff_features": 256, "rff_gamma": "median"}
```

| Field | Value | Why it is stated |
|-------|-------|------------------|
| `readout` | `"rff"` | Omitted, it is the linear rung at the service's `default_ridge` (0.0 by default): the configuration that blew up on this data (aggregate cross-validated r² −18,081 on 2026-10-03, −20,345 on 2026-10-04 — the class reproduces, the digits do not) |
| `ridge` | `1.0` | Omitted on the RFF rung, it is GCV, whose selected penalty sat at the grid's upper edge (1000) in 15 of the matrix's 20 GCV folds |
| `rff_features` | `256` | The RFF rung's default, stated so the request is self-describing |
| `rff_gamma` | `"median"` | The RFF rung's default, stated so the request is self-describing |

They are **not** juniper-data params. `EquitiesSeqParams` ignores keys it does not declare, so sending them to `POST /v1/datasets` does nothing, silently.

Two more things the bundle leaves to the caller:

- Under `fundamentals_fill="drop"`, keep `purchase_date` on or before `start_date`, or leave both at their defaults. A later purchase is refused (next subsection).
- Pin `start_date` and `end_date` when the artifact must be reproducible: `end_date` defaults to today, so the same params mint different data on different days.

### `cost_basis` under `fundamentals_fill="drop"` (W1.8)

Applies to `equities` and `equities_seq` alike: both condition rows through `EquitiesGenerator._condition_one`, and both emit `cost_basis` as feature column 9.

`cost_basis` is causal (APD-DATA-042): every row before the purchase session carries NaN, because no row may know a price from its own future.
`drop` used to remove only the rows lacking shares, so a `purchase_date` after `start_date` shipped NaN `cost_basis` in an artifact the caller had asked to be complete (plan finding F-P2).

This **applies the plan's recommended R3 pending the Overtoad's ruling** (alternatives: a documented finite sentinel; dropping rows without refusing):

| Request under `drop` | Outcome |
|----------------------|---------|
| `purchase_date` after `start_date`, at least one weekday apart | **400** `Invalid parameters: …`, naming both dates and the fill mode |
| `purchase_date` on or before `start_date`, or only a weekend between them | Accepted; every emitted row carries a finite `cost_basis` |
| A pre-purchase row arrives anyway (a provider row dated on a weekend, or before `start_date`) | Dropped exactly like a row without shares, with a `WARNING` naming the count |

- **Where the refusal lives.** In `EquitiesParams._validate`, which the create route runs **before** it hashes the `dataset_id` and looks it up.
  An artifact minted before the rule existed therefore cannot answer a request the rule now refuses; a refusal raised from `generate()` would run only on a cache miss.
  It is the 400 of APD-DATA-014 (schema-valid, semantically wrong for this generator), the status the generator's other cross-field refusals already return, and it costs no download.
- **"After" counts weekdays.** The defaults are `start_date="2000-01-01"`, a Saturday, and `purchase_date="2000-01-03"`, the Monday that opens that window.
  A calendar-day comparison would refuse the defaults themselves, and with them juniper-canopy's two equities registry seeds and the bundle above, all of which send `drop` with the default dates.
- **Exchange holidays are not modelled.** A start on a weekday holiday with a purchase on the next session (`2008-01-01` → `2008-01-02`) is refused. Set `purchase_date` to `start_date`; the basis is the same.
- **`nan` and `zero` are unchanged.** A later purchase is accepted and the rows before it are emitted with a NaN `cost_basis`. Zero-fill does not reach `cost_basis`: 0.0 is a price a consumer would divide by.
- **`generator_version` is unchanged** (`equities` 5.0.0, `equities_seq` 6.0.0). Why `equities_seq` is 6.0.0 is [equities_seq Declared Regression](#equities_seq-declared-regression). A refused request mints nothing and is refused before the cache lookup.
  A request that still mints has no weekday between `start_date` and `purchase_date`, so its frame holds a pre-purchase row only if the provider returns one dated on a weekend or before `start_date`.
  None of the 3,193,942 rows in the 556 OHLCV files of the development host's download cache is either, so every still-mintable request emits the arrays it emitted before, under the id it had before.

Pins: `TestCostBasisUnderDrop` in `tests/unit/test_equities_generator.py`; `test_create_dataset_refuses_drop_with_a_later_purchase_before_the_cache` in `tests/unit/test_api_routes.py`;
`TestRecurrenceReadyBundle` in `tests/unit/test_equities_seq_generator.py`.

---

## equities_seq Feature Set

`EquitiesSeqParams.feature_set` (juniper-data#560) chooses the columns of `X`. It is R4 of juniper-ml's LMU equities skill study
(`notes/JUNIPER_2026-12-01_JUNIPER-RECURRENCE_LMU-EQUITIES-SKILL-STUDY.md`, D and F.1). There, log returns and the log high/low range in place of the levels took the linear/GCV readout's
mean cross-validated r² on the absolute next-day return from −0.934 (positive on 1 of 12 development datasets) to +0.077 (positive on 12 of 12). On the return target they cut the
variance and gave no skill (D). Flat `equities` has no feature set.

| `feature_set` | Columns of `X`, in order | Defined in `generators/equities/defaults.py` |
|---------------|--------------------------|----------------------------------------------|
| `"levels"` (default) | the 15 level features | `EQUITIES_FEATURE_COLUMNS` |
| `"log_return_range"` | `log_return`, `log_range` | `EQUITIES_SEQ_LOG_RETURN_RANGE_COLUMNS` |

- **`log_return`** is ln(close_t / close_{t−1}), where t−1 is the previous row of the ticker's conditioned series. It spans the session gap, and a row has the same value in every window that holds it. A ticker's first row has no previous close and uses its own open, ln(close_0 / open_0).
  Under `fundamentals_fill="drop"` that is the first row the drop KEPT: the download held the previous session's close, so this one value per ticker is intraday,
  and the same session's `log_return` differs from a `"nan"` or `"zero"` request's. `test_under_drop_the_first_kept_row_uses_its_open` pins it.
  `close` is split-adjusted and not dividend-adjusted, so this is a price return, not a total return: on an ex-dividend date it is lower than the total return by about the dividend yield, D / close_{t−1}.
- **`log_range`** is ln(high_t / low_t).
- Both are computed in float64 from the conditioned frame and cast to the contract's float32 (`EquitiesSeqGenerator._log_return_range_features`).

**Only the columns change.** Neither the rows nor the windows read the feature set: two requests that differ only in `feature_set` return the same `date`, `dt`, `target_dt`, `window_end_date`, `ticker_code`, `observed_mask`, `y` and `y_reg`, and the same `ticker_vocab`.
So they are a like-for-like comparison. The fundamentals options (`fundamentals_fill`, `incomplete_rows`, `allow_truncation`) still decide which rows and tickers exist, although neither column reads a fundamental:
an unrescued ticker is refused under the shut gate exactly as under `"levels"`. `X` itself carries none of the NaN that columns 7, 8 and 14 hold at the bare defaults.

**The `dataset_id` of a default request is unchanged.** The id hashes `params.model_dump()`, and a dump fills Field defaults, so a new field with a default would have moved every `equities_seq` id
and re-minted every cached artifact on its next request (from a fresh download, unless the raw download cache holds that ticker and date range). `EquitiesSeqParams._omit_default_feature_set` (a wrap `model_serializer`) leaves `feature_set` out of the dump while it holds `"levels"`.
A request that omits it or states `"levels"` keeps its id and its stored `meta.params`, which `TestTheDefaultIsUnchanged` pins against ids computed before the field existed.
An opt-in request dumps the field, so it hashes to an id of its own and its `meta.params.feature_set` records the choice. `generator_version` stays `6.0.0`.

| Request | Outcome |
|---------|---------|
| `"log_return_range"` with `normalize_features: true` | **400** `Invalid parameters: …`, decided in the params model before the cache: min-max scaling would move a zero return off zero |
| `"log_return_range"`, a ticker with a non-positive or non-finite `close`, `high` or `low` on any row, or `open` on its first | **400** with the generic detail `Invalid request parameters` (the app's `ValueError` handler does not echo it); the `ValueError` names the ticker, the row count and the first such session in the server's DEBUG log only. `batch-create` reports `Dataset creation failed (ref: …)` |
| `feature_set` sent to a deployment older than the field | Ignored, as is any key `EquitiesSeqParams` does not declare: the artifact has the 15 levels. Check `meta.n_features` is `2` |

**Against the study's prototype.** The columns agree with the harness's `ret_range` (juniper-ml `util/ad-hoc/2026-12-01_lmu_equities_harness.py`, `transform_features`) on every step of a window but the first, to float32 rounding: the prototype takes the logs of the float32 levels artifact's prices, the generator those of the float64 conditioned frame (they differ by up to about 1e-7; the prototype also maps a non-positive price to 0 where the generator refuses).
The prototype saw only the window, so on a window's first step it used that row's own open as the previous close (an intraday return). The generator has the previous session and uses its close.

Pins: `tests/unit/test_equities_seq_feature_set.py`.

---

## equities_seq Declared Regression

`equities_seq` is `task_type="regression"` at `generator_version` **6.0.0** (X8, #437, Overtoad ruling 2026-09-24). Flat `equities` stays `task_type="classification"` at **5.0.0**.

This is on `main` only: #437 merged after `v0.16.0` was tagged (`CHANGELOG.md` records it under `[Unreleased]`). The 0.16.0 wheel and image still serve `equities_seq` at 5.0.0 with `classification` meta, so a create against them resolves under `equities_seq-5.0.0-`.

Both generators emit two targets. `y_{split}` is a one-hot next-day direction. `y_reg_{split}` is the next-day close, or the return / log return selected by `regression_target`. The registry has no task type that means both. `POST /v1/datasets` copies `GENERATOR_REGISTRY[name]["task_type"]` onto `DatasetMeta` and passes that string to `compute_shape_meta`. Only `"classification"` fills `n_classes` and `class_distribution`.

| Field | `equities` 5.0.0 | `equities_seq` 6.0.0 |
|-------|------------------|----------------------|
| `meta.task_type` | `"classification"` | `"regression"` |
| `meta.n_classes` | `2` | `null` |
| `meta.class_distribution` | counts from `argmax` over `y` | `null` |
| Arrays | one-hot `y_*` plus `y_reg_*` | the same targets, with `X` windowed to `(W, L, F)` |

`n_features` stays `X`'s trailing axis. Sequence fields (`sequence`, `lookback`, `time_unit="calendar_days"`) are unchanged.

`GET /v1/generators` does not carry the label. `GeneratorInfo` is `name`, `version`, `description`, `available`, `install_hint`, and `schema`. The listing does show `version`: `6.0.0` on `equities_seq`, `5.0.0` on `equities`.

### Why the id moved

`generate_dataset_id` hashes the generator name, the registry version, and `params.model_dump()`. The id string is `{generator}-{version}-{hash[:16]}`. Meta is not an input. When `store.get_meta` finds that id, the route returns the stored `DatasetMeta` and skips `generate()`.

A current create resolves under the prefix `equities_seq-6.0.0-`. An artifact stored as `equities_seq-5.0.0-…` keeps the classification meta it was written with (`n_classes` 2). That id is a different resource; fetching it still returns the old meta.

`seed` defaults to `DEFAULT_GENERATOR_SEED` (fallback 42, override `JUNIPER_DATA_DEFAULT_GENERATOR_SEED`). The temporal split does not use it, and `model_dump()` still includes it, so an omitted seed produces a stable id. An explicit `"seed": null` mixes in a per-call nonce (`dataset_id.py`), and that request misses the cache.

### What not to do

- Do not read `n_classes: null` as "no direction target". `y_*` is still the one-hot direction. The registry comment records that the LMU reads `y_reg_*`.
- Do not relabel flat `equities`. The ruling named `equities_seq`. Classification meta is what keeps its `n_classes` at 2.
- Do not read `task_type` from `GET /v1/generators`. That payload has no such field; the dataset's `meta.task_type` does.
- Do not change the registry label without a `VERSION` bump. The id does not hash meta, so the previous id keeps serving the previous meta. That is the `arc_agi` #402 / #427 precedent this bump follows.

### Pins

`juniper_data/tests/unit/test_equities_seq_task_type.py` (`TestX8EquitiesSeqIsRegression`, `TestX8MovedTheVersion`).

---

## Sequence Windowing

Six generators emit 3-D windows from `juniper_data/generators/_sequence.py`. Each window is built from **one series**, and the split follows the **target time**. Together those two choices keep a window from splicing two entities, and keep a train target from landing on or after the validation cut. `juniper_data/tests/unit/test_sequence_windowing_leakage.py` pins both, plus monotone Δt, optional embargo, and a strictly positive horizon (I1–I5).

| Generator | Windower | Time | Target `y` |
|-----------|----------|------|------------|
| `multi_sine`, `mackey_glass`, `ar_p` | `window_regular_series` via `build_sequence_arrays` | constant `sample_dt` (`time_unit` `"steps"`) | the series value `horizon` steps after the window end |
| `irregular_sine` | `window_timed_series` | gaps of `sample_dt * U[1 - jitter, 1 + jitter]` | the same forecast step; `target_dt` varies |
| `delay_product` | `window_timed_series`, then `y` is replaced | same jitter as `irregular_sine` | in-window product `x(t−τ₁)·x(t−τ₂)`. `lag1` and `lag2` must be `< lookback`. `horizon` only places the window |
| `equities_seq` | `window_one_ticker`, one ticker at a time | calendar days between trading sessions (`time_unit` `"calendar_days"`) | next session's one-hot direction, with the regression target in `y_reg`. Lookback default **64** |

The five synthetics are numpy-only (`task_type` `"regression"`, generator **3.0.0**). `equities_seq` needs the `equities` extra and is generator **6.0.0**. Flat `equities` does not window.

### Arrays

Synthetic keys, each with `_train`, `_val`, and `_test`: `X` `(W, L, F)` float32, `y` `(W, F)` float32, `dt` `(W, L)` float32, `target_dt` `(W,)` float32, `observed_mask` `(W, L)` uint8. There is no `*_full` key. `dt[:, 0]` is 0; every later step is the elapsed time since the previous step (`sample_dt` on a regular series, the within-window gap on an irregular one). `observed_mask` is all ones: irregularity is in `dt`. `scaling` (`"identity"` or `"standardize"`, default `"identity"`) is advisory metadata popped before the NPZ is written. `"standardize"` is fit on the train split only. The stored arrays stay raw.

`equities_seq` adds `y_reg`, `date`, `window_end_date`, and `ticker_code` on each split, plus a `ticker_vocab` array of symbol strings. `F` is 15 (`EQUITIES_FEATURE_COLUMNS`).

### How a window is assigned

A window ending at index `i` uses steps `[i - lookback + 1 .. i]`.

Synthetics predict index `i + horizon`. `horizon` is at least 1. The window count is `W = n_steps - lookback - horizon + 1`. `SyntheticSequenceParams` refuses `W < 3` and refuses `train_ratio + val_ratio >= 1`, so train, validation, and test each receive windows. `POST /v1/datasets` turns that rejection into **400** with `detail` `Invalid parameters: …` (the message names `n_steps`, `lookback`, and `horizon`, or the two ratios). Defaults are `n_steps` 2000, `lookback` 32, `horizon` 1, `sample_dt` 1, `train_ratio` 0.8, `val_ratio` 0.1, `seed` 0. `temporal_split_indices` cuts that window list in time order: the earliest `train_ratio` are train, the next `val_ratio` are validation, and the remainder is test. Every train target precedes every validation target, which precedes every test target. Adjacent windows still share steps; the regular and timed windowers have no embargo flag.

`equities_seq` cuts each ticker's **rows** with the same helper, then assigns each window by its **target date**: train when that date's ordinal is strictly before the train/val cut, validation until the val/test cut, otherwise test. The call leaves `embargo` at its default, `false`. Passing `embargo=True` to `window_one_ticker` drops a validation or test window whose first step falls before the cut in front of that split. The registered generator does not pass it. A ticker with `n_rows <= lookback + 1` contributes no windows; under the shut gate a **requested** symbol in that state is **422** `IncompleteDataError`, and under the open gate it is recorded on `data_quality.dropped_symbols`. See [Equities Data Quality Annotation](#equities-data-quality-annotation).

```bash
curl -X POST http://localhost:8100/v1/datasets \
  -H "Content-Type: application/json" \
  -d '{"generator":"multi_sine","params":{"n_steps":64,"lookback":8,"horizon":1,"seed":0}}'
```

`W = 64 - 8 - 1 + 1 = 56`.

### Constraints

- Window one series, then assign the window by its target time. A concat-then-slide across entities both splices series and can put a train target on the wrong side of the cut.
- Keep `horizon >= 1`. The synthetic field is `ge=1`, and `window_regular_series` / `window_timed_series` raise `ValueError` below that.
- Keep `delay_product` lags inside the window (`lag < lookback`). A lag on the window edge is **400** `Invalid parameters: lag1=… must be < lookback=…`.
- Read `delay_product`'s `y` as the in-window product. The forecast value `window_timed_series` wrote is overwritten from that split's own `X`.
- Take `n_features` from `X.shape[-1]`, including an empty train split. See [Empty-Train Shape Metadata](#empty-train-shape-metadata).

### Pins

`juniper_data/tests/unit/test_sequence_windowing_leakage.py` (I1–I5 on `window_one_ticker`; the regular and timed siblings beside it). Shape pins: `test_multi_sine_generator.py`, `test_ar_p_generator.py`, `test_delay_product_generator.py`.

---

## ARC-AGI Artifacts

A fresh `POST /v1/datasets` with `"generator": "arc_agi"` mints `generator_version` **4.0.0**, so the id starts `arc_agi-4.0.0-`. Two facts about that artifact are easy to misread, and the artifacts it replaced are still on disk.

### `task_ids` loads without pickle

`task_ids` is one fixed-width unicode array (`np.str_`, `dtype.kind == "U"`), never `dtype=object`. `np.savez` pickles an object array. juniper-data-client's `download_artifact_npz` materialises every key with numpy's default `allow_pickle=False`, so one object array used to fail the whole download:

```text
ValueError: Object arrays cannot be loaded when allow_pickle=False
```

The array is not split per partition. It is passed through `partition_and_assemble` as an extra, so it takes the same shuffle and the same cut as the rows. `task_ids[i]` names the task of row `i` of `concatenate([X_train, X_val, X_test])`.

| Id at the source | Stored text |
|------------------|-------------|
| Local JSON file | The filename stem (`_load_json_dir` overwrites `task_id`) |
| Hub row with no `task_id` key | `task_{n}`, the index while the split is loaded |
| Present JSON `null` | `"unknown"`. `str(None)` would be `"None"`, which collides with a task of that name |
| Any other value | `str(value)` (an int `7` is `"7"`) |

The Hub source is `lordspline/arc-agi`, split `training` (there is no `train` split). When that dataset declares columns and `train` or `test` is absent, generation raises `RuntimeError` instead of emitting an empty artifact. Zero usable grid pairs is the same error; an empty dataset is not persisted.

### `task_type` is `structured`

The registry declares `structured` (`core.meta.TASK_TYPE_STRUCTURED`). `compute_shape_meta` fills `n_classes` and `class_distribution` only for `classification`, so both are **null** on a 4.0.0 artifact. `GET /v1/generators` does not return `task_type` — `GeneratorInfo` carries name, version, description, availability, install hint, and the parameter schema. The stored dataset meta does.

`y_*` is the padded **output grid**, the same shape as `X_*`, not a class label. Defaults are `flatten_pairs=true`, `pad_to=30`, `pad_value=-1`, so both are `(n, 900)`. Cells are ARC colors 0–9, with `-1` in the pad. Declared `classification`, that 900-wide `y` was argmax'd into a fabricated `n_classes = 900` over grid-cell positions. With `flatten_pairs=false` both stay `(n, 30, 30)`, and `n_features` is the trailing axis (30), not 900.

### Why the id moved

The dataset id hashes the generator version. It does not hash the meta or the array dtypes. #402 had already switched `task_type` from `classification` to `structured` without a bump, so a cached artifact kept serving the fabricated class meta under the id a new request resolved to. The same id also kept serving the pickled `task_ids`. **4.0.0** moves the id, the same way the equities `5.0.0` correction did. It stays clear of the minor bump reserved for the first partition-provenance block, so a later `4.1.0` can carry one.

Stored `arc_agi-3.0.0-*` artifacts are not rewritten. A generate on 0.16.0 or later never reuses one. They stay reachable by that id, in listings, and through `GET /v1/datasets/latest?name=` and `/versions` when one is a name's newest version. Loading one still needs pickle. Delete them when nothing still names them.

### A legacy artifact misses the cache, loudly once

`CachedDatasetStore.get_artifact_bytes` reloads the primary bytes with `np.load` (default `allow_pickle=False`) to fill the cache. A `3.0.0` artifact fails that load. The read still returns the primary bytes.

The first failure for an id is a `WARNING` with its traceback; a repeat of that id is `DEBUG`. The store remembers up to **1,024** warned ids (`_POPULATION_WARNING_ID_LIMIT`). The first new id past that bound logs one more `WARNING`, which says later new ids are `DEBUG`, and is not itself remembered. After that announcement, every id not already in the set logs at `DEBUG`. The set is in-process.

Pins: `TestArcAgiTaskIdsLoadWithoutPickle` in `tests/unit/test_arc_agi_generator.py`; `test_artifacts_load_without_pickle.py` (every registered generator, offline, `allow_pickle=False`; the equities pair skips locally when the extra is missing and fails in CI if it is); `TestCachedDatasetStore` population cases in `tests/unit/test_cached_store.py`.

---

## CI/CD Pipeline Reference

Relocated verbatim from `AGENTS.md` (P3 of the shared-session-memory plan) so it is read on demand rather than loaded into every session.

### GitHub Actions Workflows

All 14 files in `.github/workflows/`, counted on `main` at `35658ff3` (2026-10-27). **Workflow** is the `name:` the Actions tab shows. **Required contexts** are the status checks ruleset `juniper-data-rules` (id `14748749`) requires on `~DEFAULT_BRANCH`. Requiring a check is a ruleset property, not a workflow one, so a check that no ruleset names can go red without blocking a merge. Re-read the ruleset with the command under [Sequence Safety (required check)](#sequence-safety-required-check) when it and this table disagree.

| Workflow | File | Triggers | Purpose | Required contexts |
|----------|------|----------|---------|-------------------|
| **CI/CD Pipeline** | `ci.yml` | Push to `main` / `develop`; PR into `main` / `develop`; `repository_dispatch` `data-client-updated` (juniper-data-client's CI sends it after a push to its `main`); daily schedule (06:00 UTC); manual | Pre-commit (ruff, mypy, bandit, yamllint and more) on 3.12-3.14; unit tests with the coverage gates on Ubuntu 3.12-3.14 and macOS 3.12, plus an informational Ubuntu 3.15 leg that is not required; build; dependency docs; integration tests; Gitleaks, Bandit SARIF and pip-audit; lockfile freshness; Docker build and smoke test; Documentation Links (link check, workflow script paths, AGENTS.md version and header); async-route audit; memory budget; Quality Gate; slow tests on scheduled and manual runs. See the notes below the table | 18, plus `Bandit` from code scanning (listed below the table). `Build Notification` is not required |
| **CodeQL Analysis** | `codeql.yml` | Push to `main` / `develop`; PR into `main`; weekly schedule (Monday 06:00 UTC) | CodeQL for Python with the `+security-and-quality` queries | `Analyze (python)`. The `CodeQL` check run that code scanning posts is not a required context; the ruleset's `code_scanning` rule covers the alerts instead |
| **Scheduled Security Scan** | `security-scan.yml` | Weekly schedule (Monday 06:00 UTC); manual | Bandit over `juniper_data` (tests excluded): a SARIF report kept only as the `security-reports` run artifact (nothing is uploaded to code scanning), then a second pass at medium severity and confidence that fails the job on any finding; `pip-audit --strict --desc on` over a `.[all]` install. No Gitleaks. The pull-request Gitleaks, Bandit SARIF and pip-audit lane is `ci.yml`'s `Security Scans` | None |
| **Publish to PyPI** | `publish.yml` | GitHub release `published`; manual (`workflow_dispatch` from a release tag with `republish_from_testpypi`: republish only) | `Build and Validate` builds once and records `SHA256SUMS`; TestPyPI (`testpypi` environment) takes that artifact, its JSON must list exactly those sha256, and an install check follows, in a job of its own that cannot mint a credential; then PyPI (`pypi` environment: the Overtoad's review plus a 5-minute wait) takes the same artifact after TestPyPI's JSON is checked again, and PyPI's JSON is checked. Both by Trusted Publishing (OIDC). Then [notify consumers](#consumer-release-notification). The dispatch republishes TestPyPI's files, once the release run passed both TestPyPI jobs: [Recovering a release that did not reach PyPI](ci_cd/CICD_MANUAL.md#recovering-a-release-that-did-not-reach-pypi) | None |
| **Notify consumers of a release** | `notify-consumers.yml` | `workflow_call` from `publish.yml` after the `pypi` job; manual re-send (`workflow_dispatch`, `version` input) | `repository_dispatch` `juniper-data-published` to `juniper-recurrence`, then wait until a run starts there | None |
| **Publish Container Image** | `publish-image.yml` | GitHub release `published` (a tag not starting with `v` skips the build); PR touching image inputs (build-only); manual (`push` input, default false) | GHCR multi-arch image (amd64 + arm64). Before any tag: CPU-only (`EXPECT_TORCH=absent`), credential scan, and the [serve-and-version gate](#image-serve-and-version-gate) | None. Its pull-request `Build linux/amd64` and `Build linux/arm64` runs are not required; the required Docker check is `ci.yml`'s `Docker Build & Smoke Test` |
| **Update Lockfile (Dependabot)** | `lockfile-update.yml` | Push to `dependabot/pip/**` by `dependabot[bot]`; PR when `pyproject.toml` changes (same repo, head not `release/**`) | `--upgrade` compile of `requirements.lock` (`api`, `observability`, `mnist`, `equities`), committed through the GraphQL API so GitHub signs it. Conf-only grouped bumps still qualify. A Dependabot run without `CROSS_REPO_DISPATCH_TOKEN` in the Dependabot secret store skips green with a notice, and any other run without it fails | None. The required `Lockfile Freshness` is `ci.yml`'s |
| **Sequence Safety** | `sequence-safety.yml` | PR into `main` / `develop` | Per-PR symbol-loss + docs-deletion screens via `juniper-ci-tools` (`--scope 'juniper_data/**'`). Absent from the Quality Gate `needs:`, so a green Quality Gate alone does not make a PR mergeable. See [Sequence Safety (required check)](#sequence-safety-required-check) | `Sequence Safety` |
| **PR Base-Branch Guard** | `pr-base-branch-guard.yml` | PR `opened`, `reopened`, `edited`, `synchronize`, `labeled` or `unlabeled`, into any base; `merge_group` | Fails a PR whose base is not the default branch; the `stacked-pr` label turns the failure into a warning. On a PR into a feature branch, which no ruleset governs, it is the one check that always runs. See [PR base-branch guard (required check)](#pr-base-branch-guard-required-check) | `Guard PR base branch` |
| **AGENTS.md Date Check** | `agents-md-touch-up.yml` | PR `opened`, `reopened` or `synchronize` that changes `AGENTS.md` | Fails when `AGENTS.md`'s `**Last Updated**:` is not a `YYYY-MM-DD` date, is in the future, or was not changed by the PR (unless it already reads today's UTC date). It only verifies; it never commits | None, so a red run does not block a merge |
| **Post-Merge Main Verification** | `main-verify.yml` | Push to `main`; manual | Bypass-proof post-merge compositional-loss net (screens-only) over a catch-up base. Not a PR status check: it runs after the merge, so a finding cannot block it; the run goes red and upserts a stable-title failure issue | None |
| **Scheduled Tests** | `scheduled-tests.yml` | Daily schedule (06:00 UTC); manual | `pytest -m "slow or integration or performance"` on 3.12, 3.13 and 3.14, plus an informational 3.15 leg (`continue-on-error`), over a `.[all]` install, with JUnit XML artifacts. `performance` selects the 41 benchmarks in `juniper_data/tests/performance/`, untimed (`--benchmark-disable` in `addopts`): each benchmarked function runs once, so the lane catches a benchmark that breaks, not one that slows down | None. The required `Slow Tests` and `Integration Tests` are `ci.yml`'s jobs |
| **PR Budget Alarm** | `pr-budget-alarm.yml` | Daily schedule (14:00 UTC); manual | Report-only count of open PRs, in total and on `cursor/` branches, against `PR_BUDGET_WARN` / `PR_BUDGET_ALARM` (defaults 15 / 30; neither repository variable is set). A breach is a green run. No `SLACK_WEBHOOK_URL` secret is set, so a breach is a `::warning::` annotation, not a Slack message | None. It never runs on a PR |
| **Claude Code** | `claude.yml` | Issue comment, review comment, submitted review, issue opened/assigned; the job runs only when the text mentions `@claude` | `@claude` assistant. Contract: [Claude Code Workflow](ci_cd/CICD_REFERENCE.md#claude-code-workflow) | None |

The 22 required contexts, by source (ruleset read on 2026-10-27):

- `ci.yml` (18): `Pre-commit (Python 3.12)`, `Pre-commit (Python 3.13)`, `Pre-commit (Python 3.14)`, `Unit Tests + Coverage (Python 3.12 on ubuntu-latest)`, `Unit Tests + Coverage (Python 3.13 on ubuntu-latest)`, `Unit Tests + Coverage (Python 3.14 on ubuntu-latest)`, `Unit Tests + Coverage (Python 3.12 on macos-latest)`, `Documentation Links`, `Async-route audit (BUG-JD-10 class)`, `Build Package`, `Dependency Documentation`, `Integration Tests`, `Security Scans`, `Lockfile Freshness`, `Docker Build & Smoke Test`, `Memory Budget`, `Quality Gate`, `Slow Tests`.
- Code scanning (1): `Bandit`, posted by GitHub Advanced Security, not by an Actions job.
- `codeql.yml` (1): `Analyze (python)`.
- `sequence-safety.yml` (1): `Sequence Safety`.
- `pr-base-branch-guard.yml` (1): `Guard PR base branch`.

`Unit Tests + Coverage (Python 3.15 on ubuntu-latest)` is deliberately not among them. The Python 3.15 leg is informational until 3.15 becomes a required version: its `include` entry sets `experimental: true`, so the job's `continue-on-error` keeps a failure there from failing `unit-tests` or the Quality Gate.

Notes on `ci.yml`:

- **`Documentation Links` is four commands.** `juniper-check-doc-links` (with the exclude list), then `juniper-lint-workflow-paths`, `juniper-lint-agents-md-version`, and `juniper-lint-agents-md-header` with no arguments. Pre-commit runs only the link check. The header lint checks that `**Last Updated**:` matches `YYYY-MM-DD`. Comparing that date with today, and refusing a pull request that edits `AGENTS.md` without changing the line, is `agents-md-touch-up.yml`. That workflow verifies and never commits, and it is not a required context. Contract: [Job: docs](ci_cd/CICD_MANUAL.md#job-docs).
- **Not every required job runs on every event.** `Slow Tests` runs only on `schedule` and `workflow_dispatch`, so a pull request reports it `skipped`, and a skipped required check counts as passing. Where it runs, pytest's exit status is the job's: a failing slow test fails it, and so does a run that selects no test (pytest exit 5, with an `::error` annotation naming it), because a lane that runs nothing must not pass. The call used to end `|| echo "No slow tests found"`, which made the job unable to fail. The 2026-10-29 scheduled run selected 15 of 2,511 tests (`15 passed, 2496 deselected`). `Memory Budget` runs only on `pull_request`: its `merge_group` arm cannot fire, because this workflow declares no `merge_group` trigger. `Integration Tests` and `Docker Build & Smoke Test` run on pull requests and on runs whose ref is `main` or `develop`.
- **The Quality Gate is one required context of 22.** Its `needs:` holds nine jobs. `Async-route audit (BUG-JD-10 class)`, `Memory Budget` and `Slow Tests` sit outside it and are required in their own right, like `Sequence Safety`.
- **`Bandit` comes from the SARIF upload.** Code scanning posts it after it processes the SARIF that `Security Scans` uploads. On a pull request the upload step always runs and is not `continue-on-error`, so a failed upload, or a missing SARIF, turns `Security Scans` red with the cause in the step log, instead of leaving the PR waiting for a `Bandit` context that never posts (Overtoad ruling 2026-10-30, after juniper-cascor#735). On every other event the step keeps its old tolerance: it is skipped when there is no SARIF, and a failed upload leaves the job green, so there a green `Security Scans` does not show that the upload landed. The ruleset's `code_scanning` rule covers Bandit and CodeQL alerts (alerts at `errors`, security alerts at `high_or_higher`).
- **A dispatch cancels a push run on `main`.** Runs of this workflow share one concurrency group per ref (`ci-${{ github.ref }}`, `cancel-in-progress: true`). A `data-client-updated` dispatch runs on `main`'s ref, so it cancels an in-flight push run there, and the dispatch run tests the same `main` commit (measured 2026-10-27 at `35658ff3` and `8499cab0`).
- **The Codecov upload carries a token, on runs Dependabot triggers too.** The Python 3.14 leg uploads `reports/coverage.xml` with `token: ${{ secrets.CODECOV_TOKEN }}`. The Overtoad added the `CODECOV_TOKEN` Actions secret on 2026-10-29 (22:15:30 UTC). A run that Dependabot triggers reads only the Dependabot secret store, which holds `CODECOV_TOKEN` since 2026-11-04 (11:18:44 UTC), so those runs uploaded tokenless until then. One since: run 47920551710 (2026-12-07), whose Python 3.14 job logged `Secret source: Dependabot`, `Token set from input` and `Token length: 36`, and queued its upload. Before the Actions secret existed every upload was tokenless: from 2026-07-30 (the oldest log GitHub keeps) to 2026-10-27 22:51 UTC Codecov rejected each one with `Token required - not valid tokenless upload`, and from 23:47 UTC that day it accepted them, with nothing changed in this repository. `fail_ci_if_error: false` keeps the step green either way and it posts no annotation, so it gates nothing. Only the step log shows what happened: the action logs `Token set from input` when it has a token, and its wrapper logs `Token length: 0` when it does not. The job's own coverage gates do not depend on it.

### TestPyPI install check

`publish.yml`'s `verify-testpypi-install` job, `Verify the TestPyPI install`, runs `Verify TestPyPI install` after the `testpypi` job, whose `Verify TestPyPI serves exactly these files` has matched TestPyPI's files to the sha256 the build recorded (ruling 2 of 2026-11-16). The job holds `contents: read` alone, with no environment and no `id-token`, so nothing it installs or runs can mint a credential, and it checks nothing out. The production `pypi` job needs both jobs. The step names no `shell:` and no `continue-on-error`.

The step reads the release tag through its `env`, `RELEASE_TAG`, so no expression is pasted into the script, and strips one leading `v`. It runs from `$RUNNER_TEMP`, outside any checkout: `python -c` puts its working directory first on `sys.path`, and this repository's root holds `juniper_data/`. Its commands, the pip line joined and the retry's message left out (the workflow is the source; `juniper_data/tests/unit/test_publish_one_artifact.py` pins it line by line):

```bash
cd "${RUNNER_TEMP}"
VERSION="${RELEASE_TAG#v}"
sleep 30
for attempt in 1 2 3 4 5; do
  if pip install --no-deps --index-url https://test.pypi.org/simple/ "juniper-data==${VERSION}"; then
    break
  fi
  if [ "${attempt}" -eq 5 ]; then
    echo "::error::juniper-data ${VERSION} is not installable from TestPyPI after 5 tries (index lag?): Re-run failed jobs; a real failure repeats"
    exit 1
  fi
  sleep 10
done
python -c "import importlib.metadata as m, importlib.util as u; spec = u.find_spec('juniper_data'); origin = spec.origin if spec else None; print('TestPyPI install', m.version('juniper-data'), 'package at', origin); raise SystemExit(0 if origin else 'the installed wheel holds no juniper_data package')"
```

`sleep 30` is the wait for TestPyPI index lag, and the five tries cover TestPyPI's simple index lagging behind its JSON. The pip requirement is what selects the released version. The Python line reads the installed distribution's metadata and prints it, and `importlib.util.find_spec` locates `juniper_data` without running it: the step fails, through `SystemExit` (which `PYTHONOPTIMIZE` keeps, where it would strip an `assert`), unless the package is found with an origin, so a wheel that holds the metadata alone, or a bare directory, fails. It does not compare the version with the tag. `import juniper_data` would fail a good publish: `juniper_data/__init__.py` imports `dotenv` at import time (`python-dotenv`), and `--no-deps` does not install it.

The index is `https://test.pypi.org/simple/` only. There is no `--extra-index-url` and no production-PyPI fallback. With `--no-deps` a second index fetches no dependencies. It only widens which `juniper-data` pip will accept, including a different project of the same name. A `pip` that fails five times, or a non-zero `python`, fails the step, so `pypi` does not start. A `|| true` on either command, or `continue-on-error` on the step, would let production publish after a verify that did not succeed.

The `pypi` job builds nothing: it publishes the build job's artifact, the files this check installed from, after checking TestPyPI's JSON again ([One artifact, checked against TestPyPI](ci_cd/CICD_MANUAL.md#one-artifact-checked-against-testpypi)). It does not install the package.

### Image serve-and-version gate

`publish-image.yml` is a separate workflow from `publish.yml`. A green PyPI publish does not run these checks. The image workflow is never a required status check.

An import smoke test used to be the last word on the image. That passes an image that starts and serves nothing, and an image whose package version is not the tag it will be pulled as. `util/check_image_serves.py` runs on the runner (stdlib only; it drives `docker`) and is the check that closes both gaps.

#### When it runs

| Event | Image the check addresses | Registry login | Expected version |
|-------|---------------------------|----------------|------------------|
| Pull request whose paths include `Dockerfile`, `requirements.lock`, `pyproject.toml`, `juniper_data/**`, `util/check_image_cpu_only.py`, `util/check_image_no_secrets.py`, `util/check_image_serves.py`, or this workflow | Local load `data-smoke:<arch>` (`amd64` and `arm64`, native runners). Nothing is pushed | None | `pyproject.toml` `project.version` |
| `workflow_dispatch` with `push` left false (the default) | Same local load | None | `pyproject.toml` `project.version` |
| GitHub release whose tag starts with `v` | The digest just pushed, `ghcr.io/pcalnon/juniper-data@sha256:…` | `GITHUB_TOKEN` | The tag with the leading `v` removed. That string must equal `pyproject.toml` before the script runs |
| `workflow_dispatch` with `push` true | The digest just pushed | `GITHUB_TOKEN` | `pyproject.toml` `project.version`. The merge job's tag is `dispatch-<sha>` |

A release whose tag does not start with `v` skips the build job, so it publishes neither the image nor `:latest`.

#### What the script requires

CI invokes it as:

```bash
python3 util/check_image_serves.py \
  --image <ref> \
  --dist juniper-data \
  --module juniper_data \
  --port 8100 \
  --expect-version <X.Y.Z>
```

The workflow leaves the script defaults in place: `--health-path /v1/health`, `--health-version required`, no `--enveloped-path`, `--timeout 120`. With that invocation the image passes only when all of these hold:

1. The installed distribution `juniper-data` reports metadata version `--expect-version`.
2. `juniper_data.__version__` equals that metadata. A module with no `__version__` fails. Inside the image, `__version__` is `importlib.metadata.version("juniper-data")`. The literal `"0.16.0"` in `juniper_data/__init__.py` is only the fallback for a source checkout where the distribution is not installed, and that literal can lag `pyproject.toml`.
3. `docker run -d <image>` starts the image `CMD` (`python -m juniper_data`, no command override) and `GET /v1/health` answers 200 within 120 seconds. The probe is `docker exec` against `127.0.0.1:8100` inside the container, so no host port is published.
4. The `/v1/health` JSON `version` field equals the metadata version. That route is the combined health check (`health_check`); it returns 200 while the process can respond and it carries `version`. The script does not call `/v1/health/live` or `/v1/health/ready`. A standalone container has no backing store, so a readiness 503 would be the probe working.

`--expect-version` must match `X.Y.Z` (optional prerelease suffix). `v0.16.0`, `0.16`, `latest`, and a trailing space are usage errors (exit 2). The release step strips `v` before the call. Exit 0 is a pass, exit 1 is a failed check, exit 2 is usage or a missing `docker`.

The script can also require `meta.version` on repeatable `--enveloped-path` values. This workflow does not pass that flag, so a juniper-data publish does not check envelope versions.

#### Order relative to the tag

On a publish the arch image is pushed **by digest, with no tag**, and only then scanned. Against that digest, in order: CPU-only (`EXPECT_TORCH=absent`: torch must not import, and no `nvidia-*`, `cuda-*`, or `triton` distribution may be installed), the credential scan (`util/check_image_no_secrets.py`), an import of `juniper_data`, then this serve check. Export of the digest artifact is the next step. The merge job (`needs: [build]`) is the only job that writes a tag. A failed serve check fails the arch job, so the digest is not exported and no tag is written. The untagged digest can already be in GHCR.

Release tags from `docker/metadata-action` are `X.Y.Z`, `X.Y`, and `latest`. A manual run with `push` true adds `dispatch-<sha>`. Run from a branch, that is its only tag: the semver rules read the ref, not the event, and a branch is not a tag. Run from a `vX.Y.Z` tag, the semver rules match and metadata-action's default `latest=auto` flavor adds `latest`, so that run re-points `X.Y.Z`, `X.Y` and `latest`.

#### Publish manifest gates

`Publish manifest` (`jobs.merge`) is the only job that writes a tag. Five checks in that job can fail the run. The four below, in this order, guard the tags and the list; the fifth is the CPU-only `docker run` of the first tag (`util/check_image_cpu_only.py`, `EXPECT_TORCH=absent`) that ends `Verify published image is CPU-only`. No `run:` step in the workflow names a `shell:`, so the runner uses `bash -e`.

1. **No tags.** `Create manifest list` counts `.tags` in `DOCKER_METADATA_OUTPUT_JSON`. Zero tags exit 1 with `metadata-action produced no tags for event '<event>' -- nothing to publish`, before `docker buildx imagetools create`. An empty `-t` list is docker's error, and that error does not name the event.
2. **Both linux arches.** `Verify both architectures are present` inspects the first tag (not `steps.meta.outputs.version`, which is empty for some rule combinations) and reads linux platforms only. The sorted architectures must be exactly `amd64,arm64`. A windows entry does not count. Anything else exits 1 with `expected 'amd64,arm64' in the manifest list`.
3. **A release's `X.Y.Z` tag.** On `github.event_name == 'release'`, `Verify the release produced a version tag` requires at least one tag matching `:[0-9]+\.[0-9]+\.[0-9]+$`. `latest` alone is not enough. metadata-action only warns when a semver rule does not parse, and `latest` still applies on a release, so without this step a release whose tag the rules missed would publish `:latest`, pass the zero-tag guard with that one tag, and finish green. The step runs after `Create manifest list`, so such a release has already pushed `:latest` when it fails.
4. **Digest identity**, inside `Verify published image is CPU-only`, before the CPU-only `docker run`. Provenance attestations are the build-push-action default, so each arch is pushed by digest as a per-arch OCI index: the linux image plus an attestation. `imagetools create` flattens that index. The published list's linux entries are the image-manifest digests, not the pushed index digests. Comparing the two directly fails every publish (worker dispatch run 34292278641, 2026-09-08). The step inspects each pushed digest. When that inspect lists linux images, there must be exactly one, and its architecture must equal the digest file's name (`amd64` or `arm64`); that image digest is what is compared. When it lists none, including an image manifest that has no `.manifests` array, the pushed digest stands for itself. The sorted linux digests in `/tmp/manifest.json` must equal the sorted resolved digests. A mismatch exits 1 with `manifest list references [<listed>] but the verified build digests resolve to [<verified>]`.

The digest files and the manifest inspect that this job writes live under `/tmp` on the GitHub-hosted runner. That path is the runner's, which the repository's `/tmp` rule does not govern.

#### What not to do

- Do not read a green import smoke test as "the image serves" or "the tag matches the package".
- Do not retarget the check at `/v1/health/ready` for this image.
- Do not pass a `v` prefix, a floating tag, or the source-checkout literal as `--expect-version`.
- Do not expect a docs-only pull request to run this workflow. The path filter is the list in the table above.
- Do not treat `publish.yml` (TestPyPI, then PyPI) as the image gate. They share the release event and nothing else.
- Do not compare a pushed index digest with the published list. Resolve the index to its one linux image first. See [Publish manifest gates](#publish-manifest-gates).
- Do not treat a non-linux manifest entry as `linux/amd64` or `linux/arm64`.
- Do not read `:latest` as a versioned image. A release whose tag the semver rules missed still pushes `:latest` before the version-tag check fails the run.

#### Pins

`TestEvaluate` and `TestPublishWorkflowRunsTheServeCheck` in `juniper_data/tests/unit/test_check_image_serves.py`. The unit tests drive `evaluate()` with synthetic observations and parse the workflow; the pull-request arm is what actually executes the script against a built image.

### Consumer release notification

A consumer CI lane that only watches its own paths cannot see a break that arrives through the `juniper-data` package. After PyPI accepts a release, `publish.yml`'s `notify-consumers` job calls `.github/workflows/notify-consumers.yml` so each consumer starts a run against that version. The `pypi` job is the publish verdict. This job can still turn the **run** red after PyPI has accepted the release.

#### When it runs

| Entry | Version it sends | What it does not do |
|-------|------------------|---------------------|
| `workflow_call` from `publish.yml` (`needs: pypi`) | `github.event.release.tag_name`, leading `v` stripped | Does not run unless the production PyPI job succeeded, so `publish.yml`'s republish dispatch never runs it: re-send with `workflow_dispatch` ([Recovering a release that did not reach PyPI](ci_cd/CICD_MANUAL.md#recovering-a-release-that-did-not-reach-pypi)) |
| `workflow_dispatch` | The `version` input, leading `v` stripped | Does not publish. Use it to re-send for a version already on PyPI |

The version must match `X.Y.Z` (`^[0-9]+\.[0-9]+\.[0-9]+$`). `v0.16.0` is accepted as `0.16.0`. `0.16`, `0.16.0rc1`, and a trailing space exit 1 before any request. The matrix is `juniper-recurrence` and `juniper-canopy`, with `fail-fast: false`. The job timeout is 10 minutes. Both the caller job and the reusable workflow set `permissions: {}`. `publish.yml` grants nothing at the workflow level, and `id-token: write` only to the three jobs that upload.

#### What the dispatch contains

`CROSS_REPO_DISPATCH_TOKEN` must be set. An empty token exits 1 before the POST. `GITHUB_TOKEN` cannot dispatch into another repository. The POST is `curl --fail-with-body --max-time 30` to `https://api.github.com/repos/pcalnon/<repo>/dispatches`, so a 403 or 404 fails the step. The body is built with `jq` and the values reach the shell only through `env:`:

```json
{"event_type": "juniper-data-published", "client_payload": {"source": "juniper-data", "version": "<X.Y.Z>", "sha": "<github.sha>"}}
```

`sha` is `github.sha` of the notifying run (the tagged commit on a release). The workflow comment states the token needs Contents: Read and write on the consumer to dispatch.

#### A 204 is not delivery

GitHub returns 204 from `/dispatches` whether or not any workflow listens for `juniper-data-published`. The next step waits for a run.

- `since` is written 30 seconds before the POST, to absorb clock skew. The listing query is `event=repository_dispatch`, `created>=since`, `per_page=20`.
- Up to 12 listings, 10 seconds apart when another attempt remains (11 sleeps). Each listing uses `curl --fail-with-body --max-time 20`. When requests return promptly the window is about two minutes.
- A match is the first `workflow_runs` entry whose `display_title` is `juniper-data-published`. The runs API does not expose `client_payload`. A dispatch run's default title is the event type, so the listener must not set `run-name:`. A second dispatch of the same event inside the window also satisfies the check. juniper-data is the only sender of it into either consumer today. The request asks for one page of 20 and does not follow `Link` headers, so a matching run past that page is invisible.
- A listing counts only when the body is a JSON object that has a `workflow_runs` key. An empty body, `{}`, non-JSON, or an error object is a failed listing and is retried. Failure text kept for the final error is capped at 300 characters.
- If **no** listing succeeds: the step fails because whether a run started is unknown. Check the repo name, and Actions: Read on the token when the consumer is private. Listing a public repo needs no extra permission; grant Actions: Read anyway so confirmation does not depend on that.
- If **some** listing succeeded and none matched: the step fails. Check that one workflow declares `repository_dispatch: types: [juniper-data-published]`, sets no `run-name:`, and is enabled. When some of the 12 listings failed, that error says how many and quotes the last failure, so an outage after the first good listing is not read as a missing listener.

#### Adding a consumer

Append the repo slug to the matrix. Give that repo a workflow with `repository_dispatch: types: [juniper-data-published]` and no `run-name:`. This workflow confirms only that a run with that title started. It does not read the payload, and it does not wait for the consumer's tests to finish.

#### What not to do

- Do not treat the dispatch POST's 204 as proof a consumer ran.
- Do not notify before the `pypi` job. A consumer that installs that version would otherwise test the previous release.
- Do not set `run-name:` on the listener. Confirmation matches the default title, not the payload.
- Do not pass the token, version, repo, or sha except through `env:`.

The contract is the two workflow files.

### Pre-Commit Hooks

Configured in `.pre-commit-config.yaml`:

| Hook | Purpose |
|------|---------|
| Ruff (`ruff check --fix`) | Linting with auto-fix |
| Ruff (`ruff format`) | Code formatting |
| MyPy | Type checking |
| Bandit | Security scanning |
| yamllint | YAML validation |
| shellcheck | Shell script analysis |
| SOPS check | Block unencrypted `.env` files |
| General checks | Trailing whitespace, merge conflicts, YAML/TOML/JSON syntax |

### Coverage Gates

CI enforces two gates, on each of the four required `Unit Tests + Coverage` legs (Ubuntu 3.12, 3.13 and 3.14; macOS 3.12). The informational Ubuntu 3.15 leg runs the same gates, but a failure there blocks nothing. Each leg measures one run of `pytest -m "unit and not slow" juniper_data/tests/unit --cov=juniper_data`. The source is the `juniper_data` package less `pyproject.toml`'s `[tool.coverage.run] omit` list (`*/tests/*`, `*/__pycache__/*`, `*/data/*`, `*/logs/*`), with branch coverage on.

- **Aggregate, 80%.** `python -m coverage report --fail-under=${COVERAGE_FAIL_UNDER}`, with `COVERAGE_FAIL_UNDER: "80"` in the workflow's `env:` (`pyproject.toml`'s `fail_under = 80` agrees). This figure counts branches.
- **Per file, 90%; per sub-module, 95%.** `juniper-coverage-gap-map --coverage-json reports/coverage.json --enforce`, from `juniper-ci-tools>=0.10.1,<0.12.0`, the `[test]` extra's range. The step passes no thresholds, so the tool's defaults apply. The leg fails when any measured file's **statement** coverage is below 90%, or any sub-module's **pooled** statement coverage (its files' covered statements over their statements) is below 95%. A sub-module is a directory: `juniper_data/generators/spiral` is one, `juniper_data/api/routes` another. Branches count toward neither. On `main` at `95ce8190` (scheduled run, 2026-10-29) it gated 100 files in 23 directories and printed `Enforcing gate: PASS  (per-file statement >= 90.0%, sub-module pooled >= 95.0%)`. The report above that verdict also lists files below 90% *branch-inclusive* coverage, and that list is advisory: it named `juniper_data/core/meta.py` at 87.88% while the file's statement coverage was 48/52.

No CI job runs `scripts/check_module_coverage.py`: the per-file gate replaced it (per-file rollout C-5). It is the **pre-push** hook (`coverage-check` in `.pre-commit-config.yaml`). It fails the push when aggregate coverage is below `COVERAGE_FAIL_UNDER` (default 80) or a test file is measured (`/tests/` in the path is `ERROR` and exit 1). A module below 85% is printed as `WARN` and does not fail it. Both comparisons are `<`, so 80.0 aggregate and 85.0 on a module are passes. The success line depends on the warnings. With none, it prints `PASS: All N modules >= 85.0%, aggregate >= 80.0%`. With warnings and an aggregate at or above 80, it prints `PASS: aggregate >= 80.0%; K of N modules below 85.0% (warned above, not enforced)` and does not print `PASS: All`. An aggregate miss prints `FAIL: Aggregate coverage` and no `PASS` line, even when modules were also warned. `make coverage` (`bash util/run_coverage.bash`) runs CI's unit-lane pytest, the aggregate gate, that script, and then the per-file gate, so the advisory listing still prints when the per-file gate fails. It needs `juniper-ci-tools` installed (the `[test]` extra installs it), and without `juniper-coverage-gap-map` on `PATH` it exits 2 before the tests (from 2026-11-01; before then it skipped the per-file gate). To run the per-file gate on its own:

```bash
python -m pytest -m "unit and not slow" juniper_data/tests/unit --cov=juniper_data --cov-report=json:reports/coverage.json
pip install "juniper-ci-tools>=0.10.1,<0.12.0"
juniper-coverage-gap-map --coverage-json reports/coverage.json --enforce
```

---

### PR base-branch guard (required check)

`.github/workflows/pr-base-branch-guard.yml` fails any PR whose base branch is not the
default branch. Its job name -- **`Guard PR base branch`** -- is a **required status check**
in this repo's ruleset, so renaming the job or deleting the file makes `main` unmergeable
until the context is un-required first.

**What it protects against.** A PR based on another feature branch can squash-merge into
that branch, stranding its content off `main` behind a green **MERGED** badge. It has
happened three times in this ecosystem (`juniper-recurrence#7`/`#8`, `juniper-canopy#365`).

**Why it matters more than it looks.** Both rulesets here are scoped to `~DEFAULT_BRANCH`, so
a PR whose base is a feature branch is governed by **no ruleset at all** -- it has zero
required status checks and merges clean with nothing having run:

```bash
gh api repos/pcalnon/<repo>/rules/branches/feature%2Fanything --jq length   # -> 0
gh api repos/pcalnon/<repo>/rules/branches/main               --jq length   # -> 9
```

This workflow carries no `branches:` filter, so it is the **only** check that runs on such a
PR. It cannot block the merge there -- no ruleset applies -- but it turns a silent merge into
a visibly red one.

**If it fails.** Re-open the work against the default branch. The house practice is
**close and re-open** a fresh PR titled `[retarget #NNN]`. Retargeting in place is *not*
sufficient on its own: every `ci*.yml` here uses the default `pull_request` types
`[opened, synchronize, reopened]`, which exclude `edited`, so a retarget re-runs this guard
and nothing else -- the PR stays blocked on its other required contexts until a push or a
close/re-open.

**`stacked-pr` label.** Silences this guard for a deliberate stack. It does **not** make the
PR mergeable into `main`, and it does **not** re-land the stack -- do that separately.

Rollout and rationale: [juniper-ml#434](https://github.com/pcalnon/juniper-ml/issues/434).

### Sequence Safety (required check)

`.github/workflows/sequence-safety.yml` publishes the status check **`Sequence Safety`**. Ruleset
`juniper-data-rules` (id `14748749`) requires that context on `~DEFAULT_BRANCH`, so a red run
blocks merge into `main`. The workflow also runs for pull requests into `develop`; required
enforcement is the default-branch ruleset. Read the ruleset when the workflow header and this page
disagree:

```bash
gh api repos/pcalnon/juniper-data/rulesets/14748749 \
  --jq '.rules[] | select(.type=="required_status_checks") | .parameters.required_status_checks[].context'
```

**Quality Gate and the ruleset are different levers.** `sequence-safety.yml` is its own workflow,
so its job is not in `ci.yml`'s Quality Gate `needs:` (a `needs:` entry can only name a job in the
same workflow). Being required is a ruleset property, so a green Quality Gate does not mean a PR is
mergeable. #393 corrected the workflow header, which still called the check advisory after the
ruleset promotion; the workflow table above kept the same stale claim until 2026-10-08.

**Waivers.** An `Allow-Symbol-Loss: <qualified.symbol>` or `Allow-Docs-Rewrite: <path>` commit
trailer waives that finding. On a squash merge, carry the trailer into the squash commit message:
that commit is what `main-verify.yml` screens on `main`. The Overtoad labels `allow-symbol-loss` and
`docs-rewrite` pass `--advisory` to the matching screen only: its findings still print but no
longer fail the check, so with the other screen clean the required context goes green. An
invocation error (exit `2`) still fails it. A label is invisible on a push to `main`, so it does
not clear the post-merge net.

**After the merge.** `main-verify.yml` runs the same two screens on push to `main`. It is not a PR
status check and cannot block a merge: a finding turns its run red and upserts one tracking issue
per red streak.

---

## Worktree Quick Reference

Relocated verbatim from `AGENTS.md` on 2026-10-26, to pay for the resident `/tmp` rule's section, so it is read on demand rather than loaded into every session.

**Setup** (full procedure in `notes/WORKTREE_SETUP_PROCEDURE.md`):

```bash
cd /home/pcalnon/Development/python/Juniper/juniper-data
git fetch origin && git checkout main && git pull origin main
BRANCH_NAME="feature/my-task"
git branch "$BRANCH_NAME" main
REPO_NAME=$(basename "$(pwd)")
SAFE_BRANCH=$(echo "$BRANCH_NAME" | sed 's|/|--|g')
WORKTREE_DIR="/home/pcalnon/Development/python/Juniper/worktrees/${REPO_NAME}--${SAFE_BRANCH}--$(date +%Y%m%d-%H%M)--$(git rev-parse --short=8 HEAD)"
git worktree add "$WORKTREE_DIR" "$BRANCH_NAME"
cd "$WORKTREE_DIR"
```

**Cleanup** (full procedure in `notes/WORKTREE_CLEANUP_PROCEDURE_V2.md`):

```bash
# Phase 1: Push current work
cd "$OLD_WORKTREE_DIR" && git push origin "$OLD_BRANCH"
# Phase 2: Create new worktree BEFORE removing old (prevents CWD-trap)
git fetch origin
git worktree add "$NEW_WORKTREE_DIR" -b "$NEW_BRANCH" origin/main
cd "$NEW_WORKTREE_DIR"
# Phase 3: Create PR (do NOT merge directly to main)
gh pr create --base main --head "$OLD_BRANCH" --title "<title>" --body "<body>"
# Phase 4: Cleanup
git worktree remove "$OLD_WORKTREE_DIR"
git branch -d "$OLD_BRANCH"
git worktree prune
```

---

## Additional Resources

### Internal Documentation

- [README.md](../README.md) -- Project overview
- [AGENTS.md](../AGENTS.md) -- Development guide
- [JUNIPER_DATA_API.md](api/JUNIPER_DATA_API.md) -- Full API documentation
- [CHANGELOG.md](../CHANGELOG.md) -- Version history

### External Resources

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Pydantic Documentation](https://docs.pydantic.dev/)
- [NumPy NPZ Format](https://numpy.org/doc/stable/reference/generated/numpy.savez.html)
- [Ruff Documentation](https://docs.astral.sh/ruff/)

### Ecosystem Links

- [juniper-cascor](https://github.com/pcalnon/juniper-cascor) -- CasCor training service
- [juniper-canopy](https://github.com/pcalnon/juniper-canopy) -- Monitoring dashboard
- [juniper-data-client](https://github.com/pcalnon/juniper-data-client) -- Python client library
- [juniper-deploy](https://github.com/pcalnon/juniper-deploy) -- Docker orchestration
- [juniper-ml](https://github.com/pcalnon/juniper-ml) -- Meta-package (`pip install juniper-ml`)

---

## Version Compatibility

| juniper-data | Python | FastAPI | Pydantic | juniper-data-client |
|-------------|--------|---------|----------|---------------------|
| 0.5.x | >=3.12 | >=0.100.0 | >=2.0.0 | >=0.3.0 |

---

**Last Updated:** December 12, 2026
**Version:** 0.4.16
**Maintainer:** Paul Calnon
