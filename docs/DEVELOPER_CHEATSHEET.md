# Developer Cheatsheet -- juniper-data

**Version**: 0.4.9 | **Date**: 2026-11-26 | **Project**: juniper-data -- Dataset Generation REST Service (FastAPI)

---

## Common Commands

**The following commands launch a full set of Juniper Project services: start services in the order listed below:**

- juniper-data: cd /home/pcalnon/Development/python/Juniper/juniper-data && conda activate JuniperData && pip install -e ".[all]" && PYTHON_GIL=0 uvicorn --factory juniper_data.api.app:get_app --host 0.0.0.0 --port 8100
- juniper-cascor: cd /home/pcalnon/Development/python/Juniper/juniper-cascor/src && conda activate JuniperCascor && JUNIPER_CASCOR_PORT=8201 python server.py
- juniper-canopy: cd /home/pcalnon/Development/python/Juniper/juniper-canopy/src && conda activate JuniperCanopy && CASCOR_SERVICE_URL="<http://localhost:8201>" uvicorn main:app --host 0.0.0.0 --port 8050

**General list of useful Commands:**

| Command                                                                                | Description                                                                     |
|----------------------------------------------------------------------------------------|---------------------------------------------------------------------------------|
| `conda activate JuniperData`                                                           | Activate conda environment (Python 3.14)                                        |
| `pip install -e ".[all]"`                                                              | Install all extras (api, dev, test, observability, arc-agi)                     |
| `python -m juniper_data`                                                               | Start dev server on port 8100                                                   |
| `uvicorn --factory juniper_data.api.app:get_app --host 0.0.0.0 --port 8100`            | Production server                                                               |
| `PYTHON_GIL=0 uvicorn --factory juniper_data.api.app:get_app --host 0.0.0.0 --port 8100` | Production server, GIL disabled (httptools.parser.parser compatability unknown) |
| `uvicorn -Xgil=0 --factory juniper_data.api.app:get_app --host 0.0.0.0 --port 8100`    | Production server, GIL disabled (httptools.parser.parser compatability unknown) |
| `pytest`                                                                               | Run all tests                                                                   |
| `pytest -m unit` / `integration` / `generators` / `storage` / `api`                    | Run by marker                                                                   |
| `pytest --cov=juniper_data --cov-report=term-missing --cov-fail-under=80`              | Coverage                                                                        |
| `ruff check juniper_data`                                                              | Lint (replaces flake8)                                                          |
| `ruff check --fix juniper_data`                                                        | Lint with auto-fix                                                              |
| `ruff format juniper_data`                                                             | Format (replaces black)                                                         |
| `mypy juniper_data --ignore-missing-imports`                                           | Type check                                                                      |
| `pre-commit run --all-files`                                                           | Run all pre-commit hooks                                                        |
| `uv pip compile pyproject.toml --extra api --extra observability --extra mnist --extra equities --upgrade -o requirements.lock` | Regenerate lockfile (same extras as `lockfile-update.yml`) |

---

## API Endpoints

| Endpoint                                            | Method                    | Auth* |
|-----------------------------------------------------|---------------------------|-------|
| `/v1/health`, `/v1/health/live`, `/v1/health/ready` | GET                       | No    |
| `/v1/generators`                                    | GET                       | Yes   |
| `/v1/generators/{name}/schema`                      | GET                       | Yes   |
| `/v1/datasets`                                      | POST (create), GET (list) | Yes   |
| `/v1/datasets/{id}`                                 | GET (meta), DELETE        | Yes   |
| `/v1/datasets/{id}/access`                          | GET (access counters)     | Yes   |
| `/v1/datasets/{id}/artifact`                        | GET (NPZ download)        | Yes   |
| `/v1/datasets/{id}/preview`                         | GET (JSON preview)        | Yes   |
| `/v1/datasets/filter`                               | GET (filter datasets)     | Yes   |
| `/v1/datasets/versions`                             | GET (list name versions)  | Yes   |
| `/v1/datasets/latest`                               | GET (latest by name)      | Yes   |
| `/v1/datasets/stats`                                | GET (dataset statistics)  | Yes   |
| `/v1/datasets/batch-delete`                         | POST (bulk delete)        | Yes   |
| `/v1/datasets/batch-create`                         | POST (bulk create)        | Yes   |
| `/v1/datasets/batch-tags`                           | PATCH (bulk tag update)   | Yes   |
| `/v1/datasets/batch-export`                         | POST (bulk NPZ export)    | Yes   |
| `/v1/datasets/cleanup-expired`                      | POST (cleanup expired)    | Yes   |
| `/v1/datasets/{id}/tags`                            | PATCH (update tags)       | Yes   |

*Auth required only when `JUNIPER_DATA_API_KEYS` is set.

### Add/Modify an Endpoint

1. Create route: `juniper_data/api/routes/my_resource.py` with `APIRouter(prefix="/my-resource")`
2. Add Pydantic v2 request/response models
3. Register in `app.py`: `app.include_router(my_resource_router, prefix="/v1")`
4. Add tests, run `pytest -v`

### Add Middleware

Stack order in `create_app()`: CORS -> SecurityMiddleware -> PrometheusMiddleware -> RequestIdMiddleware. Add new class in `juniper_data/api/`, register in `app.py` (outermost runs first).

> See: [JUNIPER_DATA_API.md](api/JUNIPER_DATA_API.md)

---

## Environment Variables

All use `JUNIPER_DATA_` prefix (pydantic-settings in `juniper_data/api/settings.py`).

| Variable                                      | Default           | Description                                   |
|-----------------------------------------------|-------------------|-----------------------------------------------|
| `JUNIPER_DATA_HOST`                           | `127.0.0.1`       | Listen address                                |
| `JUNIPER_DATA_PORT`                           | `8100`            | Service port                                  |
| `JUNIPER_DATA_STORAGE_PATH`                   | `./data/datasets` | Artifact storage directory                    |
| `JUNIPER_DATA_LOG_LEVEL`                      | `INFO`            | TRACE to FATAL, any case (REFERENCE.md § Logging) |
| `JUNIPER_DATA_LOG_FORMAT`                     | `text`            | `text` or `json` (structured JSON logging)    |
| `JUNIPER_DATA_LOG_MODE`                       | by context        | `12factor` (stdout) or `custom` (file + console) |
| `JUNIPER_DATA_API_KEYS`                       | *(none)*          | Comma-separated API keys; unset = open access |
| `JUNIPER_DATA_RATE_LIMIT_ENABLED`             | `true`            | Enable rate limiting                          |
| `JUNIPER_DATA_RATE_LIMIT_REQUESTS_PER_MINUTE` | `60`              | Max requests **per window** per client        |
| `JUNIPER_DATA_RATE_LIMIT_WINDOW_SECONDS`      | `60`              | Window length (`APD-DATA-033`)                |
| `JUNIPER_DATA_CORS_ORIGINS`                   | `[]`              | Allowed CORS origins                          |
| `JUNIPER_DATA_METRICS_ENABLED`                | `false`           | Prometheus `/metrics` endpoint                |
| `JUNIPER_DATA_SENTRY_DSN`                     | *(none)*          | Sentry DSN for error tracking                 |
| `JUNIPER_DATA_IMPORT_DIR`                     | `/data/imports`   | Root for `csv_import` files (`file_path` relative) |
| `JUNIPER_DATA_CSV_IMPORT_MAX_BYTES`           | `134217728`       | `csv_import` byte-cap ceiling (128 MiB); request may only lower it |
| `JUNIPER_DATA_CSV_IMPORT_ALLOW_TRUNCATION`    | `false`           | Deployment-wide opt-in to a partial import    |

**Add a setting:** Add field to `Settings` in `settings.py`, define `_JUNIPER_DATA_*` default constant. Auto-maps to `JUNIPER_DATA_<FIELD>` env var.

> See: [REFERENCE.md -- Configuration](REFERENCE.md#configuration-reference)

---

## Rate-limit window

The identity-keyed limiter is a fixed window. `JUNIPER_DATA_RATE_LIMIT_REQUESTS_PER_MINUTE` is the **count per window**, not a true per-minute rate when the window is not 60 s. Set the duration with `JUNIPER_DATA_RATE_LIMIT_WINDOW_SECONDS` (default 60; APD-DATA-033 / #297). Default `JUNIPER_DATA_RATE_LIMIT_ENABLED` is `true`. This knob does not move the failed-auth throttle (10 failures / 60 s, IP-keyed, only on 401). A non-ASCII `X-API-Key` is a 401 and counts toward that throttle. See [Non-ASCII API Keys](REFERENCE.md#non-ascii-api-keys). In-memory, per process.

```bash
export JUNIPER_DATA_RATE_LIMIT_REQUESTS_PER_MINUTE=7
export JUNIPER_DATA_RATE_LIMIT_WINDOW_SECONDS=300   # 7 requests / 5 minutes
```

429 responses carry `X-RateLimit-Limit`, `X-RateLimit-Remaining`, `X-RateLimit-Reset`, and `Retry-After`. The reset values are the seconds left in the window, rounded up and never 0: 9.4 s left is `10`, the last fraction of a second is `1`. The failed-auth throttle's 429 carries `Retry-After` alone, rounded the same way.

> See: [REFERENCE.md -- Rate-Limit Window](REFERENCE.md#rate-limit-window)

---

## Storage Backends

Seven backends extend `DatasetStore` (`juniper_data/storage/base.py`):

| Backend                    | Class                     | Requires   |
|----------------------------|---------------------------|------------|
| Local filesystem (default) | `LocalFSDatasetStore`     | *(core)*   |
| In-memory                  | `InMemoryDatasetStore`    | *(core)*   |
| Cached wrapper             | `CachedDatasetStore`      | *(core)*   |
| PostgreSQL                 | `PostgresDatasetStore`    | `psycopg2` |
| Redis                      | `RedisDatasetStore`       | `redis`    |
| HuggingFace Hub            | `HuggingFaceDatasetStore` | `datasets` |
| Kaggle                     | `KaggleDatasetStore`      | `kaggle`   |

Default filesystem layout: `{JUNIPER_DATA_STORAGE_PATH}/{dataset_id}.meta.json` + `.npz`, and `locks/{0..f}.lock`. Optional backends use lazy imports; missing packages degrade gracefully. Factory helpers: `get_redis_store()`, `get_hf_store()`, `get_postgres_store()`, `get_kaggle_store()`.

### Postgres model-derived schema

`PostgresDatasetStore` DDL, upsert, update, and both row mappers derive from `DatasetMeta.model_fields` (#343). Do not re-transcribe the column list — that dropped seven fields and made `n_classes` NOT NULL after the model allowed None. `SCHEMA_SQL` runs on every init (`ADD COLUMN IF NOT EXISTS`; NOT NULL adds carry a DEFAULT). Table names must be bare identifiers. The API still uses LocalFS; this store is opt-in.

> See: [REFERENCE.md -- Postgres Model-Derived Schema](REFERENCE.md#postgres-model-derived-schema)

### Hugging Face and Kaggle loads

`HuggingFaceDatasetStore.load_hf_dataset` and `KaggleDatasetStore.load_kaggle_dataset` are library adapters, not REST generators. A load returns the six partition keys only (`X_train` … `y_test`), `generator_version` `3.0.0`, and no `X_full`. Defaults are a `0.8 / 0.1 / 0.1` carve. Bad ratios raise `ValueError` before the download, including a `float32` `0.8 + 0.1 + 0.1` once it is widened. An omitted seed does not shuffle and reuses one id (`params["seed"]` stays `None`). Scaling, when on, is fit on train only, so val and test can leave `[0, 1]`. HF `normalize` defaults to `True` (images are `/ 255`); Kaggle `normalize_features` defaults to `False`. Arrays go to `cache_store` (in-memory if you pass none). Kaggle also needs `~/.kaggle/kaggle.json` or `KAGGLE_USERNAME` and `KAGGLE_KEY`.

> See: [REFERENCE.md -- External Stores](REFERENCE.md#external-stores-decision-11-contract)

---

## csv_import truncation edges

Authorised truncation has three silent failure modes on the #326 path (#372):

1. **Newline trim is CSV-only.** `json.dumps` / `JSON.stringify` emit one line. Trimming that prefix to the last newline yields empty text (`No data found in file`). JSON / JSONL keep the byte prefix and decode complete elements.
2. **Unclosed quotes are not a short row.** A 2-column file whose dangling `"` swallows later lines still populates every field (`DictReader` reports no `None`). `_has_unclosed_quote` drops that last row on the capped path.
3. **Bind the effective policy before the cache key.** `generate_dataset_id` hashes `params.model_dump()`, which fills Field defaults (128 MiB / `allow_truncation=null`). `CsvImportGenerator.bind_deployment_defaults` copies the resolved cap and opt-in onto params in `POST /v1/datasets` before hashing. Otherwise raising the deployment cap keeps serving the truncated artifact. The tri-state (APD-DATA-052) did not churn cache keys — binding stores the *resolved* opt-in, which is unchanged for every request that does not send an explicit `false`.

> See: [REFERENCE.md -- CSV Import Truncation Edges](REFERENCE.md#csv-import-truncation-edges)

---

## Generator Registration

Registered generators (16): `spiral`, `xor`, `gaussian`, `circles`, `moon`, `checkerboard`, `csv_import`, `equities`, `equities_seq`, `multi_sine`, `mackey_glass`, `ar_p`, `irregular_sine`, `delay_product`, `mnist`, `arc_agi`.

Sequence windows (`equities_seq` and the five synthetics) are built one series at a time and split by target time. A concat-then-slide reintroduces both leaks the construction rules out. Contract and the 400 on `W < 3`: [Sequence Windowing](REFERENCE.md#sequence-windowing).

**Add a new generator:**

1. Create subpackage `juniper_data/generators/<name>/`
2. Implement class following `SpiralGenerator` pattern
3. Register in `generators/__init__.py`
4. Add routes or use existing `/v1/datasets` with new generator name
5. Output must conform to NPZ contract below
6. Add tests and schema

> See: `juniper_data/generators/__init__.py` | [REFERENCE.md -- Adding New Generators](REFERENCE.md#adding-new-generators)

---

## Data Contract (NPZ)

All arrays `float32`. Keys: `X_train`, `y_train`, `X_val`, `y_val`, `X_test`, `y_test`. Shapes: features `(n, n_features)`, labels `(n, n_classes)` one-hot encoded.

> See: [REFERENCE.md -- NPZ Artifact Keys](REFERENCE.md#npz-artifact-keys)

---

## Empty-train shape metadata

`compute_shape_meta` (called from `POST /v1/datasets` for every generator) takes `n_features` from `X_train.shape[-1]` even when `n_train == 0`. Empty arrays still have a defined trailing axis. Do not restore `else 2` — a 2-D import with F=5 or a 3-D sequence with F=3 would persist `n_features=2`. Classification `n_classes` already falls back to `y_test`. Pin: `test_meta_dispatch.py` empty-train cases (#340).

> See: [REFERENCE.md -- Empty-Train Shape Metadata](REFERENCE.md#empty-train-shape-metadata)

---

## Equities symbol cap

`equities` / `equities_seq` fan out one Yahoo `download` plus 1–2 SEC `companyconcept` calls **per ticker**. APD-DATA-018's bound is `max_symbols` (default **14**), not bytes.

An oversized universe is **refused with 422** unless `allow_truncation`, `JUNIPER_DATA_EQUITIES_ALLOW_TRUNCATION`, or the matching `.env` entry is set. `allow_truncation` is a **tri-state** since APD-DATA-052: `true` opts in, `false` refuses *even where the deployment opted in*, `null`/omitted defers to the deployment — and it gates the unresolvable-fundamentals policy as well as the symbol cap. A request may only *lower* the cap (`min(requested, JUNIPER_DATA_EQUITIES_MAX_SYMBOLS)`); `max_symbols=None` means "no request-side limit", not unbounded.

Default `EquitiesParams()` is the 503-name snapshot and **refuses**. Authorised cuts write `DatasetMeta.truncation` (`unit=symbols`, `reason=universe_exceeded_symbol_cap`). Prefix is alphabetical (or caller order). Extra: `pip install "juniper-data[equities]"`.

```python
EquitiesParams(symbols=["AAPL", "MSFT"])                         # fits; no annotation
EquitiesParams(allow_truncation=True)                            # first 14 alphabetical S&P names + meta.truncation
EquitiesParams(symbols=["AAPL", "MSFT", "AMZN"], max_symbols=2, allow_truncation=True)
```

> See: [REFERENCE.md -- Equities Symbol Cap](REFERENCE.md#equities-symbol-cap)

---

## Equities sequence for juniper-recurrence

The bare `equities_seq` defaults are untrainable by juniper-recurrence (NaN in `X` columns 7, 8 and 14). Send the documented bundle explicitly — the dataset half to juniper-data, the model half to juniper-recurrence:

```text
POST /v1/datasets              {"generator": "equities_seq", "params": {"symbols": ["AAPL"], "fundamentals_fill": "drop", "normalize_features": false, "regression_target": "log_return"}}
recurrence /v1/train|crossval  {"readout": "rff", "ridge": 1.0, "rff_features": 256, "rff_gamma": "median"}
```

The model fields are not juniper-data params; sent to `POST /v1/datasets` they are silently ignored. Under `fundamentals_fill="drop"`, keep `purchase_date` on or before `start_date` (or leave both at their defaults): a later purchase is refused with 400.

> See: [REFERENCE.md -- Equities Sequence: Recurrence-Ready Parameters](REFERENCE.md#equities-sequence-recurrence-ready-parameters)

---

## equities_seq task type

`equities_seq` is `regression` at generator **6.0.0**. `POST /v1/datasets` stores `task_type="regression"` and leaves `n_classes` and `class_distribution` null. The arrays still include a one-hot next-day direction (`y_*`) and a next-day close (`y_reg_*`). Flat `equities` stays `classification` at **5.0.0** (`n_classes` 2).

The dataset id is `equities_seq-6.0.0-<hash>` over generator, version, and params. A cache hit returns the stored meta. An `equities_seq-5.0.0-…` artifact keeps classification meta and is a different id. `GET /v1/generators` lists `version` and has no `task_type` field.

> See: [REFERENCE.md -- equities_seq Declared Regression](REFERENCE.md#equities_seq-declared-regression)

---

## Testing

| Marker                                      | Scope                             |
|---------------------------------------------|-----------------------------------|
| `unit`                                      | Fast isolated tests               |
| `integration`                               | Full workflow with real storage   |
| `performance`                               | Benchmarks (`--benchmark-enable`) |
| `slow`                                      | Tests > 1 second                  |
| `spiral` / `api` / `generators` / `storage` | Component-specific                |

Coverage thresholds: **80% aggregate** (default; set in `pyproject.toml` `[tool.coverage.report] fail_under` and CI `COVERAGE_FAIL_UNDER`) + **90% statement coverage per file and 95% pooled per sub-module** (CI only, `juniper-coverage-gap-map --enforce`; see [Coverage Gates](REFERENCE.md#coverage-gates)). The pre-push hook, `scripts/check_module_coverage.py`, enforces the aggregate and only warns below 85% per module.

> See: [REFERENCE.md -- Test Reference](REFERENCE.md#test-reference)

---

## Standalone generator imports

A generator subpackage must import in a **cold interpreter** (`import juniper_data.generators.csv_import` with nothing else loaded). `create_app` is lazy on `juniper_data.api` (PEP 562) so `from juniper_data.api.settings import get_settings` does not pull the routes. Restoring `from .app import create_app` in `api/__init__.py` re-opens the cycle (#316 / #333).

Do not import `juniper_data.api.app` or `juniper_data.api.routes` from generator code. Do not pre-import routes to make a test collect. Pin with `pytest juniper_data/tests/unit/test_no_import_cycles.py` — every assertion there is a **subprocess**; an in-process check cannot fail.

> See: [REFERENCE.md -- API Package Import Graph](REFERENCE.md#api-package-import-graph)

---

## DatasetMeta `n_val`

The store carries a validation partition and generators emit one; `n_val` reads `0` only for an artifact written before the change. The field is **defaulted** so legacy `.meta.json` still loads via `DatasetMeta(**meta_dict)`. `compute_shape_meta` reads `X_val` only if present and sets `n_samples = n_train + n_val + n_test`. Classification fallback without `y_full` must stack `y_val`. Sizing helpers (`partition_row_counts`, `split_three_way`) are on `main` (#353) and now wired -- `core/split.py` calls both. Do not invent `val_ratio`. Pins: `test_meta_dispatch.py`, on `main` since #358.

> See: [REFERENCE.md -- DatasetMeta n_val and Three-Partition Counts](REFERENCE.md#datasetmeta-n_val-and-three-partition-counts)

---

## Code Quality (Ruff)

juniper-data uses **ruff** (NOT black/isort/flake8). Config in `pyproject.toml`: line-length 320, target Python 3.12+ (py312), rule sets E, W, F, B, C4, I, UP, SIM, T20.

> See: [REFERENCE.md -- Code Quality Tools](REFERENCE.md#code-quality-tools)

---

## Logging and Observability

Metrics use `juniper_data_` namespace. Pattern: `juniper_data_<subsystem>_<name>_<unit>`. Add custom metrics in `juniper_data/api/observability.py` using `prometheus_client` (Counter, Gauge, Histogram).

`create_app` passes `telemetry={tracing, metrics, logs, operation_spans, auto_configure: False}` ([#454](https://github.com/pcalnon/juniper-data/pull/454), FastAPI 0.142.2). Leave that dict in place. `OTEL_EXPORTER_OTLP_*` does not export and does not log `FastAPI automatic telemetry configuration failed`. Prometheus (`JUNIPER_DATA_METRICS_ENABLED`) and Sentry (`JUNIPER_DATA_SENTRY_DSN`) are the observability path. FastAPI 0.141 and earlier have no native telemetry; there the keyword is ignored (FastAPI keeps unknown keywords in `app.extra`).

> See: `juniper_data/api/observability.py` | [FastAPI Native Telemetry](REFERENCE.md#fastapi-native-telemetry) | [Observability Guide](../../juniper-deploy/docs/OBSERVABILITY_GUIDE.md)

---

## Artifact streaming

`GET /v1/datasets/{id}/artifact` streams via `DatasetStore.open_artifact_stream` (APD-DATA-016 / #313). The method is **not** abstract: the base default is a whole `get_artifact_bytes` yielded as one chunk. Only `LocalFSDatasetStore` reads incrementally (1 MiB). `create_app` uses LocalFS; wrapping it in Cached silently reverts to a whole read. Absence must return `None` from the call — a check inside the generator becomes 200 + empty body. Content-Type is `application/zip` (`BINARY_MEDIA_TYPE`).

> See: [REFERENCE.md -- Artifact Streaming](REFERENCE.md#artifact-streaming)

---

## CI/CD and Pre-commit

| Hook                 | Stage        | Tool                                                                 |
|----------------------|--------------|----------------------------------------------------------------------|
| Lint                 | pre-commit   | `ruff check --fix`                                                   |
| Format               | pre-commit   | `ruff-format`                                                        |
| Type check (prod)    | pre-commit   | `mypy` (`--ignore-missing-imports --no-strict-optional`)             |
| Type check (tests)   | pre-commit   | `mypy` (relaxed)                                                     |
| Security scan        | pre-commit   | `bandit` (skips B101, B311)                                          |
| YAML/TOML validation | pre-commit   | `pre-commit-hooks` (check-yaml, check-toml, end-of-file-fixer, etc.) |
| YAML lint            | pre-commit   | `yamllint`                                                           |
| Shell lint           | pre-commit   | `shellcheck`                                                         |
| Coverage gate        | **pre-push** | 80% aggregate (env `COVERAGE_FAIL_UNDER`); modules below 85% only warn |
| SOPS guard           | pre-commit   | Block unencrypted `.env` files                                       |

GitHub Actions: `ci.yml`, `publish.yml`, `notify-consumers.yml`, `publish-image.yml`, `security-scan.yml`, `scheduled-tests.yml`, `codeql.yml`, `lockfile-update.yml`, `sequence-safety.yml`, `main-verify.yml`, `pr-base-branch-guard.yml`, `pr-budget-alarm.yml`, `agents-md-touch-up.yml`, `claude.yml`. `sequence-safety.yml` is a required check outside the Quality Gate; see [Sequence Safety (required check)](REFERENCE.md#sequence-safety-required-check). `main-verify.yml` runs after a merge to `main`, so it cannot block one. After PyPI succeeds, `notify-consumers.yml` dispatches `juniper-data-published` and waits for a consumer run. A dispatch `204` is not delivery. See [Consumer release notification](REFERENCE.md#consumer-release-notification). `publish-image.yml` is not a required check. Its serve-and-version gate is [Image serve-and-version gate](REFERENCE.md#image-serve-and-version-gate).

```bash
pre-commit install                       # install hooks (one-time)
pre-commit install --hook-type pre-push  # coverage gate (one-time)
```

---

## Troubleshooting

| Symptom                 | Cause              | Fix                                                      |
|-------------------------|--------------------|----------------------------------------------------------|
| `ruff` not found        | Dev extras missing | `pip install -e ".[dev]"`                                |
| 401 Unauthorized        | API keys set       | Pass `X-API-Key` header or unset `JUNIPER_DATA_API_KEYS`. A non-ASCII value is the same 401 (`Invalid API key.`), and ten of them from one IP in 60 s become 429. See [Non-ASCII API Keys](REFERENCE.md#non-ascii-api-keys). |
| 429 Too Many Requests   | Rate limiter (or failed-auth throttle) | Wait `Retry-After`; or raise `JUNIPER_DATA_RATE_LIMIT_WINDOW_SECONDS` / count; or `JUNIPER_DATA_RATE_LIMIT_ENABLED=false`. The failed-auth 429 is a different budget (10/60 s on 401s), and its `Retry-After` is at least 1, even with a fraction of a second left. After that window, the next 401 starts the count at 1. See [Rate-Limit Window](REFERENCE.md#rate-limit-window) and [Failed-Auth Throttle Retention](REFERENCE.md#failed-auth-throttle-retention). |
| An IP the failed-auth throttle blocked stops getting 429 inside its 60 s window | The 10,000-row table dropped that IP (oldest `window_start` first), or the process restarted. Each replica has its own table | No `JUNIPER_DATA_*` setting moves this budget. See [Failed-Auth Throttle Retention](REFERENCE.md#failed-auth-throttle-retention). |
| Storage path error      | Dir missing        | Set `JUNIPER_DATA_STORAGE_PATH` to writable path         |
| Artifact RSS scales with NPZ size | Store inherits base `open_artifact_stream` | Use LocalFS (default API store), or override like LocalFS; do not wrap LocalFS in Cached |
| Artifact 200 with empty body | Existence check moved inside the generator | Return `None` from `open_artifact_stream` before yielding |
| `ImportError: redis`    | Optional backend   | `pip install redis`                                      |
| Coverage pre-push fails | A failing test, aggregate below 80%, or a measured test file | Fix the test, or add tests; see `scripts/check_module_coverage.py` |
| Pre-push passes while a module is under 85% | The 85% line only warns. A pass that warned prints `PASS: aggregate >= 80.0%; K of N modules below 85.0% (warned above, not enforced)`; `PASS: All` is printed only when no module warned | Expected: the 85% line does not fail the push. CI's 90%/95% gate still can. See [Coverage Gates](REFERENCE.md#coverage-gates) |
| CI per-file coverage gate fails | A file below 90% statement coverage, or a sub-module below 95% pooled | Add tests for the files the log names; see [Coverage Gates](REFERENCE.md#coverage-gates) |
| `ImportError: cannot import name 'VERSION'` collecting a generator test in isolation | `api/__init__.py` eagerly imported `create_app` | Keep `create_app` lazy. Do not pre-import routes. See [API Package Import Graph](REFERENCE.md#api-package-import-graph) |
| `csv_import` 422 naming MB + `allow_truncation` | Source over the byte cap | Pass `"allow_truncation": true`, or set `JUNIPER_DATA_CSV_IMPORT_ALLOW_TRUNCATION=true`. A huge request `max_bytes` cannot raise the deployment ceiling. `meta.truncation is None` means complete. See [CSV Import Byte Cap](REFERENCE.md#csv-import-byte-cap). |
| Path traversal / file not found on `csv_import` | `file_path` outside `JUNIPER_DATA_IMPORT_DIR` | Put the file under the import dir and pass a relative path. This is not the 10 MB HTTP body limit. |
| Equities `422` / `InputTooLargeError` | Default universe is 503 names; cap is 14 | Pass `symbols` ≤ cap, or set `allow_truncation=true` / `JUNIPER_DATA_EQUITIES_ALLOW_TRUNCATION` |
| Equities generate hangs / times out | Uncached fan-out still costs ~2.1 s/symbol | Keep `use_cache=True`; do not raise the cap without re-measuring |
| Equities `total_shares` all zeros | SEC returned no facts under `fundamentals_fill="zero"` (the default is `"nan"` since 2026-09-05) | Check CIK / logs; try `fundamentals_fill="nan"`; do not read 0 as "no shares" |
| juniper-recurrence refuses an `equities_seq` artifact: `X_train has non-finite values` | Bare defaults: `fundamentals_fill="nan"` leaves NaN in `X` columns 7, 8 and 14 | Send the [recurrence-ready bundle](REFERENCE.md#equities-sequence-recurrence-ready-parameters) |
| Equities `400` naming `purchase_date`, `start_date` and `fundamentals_fill='drop'` | A purchase after the start under `drop` (W1.8): the rows before it have no cost basis | Set `purchase_date` on or before `start_date`, or use `fundamentals_fill="nan"` to keep those rows |
| `python-minor` PR: lockfile pins differ from `conf/requirements_ci.txt` | `lockfile-update.yml` runs `uv pip compile --upgrade` on every `dependabot/pip/**` push, even when `pyproject.toml` is untouched | Review `[dependabot skip] Update requirements.lock` as the Docker resolution. No such commit: either the upgraded compile reproduced the committed lockfile, or the Update Lockfile run logged a notice that the Dependabot secret store has no `CROSS_REPO_DISPATCH_TOKEN`. See [Dependency Update Workflow](../notes/DEPENDENCY_UPDATE_WORKFLOW.md) |
| No OTEL spans or metrics from the API | `create_app` sets FastAPI `telemetry` signals and `auto_configure` false ([#454](https://github.com/pcalnon/juniper-data/pull/454)) | Expected. Use Prometheus and Sentry. Leave the dict in place. See [FastAPI Native Telemetry](REFERENCE.md#fastapi-native-telemetry) |
| `FastAPI automatic telemetry configuration failed` at startup | `telemetry` was omitted on FastAPI 0.142+ and an `OTEL_EXPORTER_OTLP_*` endpoint is set without `opentelemetry-sdk` | Restore the five-flag opt-out. Startup still continues on that warning |
| Image publish: import is green, serve step fails | Metadata, `juniper_data.__version__`, and `/v1/health` `version` disagree, or the release tag (minus `v`) disagrees with `pyproject.toml` | The digest may already be in GHCR; the merge job writes no tag. See [Image serve-and-version gate](REFERENCE.md#image-serve-and-version-gate) |
| Image publish: `manifest list references` disagrees with `verified build digests` | The published list does not name exactly the linux images the build jobs verified. The merge job already resolves each pushed digest (an OCI index: the image plus a provenance attestation) to its one linux image before it compares | Look for a listed image no build job pushed, or a missing one. Do not compare pushed digests with the list directly: that fails every publish. See [Publish manifest gates](REFERENCE.md#publish-manifest-gates) |
| Image publish: `produced no X.Y.Z image tag` | A release applied `:latest` and the semver rules matched nothing | The tag has to be `vX.Y.Z` and match `pyproject.toml`. `:latest` alone does not pass |
| TestPyPI verify would accept the wrong `juniper-data` | A second index (`--extra-index-url` or a production PyPI fallback) with `--no-deps` only widens which copy pip accepts | Keep `--index-url https://test.pypi.org/simple/` and `juniper-data==<version>`. The step prints metadata and finds the package with `find_spec`; it does not compare that version with the tag. See [TestPyPI install check](REFERENCE.md#testpypi-install-check) |
| Publish run red, package already on PyPI | `notify-consumers` saw a dispatch `204` but no `juniper-data-published` run (or could not list runs) | Fix the listener (`repository_dispatch`, no `run-name:`) or the PAT, then `workflow_dispatch` the same `X.Y.Z`. Do not cut another release. See [Consumer release notification](REFERENCE.md#consumer-release-notification). |
| A release did not reach PyPI (its PyPI job failed, or its approval waited past 30 days) | `Publish to PyPI` never succeeded for the version | In this order: `gh workflow run publish.yml --repo pcalnon/juniper-data --ref v<version> -f republish_from_testpypi=true` (copies TestPyPI's files, builds nothing, and refuses unless the tag's newest release run passed both TestPyPI jobs; a tag cut before juniper-data#543, 2026-11-16, has no republish dispatch); if that fails, within 30 days of the release run, **Re-run failed jobs** on it (never "Re-run all jobs"); otherwise cut a new patch version. A TestPyPI job that failed on index lag: **Re-run failed jobs**; an install check that fails for real: a new patch version. A republish does not notify consumers: then `gh workflow run notify-consumers.yml --repo pcalnon/juniper-data --ref v<version> -f version=<version>`. See [Recovering a release that did not reach PyPI](ci_cd/CICD_MANUAL.md#recovering-a-release-that-did-not-reach-pypi) |
| A publish sha256 check fails | An index lists a file this run did not build, or one with another sha256; or the downloaded `dist/` is not what the build recorded | A TestPyPI check (before the PyPI upload) or the dist check failed: nothing reached PyPI, so do not publish that version from that run. `Verify PyPI serves exactly these files` runs after the PyPI upload, so the files are already on PyPI: compare PyPI's JSON with the run's `SHA256SUMS`, and if they differ, cut a new patch version. A JSON check that gives up after 20 attempts is index lag: **Re-run failed jobs** on the run whose check gave up (the release run, or the republish's dispatch run), within 30 days of that run. See [One artifact, checked against TestPyPI](ci_cd/CICD_MANUAL.md#one-artifact-checked-against-testpypi) |
| `ValueError: Object arrays cannot be loaded when allow_pickle=False` on an arc_agi download | Stored `arc_agi-3.0.0-*`: `task_ids` was `dtype=object` and `np.savez` pickled it | Generate again. The id is now `arc_agi-4.0.0-*`, `task_ids` is `<U`, and `n_classes` is null (`task_type="structured"`). Delete the old id when nothing names it. See [ARC-AGI Artifacts](REFERENCE.md#arc-agi-artifacts). |
| `equities_seq` meta has `task_type: regression` and `n_classes: null` | Generator 6.0.0 declares regression; `y_*` is still the one-hot direction | Expected. Flat `equities` stays classification at 5.0.0. A cached `equities_seq-5.0.0-…` id still has class meta. See [equities_seq Declared Regression](REFERENCE.md#equities_seq-declared-regression) |
| HF or Kaggle load has no `X_full`, or two ratio choices share one id | Before #422 (issue #411) the id was `hf-<name>-<rows>` and the arrays included `*_full` | Read the six partition keys. The id now hashes version `3.0.0` and the parameters. See [External Stores](REFERENCE.md#external-stores-decision-11-contract) |
| `ValueError` on `train_ratio` / `val_ratio` / `test_ratio` before any download | Sum above 1, `train_ratio` of 0, a ratio outside `[0, 1]`, or widened `float32` `0.8 / 0.1 / 0.1` | Pass Python floats that sum to at most 1, with `train_ratio` > 0 |

---

## Cross-References

- [API Reference](api/JUNIPER_DATA_API.md) | [Full Reference](REFERENCE.md) | [Quick Start](QUICK_START.md) | [AGENTS.md](../AGENTS.md) | [Ecosystem Cheatsheet](../../juniper-ml/docs/DEVELOPER_CHEATSHEET_JUNIPER-ML.md) | [Juniper CLAUDE.md](../../CLAUDE.md)
