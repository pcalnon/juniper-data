# Juniper Data User Manual

**Version:** 0.4.5
**Status:** Active
**Last Updated:** November 7, 2026
**Project:** Juniper Data - Dataset Generation Service

---

## Table of Contents

1. [Introduction](#introduction)
2. [Getting Started](#getting-started)
3. [Dataset Generators](#dataset-generators)
4. [REST API](#rest-api)
5. [Storage Backends](#storage-backends)
6. [Data Contract](#data-contract)
7. [Security](#security)
8. [Configuration](#configuration)
9. [Integration with Juniper Ecosystem](#integration-with-juniper-ecosystem)
10. [Troubleshooting](#troubleshooting)

---

## Introduction

### What is Juniper Data?

Juniper Data is the foundational data layer of the Juniper ecosystem. It generates, stores, and serves datasets used by juniper-cascor (neural network training backend) and JuniperCanopy (real-time monitoring dashboard).

### Key Features

- **8 Dataset Generators** -- Spiral, XOR, Gaussian, Circles, Checkerboard, CSV Import, MNIST, ARC-AGI
- **REST API** -- Full CRUD operations for dataset management via FastAPI on port 8100
- **Multiple Storage Backends** -- Local filesystem, PostgreSQL, Redis, HuggingFace, Kaggle, in-memory, cached
- **Reproducible Datasets** -- Deterministic ID generation from generator + version + parameter hash
- **NPZ Data Contract** -- Standardized binary format consumed by all Juniper services
- **Security** -- Optional API key authentication, rate limiting, CORS configuration
- **Observability** -- Optional Prometheus metrics and Sentry error tracking

### Architecture

```
juniper-canopy (8050) ──REST──> JuniperData (8100) <──REST── juniper-cascor (8200)
                                     │
                              8 Generators
                              8 Storage Backends
                              FastAPI REST Service
```

---

## Getting Started

### Prerequisites

- Python 3.12+ with Conda (JuniperData environment)
- `pip install -e ".[all]"` completed

If you haven't set up your environment yet, see [ENVIRONMENT_SETUP.md](ENVIRONMENT_SETUP.md).

### Starting the Service

```bash
conda activate JuniperData

# Development mode (with auto-reload)
python -m juniper_data --reload

# Production mode
uvicorn juniper_data.api.app:app --host 0.0.0.0 --port 8100
```

### CLI Options

```bash
python -m juniper_data --help
```

| Flag | Default | Description |
|------|---------|-------------|
| `--host` | `127.0.0.1` | Listen address |
| `--port` | `8100` | Service port |
| `--storage-path` | `./data/datasets` | Dataset storage directory |
| `--log-level` | `INFO` | Log verbosity: any of TRACE, VERBOSE, DEBUG, INFO, STATUS, AUDIT, WARNING, ERROR, CRITICAL, FATAL, in any case. It outranks `JUNIPER_DATA_LOG_LEVEL` |
| `--reload` | *(off)* | Auto-reload on code changes |

### Quick Verification

```bash
curl http://localhost:8100/v1/health
# {"status": "ok", "version": "0.4.2"}
```

---

## Dataset Generators

### Available Generators

| Generator | Description | Features | Classes |
|-----------|-------------|----------|---------|
| `spiral` | Multi-spiral classification | 2 (x, y) | n_spirals (default 2) |
| `xor` | XOR classification (4 quadrants) | 2 | 2 |
| `gaussian` | Mixture of Gaussians | 2 | configurable |
| `circles` | Concentric circles | 2 | 2 |
| `moon` | Two interleaving half-moons | 2 | 2 |
| `checkerboard` | 2D checkerboard pattern | 2 | 2 |
| `csv_import` | Import from CSV/JSON files | varies | varies |
| `equities` | Daily OHLCV plus SEC shares (optional extra; default cap 14 symbols) | 15 | 2 |
| `equities_seq` | Per-ticker windows of the equities columns | 15 | none (`regression`; `n_classes` is null from 6.0.0) |
| `multi_sine` | Sum of sinusoids, regular Δt | 1 | none (regression) |
| `mackey_glass` | Mackey–Glass delay equation, regular Δt | 1 | none (regression) |
| `ar_p` | Autoregressive AR(p), regular Δt | 1 | none (regression) |
| `irregular_sine` | Sinusoids sampled at jittered times | 1 | none (regression) |
| `delay_product` | Irregular sine whose target is an in-window product | 1 | none (regression) |
| `mnist` | MNIST / Fashion-MNIST | 784 (28x28) | 10 |
| `arc_agi` | ARC-AGI grid-to-grid maps | 900 when flattened (default) | none (`structured`; `n_classes` is null) |

The six sequence generators (`equities_seq` and the five synthetics) store `X_*` as `(n, lookback, n_features)`. Each window comes from one series, and the split follows the target time. Parameter defaults, the extra NPZ keys (`dt`, `target_dt`, `observed_mask`), and the 400 on a series too short for three windows are in [Sequence Windowing](REFERENCE.md#sequence-windowing).

`arc_agi` does not emit a class label. `y_*` is the padded output grid, the same shape as `X_*` (default `flatten_pairs` makes both `(n, 900)`). The artifact also carries `task_ids`, a unicode array aligned to `concatenate([X_train, X_val, X_test])`. A download that raises `Object arrays cannot be loaded when allow_pickle=False` is a stored `arc_agi-3.0.0-*` artifact; a new generate mints `arc_agi-4.0.0-*`. See [ARC-AGI Artifacts](REFERENCE.md#arc-agi-artifacts).

### Using Generators via API

**List available generators:**

```bash
curl http://localhost:8100/v1/generators
```

**Get parameter schema for a generator:**

```bash
curl http://localhost:8100/v1/generators/spiral/schema
```

**Generate a dataset:**

```bash
curl -X POST http://localhost:8100/v1/datasets \
  -H "Content-Type: application/json" \
  -d '{
    "generator": "spiral",
    "params": {
      "n_spirals": 2,
      "n_points_per_spiral": 100,
      "noise": 0.1,
      "seed": 42
    },
    "persist": true
  }'
```

### Using Generators via Python

```python
from juniper_data.generators.spiral import SpiralGenerator

generator = SpiralGenerator()
dataset = generator.generate(n_points=100, n_spirals=2, noise=0.1)
```

### Spiral Generator Parameters

The spiral generator is the primary generator used by the Juniper ecosystem:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_spirals` | int | 2 | Number of spiral classes |
| `n_points_per_spiral` | int | 100 | Points per spiral arm |
| `seed` | int | None | Random seed for reproducibility |
| `algorithm` | string | `"modern"` | `"modern"` or `"legacy_cascor"` |
| `noise` | float | 0.1 | Noise level |
| `radius` | float | 10.0 | Maximum radius (legacy mode) |
| `origin` | [float, float] | [0.0, 0.0] | Center offset |
| `n_rotations` | float | 1.5 | Number of full rotations |
| `clockwise` | bool | true | Spiral direction |
| `train_ratio` | float | 0.8 | Training set ratio |
| `test_ratio` | float | 0.2 | Test set ratio |
| `shuffle` | bool | true | Shuffle before splitting |

### Other Generator Examples

**XOR dataset:**

```bash
curl -X POST http://localhost:8100/v1/datasets \
  -H "Content-Type: application/json" \
  -d '{"generator": "xor", "params": {"n_points": 200, "noise": 0.1}}'
```

**Gaussian mixture:**

```bash
curl -X POST http://localhost:8100/v1/datasets \
  -H "Content-Type: application/json" \
  -d '{"generator": "gaussian", "params": {"n_clusters": 3, "n_points": 300}}'
```

**CSV import:**

Place the file under `JUNIPER_DATA_IMPORT_DIR` (default `/data/imports`). `file_path` is relative to that directory. Sources are bounded at **128 MiB** by default; an over-cap import is refused with HTTP **422** unless you opt in to truncation. See [CSV Import Byte Cap](REFERENCE.md#csv-import-byte-cap).

```bash
curl -X POST http://localhost:8100/v1/datasets \
  -H "Content-Type: application/json" \
  -d '{
    "generator": "csv_import",
    "params": {
      "file_path": "data.csv",
      "label_column": "label"
    }
  }'
```

Authorise a partial import (the resulting dataset is permanently annotated as truncated):

```bash
curl -X POST http://localhost:8100/v1/datasets \
  -H "Content-Type: application/json" \
  -d '{
    "generator": "csv_import",
    "params": {
      "file_path": "data.csv",
      "allow_truncation": true
    }
  }'
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `file_path` | string | *(required)* | Path relative to `JUNIPER_DATA_IMPORT_DIR` |
| `file_format` | string | `"auto"` | `"csv"`, `"json"`, or `"auto"` (from extension) |
| `label_column` | string | `"label"` | Label column name |
| `max_bytes` | int | `134217728` (128 MiB) | Per-request cap. May only **lower** `JUNIPER_DATA_CSV_IMPORT_MAX_BYTES`; a huge value cannot skip the ceiling |
| `allow_truncation` | bool \| null | `null` | Accept a prefix of the source when it exceeds the cap. Tri-state: `true` accepts, `false` refuses even where the deployment opted in, `null` (or omitted) defers to `JUNIPER_DATA_CSV_IMPORT_ALLOW_TRUNCATION` — itself `false` by default, so omitting the field still refuses on a default deployment |

The HTTP JSON body is still limited to 10 MB (`RequestBodyLimitMiddleware`). That is a different cap: the CSV is read from disk, not uploaded in the request.

### Equities sequence for juniper-recurrence

`equities` and `equities_seq` need the optional extra (`pip install "juniper-data[equities]"`). A deployment without it answers **501**. Both share one params model. The flat generator is classification (15 features, next-day direction in `y`, next-day regression in `y_reg`). `equities_seq` windows the same columns into `(W, L, 15)` and is declared **regression** (`n_classes` is null) from generator 6.0.0, which is on `main` after v0.16.0. The symbol cap is 14 unless truncation is opted in; see [Equities Symbol Cap](REFERENCE.md#equities-symbol-cap).

Bare `equities_seq` defaults are not trainable by juniper-recurrence. Columns 7, 8 and 14 of `X` (`total_shares`, `market_cap`, `days_since_report`) are NaN before each ticker's first SEC filing, and the consumer refuses non-finite `X_train`. Send the dataset half explicitly:

```bash
curl -X POST http://localhost:8100/v1/datasets \
  -H "Content-Type: application/json" \
  -d '{
    "generator": "equities_seq",
    "params": {
      "symbols": ["AAPL"],
      "fundamentals_fill": "drop",
      "normalize_features": false,
      "regression_target": "log_return"
    }
  }'
```

`normalize_features: false` restates the default. The model fields (`readout`, `ridge`, `rff_features`, `rff_gamma`) go on the juniper-recurrence train or cross-validation request. This service ignores them if they are sent here.

Under `fundamentals_fill="drop"`, `purchase_date` must be on or before `start_date`, or both left at their defaults (`2000-01-01` and `2000-01-03`). A purchase at least one weekday later is **400**, `detail` starting `Invalid parameters:` and naming both dates and the fill mode. The check runs before the dataset id is hashed, so it does not download and it does not return an older cached artifact. `"nan"` and `"zero"` still accept a later purchase and keep a NaN `cost_basis` on the rows before it. The refusal is on `main` after v0.16.0 (`CHANGELOG.md` `[Unreleased]`); a 0.16.0 deployment still mints that request under `drop`, with a NaN `cost_basis` on the rows before the purchase.

The bundle, the weekday rule, and the pins: [Equities Sequence: Recurrence-Ready Parameters](REFERENCE.md#equities-sequence-recurrence-ready-parameters).

---

## REST API

### Endpoint Summary

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/v1/health` | GET | Health check |
| `/v1/health/live` | GET | Liveness probe (Kubernetes) |
| `/v1/health/ready` | GET | Readiness probe (Kubernetes) |
| `/v1/generators` | GET | List available generators |
| `/v1/generators/{name}/schema` | GET | Get parameter schema |
| `/v1/datasets` | POST | Create dataset (or return cached dataset) |
| `/v1/datasets` | GET | List dataset IDs |
| `/v1/datasets/filter` | GET | Filter metadata by generator/tags/date/name/version |
| `/v1/datasets/stats` | GET | Aggregate dataset statistics |
| `/v1/datasets/versions` | GET | List all versions for a logical dataset name |
| `/v1/datasets/latest` | GET | Get latest version for a logical dataset name |
| `/v1/datasets/batch-create` | POST | Create multiple datasets |
| `/v1/datasets/batch-delete` | POST | Delete multiple datasets |
| `/v1/datasets/batch-tags` | PATCH | Update tags on multiple datasets |
| `/v1/datasets/batch-export` | POST | Export multiple datasets as ZIP |
| `/v1/datasets/cleanup-expired` | POST | Delete expired datasets |
| `/v1/datasets/{id}` | GET | Get dataset metadata |
| `/v1/datasets/{id}` | DELETE | Delete dataset |
| `/v1/datasets/{id}/access` | GET | Access counters (`access_count`, `last_accessed_at`) |
| `/v1/datasets/{id}/artifact` | GET | Download NPZ artifact |
| `/v1/datasets/{id}/preview` | GET | Preview samples as JSON |
| `/v1/datasets/{id}/tags` | PATCH | Add/remove tags on one dataset |

For complete API documentation with request/response schemas, see [JUNIPER_DATA_API.md](api/JUNIPER_DATA_API.md).

### Named Dataset Versioning Workflow

Use logical names when you need explicit dataset evolution over time:

1. Create with `POST /v1/datasets` and include `"name": "my-experiment"`.
2. The service assigns `meta.dataset_version` sequentially for persisted datasets with the same name (`1`, `2`, ...).
3. Use `GET /v1/datasets/versions?name=my-experiment` to inspect full history.
4. Use `GET /v1/datasets/latest?name=my-experiment` to resolve the current latest version.

Lineage fields in metadata:

- `dataset_name`: Logical grouping key.
- `dataset_version`: Auto-assigned integer version.
- `parent_dataset_id`: Optional parent pointer for explicit derivation links.
- `description`, `created_by`: Optional provenance context.

### Dataset Lifecycle

1. **Create** -- `POST /v1/datasets` with generator name and parameters
2. **Inspect** -- `GET /v1/datasets/{id}` for metadata, `/preview` for samples
3. **Download** -- `GET /v1/datasets/{id}/artifact` for the NPZ binary
4. **Delete** -- `DELETE /v1/datasets/{id}` to remove

### Caching Behavior

Datasets are cached by their deterministic ID (SHA-256 hash of generator name + version + parameters). Requesting the same parameters returns the existing dataset without regeneration:

```bash
# First call: generates and stores
curl -X POST http://localhost:8100/v1/datasets \
  -d '{"generator": "spiral", "params": {"seed": 42}}'
# Returns: dataset_id = "spiral-1.0.0-a1b2c3d4..."

# Second call with same params: returns existing
curl -X POST http://localhost:8100/v1/datasets \
  -d '{"generator": "spiral", "params": {"seed": 42}}'
# Returns: same dataset_id = "spiral-1.0.0-a1b2c3d4..."
```

---

## Storage Backends

### Available Backends

| Backend | Module | Best For |
|---------|--------|----------|
| **LocalFSDatasetStore** | `storage.local_fs` | Development, standalone deployment |
| **InMemoryDatasetStore** | `storage.memory` | Testing (no persistence) |
| **CachedDatasetStore** | `storage.cached` | Production (wraps any backend with in-memory cache) |
| **PostgresDatasetStore** | `storage.postgres_store` | Shared multi-service storage |
| **RedisDatasetStore** | `storage.redis_store` | Fast caching layer |
| **HuggingFaceDatasetStore** | `storage.hf_store` | Read-only Hugging Face Hub load |
| **KaggleDatasetStore** | `storage.kaggle_store` | Read-only Kaggle CSV load |

### Hugging Face and Kaggle loads

These two classes are library adapters. The API process does not construct them, and `POST /v1/datasets` cannot name `huggingface` or `kaggle`.

`load_hf_dataset` and `load_kaggle_dataset` return the six partition arrays (`X_train`, `y_train`, `X_val`, `y_val`, `X_test`, `y_test`) at `generator_version` `3.0.0`. They do not emit `X_full` or `y_full`. The default carve is `0.8 / 0.1 / 0.1`. A ratio the carve cannot honour raises `ValueError` before the download. An omitted seed is repeatable and reuses one dataset id. When scaling is on, it is fit on the train partition only, so validation and test values can fall outside `[0, 1]`.

The arrays are stored in the cache store you pass. The default cache is in-memory and does not survive the process. Kaggle also needs API credentials (`~/.kaggle/kaggle.json`, or `KAGGLE_USERNAME` and `KAGGLE_KEY`).

See [External Stores: Decision-11 Contract](REFERENCE.md#external-stores-decision-11-contract).

### Common Interface

All storage backends implement the `DatasetStore` abstract base class:

```python
class DatasetStore:
    def save(self, dataset_id, meta, arrays) -> None: ...
    def get_meta(self, dataset_id) -> DatasetMeta: ...
    def get_artifact_bytes(self, dataset_id) -> bytes: ...
    def exists(self, dataset_id) -> bool: ...
    def delete(self, dataset_id) -> None: ...
    def list_ids(self) -> list[str]: ...
```

### Default Configuration

The API service uses `LocalFSDatasetStore` by default, storing NPZ artifacts in `JUNIPER_DATA_STORAGE_PATH` (default: `./data/datasets`).

### PostgreSQL Backend Behavior (`PostgresDatasetStore`)

`PostgresDatasetStore` splits storage into:

- Metadata in PostgreSQL (`datasets` table)
- Artifacts on disk (`{artifact_path}/{dataset_id}.npz`)

On `save`, it stages the artifact to `{dataset_id}.npz.tmp`, writes metadata in a DB transaction, then atomically renames the temp file to the final `.npz` before commit.

Practical implications:

1. If artifact finalize/rename fails, metadata is rolled back (no metadata/artifact split state).
2. For existing `dataset_id`, stored `dataset_name` and `dataset_version` remain canonical on upsert.
3. For new named datasets, version is allocated from DB as `MAX(dataset_version) + 1` for that name.
4. For `persist=false` API requests with a name, version is previewed but not stored.

Operational constraints:

- `artifact_path` must be writable.
- Keep temp and final artifact files on the same filesystem for atomic rename behavior.
- Install backend dependency: `pip install psycopg2-binary`.

---

## Data Contract

### NPZ Artifact Schema

All datasets conform to this standardized format, which serves as the primary data contract between Juniper Data and its consumers:

| Key | Shape | Dtype | Description |
|-----|-------|-------|-------------|
| `X_train` | `(n_train, n_features)` | `float32` | Training features |
| `y_train` | `(n_train, n_classes)` | `float32` | Training labels (one-hot) |
| `X_test` | `(n_test, n_features)` | `float32` | Test features |
| `y_test` | `(n_test, n_classes)` | `float32` | Test labels (one-hot) |

Truncation is **not** an NPZ key. An authorised `csv_import` prefix is recorded on `DatasetMeta.truncation` (JSON metadata) after the route pops the reserved channel. `None` means the source was imported whole. See [CSV Import Byte Cap](REFERENCE.md#csv-import-byte-cap).

### Label Encoding

Labels are **one-hot encoded**:

```python
# 2-class problem:
# Class 0: [1.0, 0.0]
# Class 1: [0.0, 1.0]

# 3-class problem:
# Class 0: [1.0, 0.0, 0.0]
# Class 1: [0.0, 1.0, 0.0]
# Class 2: [0.0, 0.0, 1.0]
```

Each row sums to 1.0 and contains exactly one 1.0 value.

### Schema Guarantees

Juniper Data guarantees:

1. All arrays are `float32` dtype
2. `X_*` is 2-dimensional `(n, n_features)` for tabular generators and
   **3-dimensional** `(n, lookback, n_features)` for the sequence generators
   (`ar_p`, `delay_product`, `equities_seq`, `irregular_sine`, `mackey_glass`,
   `multi_sine`). Check `meta.sequence` rather than assuming a rank.
3. `y_*` arrays have shape `(n, n_classes)` -- or `(n, 1)` for regression targets
4. `y_*` classification arrays are valid one-hot encodings (each row sums to 1.0)
5. `X_train`, `X_val` and `X_test` are all present and all non-empty
6. The three partitions ARE the dataset: there is no whole-set array to compare them
   against, and `meta.n_samples` equals `n_train + n_val + n_test`. A consumer that
   wants the whole set concatenates the three, in that order.
7. `arc_agi` is an exception to 1 and 3. `task_type` is `structured`, so `n_classes`
   and `class_distribution` are null, and `y_*` is the padded output grid rather than
   a one-hot. `task_ids` is unicode, not `float32`. See
   [ARC-AGI Artifacts](REFERENCE.md#arc-agi-artifacts).

`equities_seq` at generator 6.0.0 (on `main` after v0.16.0; the 0.16.0 release still serves 5.0.0 with classification meta) is declared `regression`. `meta.n_classes` and `meta.class_distribution` are null, while `y_*` is still a one-hot next-day direction beside `y_reg_*` (next-day close, or the return selected by `regression_target`). Flat `equities` stays classification at generator 5.0.0. `GET /v1/generators` lists `version` and has no `task_type` field. A stored `equities_seq-5.0.0-…` artifact keeps the class meta it was written with. See [equities_seq Declared Regression](REFERENCE.md#equities_seq-declared-regression).

### Loading Artifacts

**From file:**

```python
import numpy as np

with np.load("dataset.npz") as data:
    X_train = data["X_train"]  # (160, 2) float32
    y_train = data["y_train"]  # (160, 2) float32
    X_test = data["X_test"]    # (40, 2) float32
    y_test = data["y_test"]    # (40, 2) float32
```

**From API response:**

```python
import io
import numpy as np
import requests

response = requests.get(f"{BASE_URL}/v1/datasets/{dataset_id}/artifact")
with np.load(io.BytesIO(response.content)) as data:
    X_train = data["X_train"]
    y_train = data["y_train"]
```

**Converting to PyTorch:**

```python
import torch
import numpy as np

with np.load("dataset.npz") as data:
    X_train = torch.from_numpy(data["X_train"])  # torch.float32
    y_train = torch.from_numpy(data["y_train"])  # torch.float32
```

---

## Security

### API Key Authentication

When `JUNIPER_DATA_API_KEYS` is set, all non-health endpoints require an API key:

```bash
# Set API keys (JSON list)
export JUNIPER_DATA_API_KEYS='["my-secret-key-1", "my-secret-key-2"]'

# Make authenticated requests
curl -H "X-API-Key: my-secret-key-1" http://localhost:8100/v1/datasets
```

Health endpoints (`/v1/health`, `/v1/health/live`, `/v1/health/ready`) are always accessible without authentication.

A non-ASCII `X-API-Key` does not match an ASCII configured key. The service answers **401** with `{"detail": "Invalid API key."}`. Ten such failures from one IP inside 60 seconds become **429**. See [Non-ASCII API Keys](REFERENCE.md#non-ascii-api-keys).

### Rate Limiting

```bash
export JUNIPER_DATA_RATE_LIMIT_ENABLED=true
export JUNIPER_DATA_RATE_LIMIT_REQUESTS_PER_MINUTE=60
```

When enabled, clients exceeding the rate limit receive `429 Too Many Requests`.

### CORS

```bash
# Allow specific origins
export JUNIPER_DATA_CORS_ORIGINS='["http://localhost:8050", "http://localhost:3000"]'

# Allow all (default, development only)
export JUNIPER_DATA_CORS_ORIGINS='["*"]'
```

### Input Validation

All request parameters are validated using Pydantic models. Invalid inputs return `400 Bad Request` or `422 Unprocessable Entity` with descriptive error messages. An over-cap `csv_import` source is also **422**, with a **string** `detail` (not the schema-validation list). See [CSV Import Byte Cap](REFERENCE.md#csv-import-byte-cap). `equities` / `equities_seq` with `fundamentals_fill="drop"` and a `purchase_date` at least one weekday after `start_date` is **400** (string `detail`), decided before the cache lookup. See [Equities Sequence: Recurrence-Ready Parameters](REFERENCE.md#equities-sequence-recurrence-ready-parameters).

---

## Configuration

### Settings Source

Settings are managed by Pydantic `BaseSettings` in `juniper_data/api/settings.py`. All settings use the `JUNIPER_DATA_` prefix.

### Complete Configuration Table

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `JUNIPER_DATA_HOST` | string | `127.0.0.1` | Listen address |
| `JUNIPER_DATA_PORT` | int | `8100` | Service port |
| `JUNIPER_DATA_STORAGE_PATH` | string | `./data/datasets` | Dataset artifact storage |
| `JUNIPER_DATA_LOG_LEVEL` | string | `INFO` | Log verbosity (the `--log-level` names) |
| `JUNIPER_DATA_LOG_MODE` | string | by context | `12factor` (stdout only) or `custom` (a per-process file and the console); REFERENCE.md § Logging |
| `JUNIPER_DATA_API_KEYS` | JSON list | *(none)* | API key list for auth |
| `JUNIPER_DATA_RATE_LIMIT_ENABLED` | bool | `false` | Enable rate limiting |
| `JUNIPER_DATA_RATE_LIMIT_REQUESTS_PER_MINUTE` | int | `60` | Rate limit threshold |
| `JUNIPER_DATA_CORS_ORIGINS` | JSON list | `["*"]` | CORS allowed origins |
| `JUNIPER_DATA_METRICS_ENABLED` | bool | `false` | Prometheus metrics |
| `JUNIPER_DATA_SENTRY_DSN` | string | *(none)* | Sentry error tracking |
| `JUNIPER_DATA_IMPORT_DIR` | string | `/data/imports` | Root for `csv_import` files |
| `JUNIPER_DATA_CSV_IMPORT_MAX_BYTES` | int | `134217728` | `csv_import` byte-cap ceiling (128 MiB); a request may only lower it |
| `JUNIPER_DATA_CSV_IMPORT_ALLOW_TRUNCATION` | bool | `false` | Deployment-wide opt-in to a partial import |

---

## Integration with Juniper Ecosystem

### Consumers

| Service | Relationship | Connection |
|---------|-------------|------------|
| **juniper-cascor** | Requests training datasets | `JUNIPER_DATA_URL=http://localhost:8100` |
| **juniper-canopy** | Requests visualization datasets | `JUNIPER_DATA_URL=http://localhost:8100` |
| **juniper-data-client** | Python client library | `pip install juniper-data-client` |

### Data Flow

```
juniper-data generates datasets
    -> Stores as NPZ artifacts
    -> Serves via REST API
        -> juniper-cascor downloads for training
        -> juniper-canopy downloads for visualization
```

### Docker Deployment

For full-stack deployment with all Juniper services:

```bash
git clone https://github.com/pcalnon/juniper-deploy.git
cd juniper-deploy && docker compose up --build
```

In Docker, services communicate using internal DNS (`http://juniper-data:8100`).

---

## Troubleshooting

### Service Won't Start

**Port already in use:**

```bash
lsof -i :8100
# Kill the conflicting process, or use --port flag
python -m juniper_data --port 8101
```

**Missing API dependencies:**

```bash
pip install -e ".[api]"
```

### Dataset Generation Fails

**Unknown generator name:**

```bash
# List available generators
curl http://localhost:8100/v1/generators
```

**Invalid parameters:**

Check the generator's parameter schema:

```bash
curl http://localhost:8100/v1/generators/spiral/schema
```

**`Object arrays cannot be loaded when allow_pickle=False`:**

The id is an `arc_agi-3.0.0-*` artifact. `task_ids` in that generation was pickled. A new generate mints `arc_agi-4.0.0-*`, which loads with `allow_pickle=False`. The old id is not rewritten; delete it when nothing still names it. See [ARC-AGI Artifacts](REFERENCE.md#arc-agi-artifacts).

**`400` naming `purchase_date`, `start_date`, and `fundamentals_fill='drop'`:** under `drop`, the purchase is at least one weekday after the start, so the rows before it have no cost basis. Put `purchase_date` on or before `start_date` (the defaults already satisfy this), or use `fundamentals_fill="nan"` to keep those rows. This is not a download failure: the request is refused before the cache is read.

**juniper-recurrence reports `X_train has non-finite values` on an `equities_seq` artifact:** the dataset was created from the bare defaults (`fundamentals_fill="nan"`). Recreate it with the [recurrence-ready bundle](REFERENCE.md#equities-sequence-recurrence-ready-parameters). Sending `readout` / `ridge` / `rff_features` / `rff_gamma` to `POST /v1/datasets` does not change the artifact.

### Storage Issues

**Disk full:**

```bash
# Check storage usage
du -sh ./data/datasets/

# Clean old datasets
curl -X DELETE http://localhost:8100/v1/datasets/{old_dataset_id}
```

**Permission denied:**

```bash
mkdir -p ./data/datasets
chmod 755 ./data/datasets
```

### Connection Issues from Other Services

**juniper-cascor or juniper-canopy can't connect:**

1. Verify the service is running: `curl http://localhost:8100/v1/health`
2. Check the `JUNIPER_DATA_URL` environment variable in the consumer
3. Verify firewall/network rules allow port 8100
4. In Docker, use `http://juniper-data:8100` instead of `localhost`

### CSV import refused or truncated

**`422` naming a megabyte size and `allow_truncation`:** the on-disk source is over the byte cap (default 128 MiB) and neither the request nor the deployment opted in to a partial import. This is not a server fault.

Remedies:

1. Pass `"allow_truncation": true` in `params` (the dataset will be a prefix, permanently recorded on `meta.truncation`).
2. Set `JUNIPER_DATA_CSV_IMPORT_ALLOW_TRUNCATION=true` for every request on that deployment.
3. Raise `JUNIPER_DATA_CSV_IMPORT_MAX_BYTES` (the deployment ceiling) only if you also accept the memory cost — the loader is not streaming. A request `max_bytes` can only **lower** that ceiling; sending `max_bytes: 10000000000` still 422s.
4. Confirm the file lives under `JUNIPER_DATA_IMPORT_DIR` and `file_path` is relative to it. An absolute path outside that directory is path traversal, not a byte-cap refusal.

**Still 422 after setting a huge `max_bytes`:** the deployment value is a hard ceiling (`min(request, deployment)`). Generated clients that serialise schema defaults also send `max_bytes=134217728` on every request; that cannot raise a *lower* operator ceiling. Change the env var, not the request, if you meant to lift the bound.

**`meta.truncation` is a dict after a successful import:** the caller (or the deployment) authorised a prefix. `None` means complete. Do not treat a successful 201 as "the whole file was imported" without checking this field.

Details: [CSV Import Byte Cap](REFERENCE.md#csv-import-byte-cap).

---

## End of User Manual
