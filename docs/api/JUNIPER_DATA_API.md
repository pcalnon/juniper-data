# JuniperData API Reference

**Version:** 0.4.5
**Last Updated:** 2026-12-04
**Base URL:** `http://localhost:8100`  
**API Prefix:** `/v1`

---

## Table of Contents

1. [Overview](#overview)
2. [API Versioning Strategy](#api-versioning-strategy)
3. [Health Endpoints](#health-endpoints)
4. [Generators Endpoints](#generators-endpoints)
5. [Datasets Endpoints](#datasets-endpoints)
6. [NPZ Artifact Schema](#npz-artifact-schema)
7. [Error Handling](#error-handling)
8. [Client Examples](#client-examples)

---

## Overview

JuniperData is a dataset generation and management service for the Juniper ecosystem. It provides a REST API for generating, storing, and serving datasets used by juniper-cascor (neural network backend) and JuniperCanopy (web dashboard).

### API Characteristics

- **Protocol:** HTTP/1.1
- **Data Format:** JSON (metadata), NPZ (binary artifacts)
- **Encoding:** UTF-8
- **CORS:** Enabled (configurable)
- **Authentication:** None (internal service)

### Configuration

| Environment Variable        | Default           | Description               |
| --------------------------- | ----------------- | ------------------------- |
| `JUNIPER_DATA_HOST`         | `0.0.0.0`         | Host to bind              |
| `JUNIPER_DATA_PORT`         | `8100`            | Port to bind              |
| `JUNIPER_DATA_STORAGE_PATH` | `./data/datasets` | Dataset storage directory |
| `JUNIPER_DATA_LOG_LEVEL`    | `INFO`            | Logging level             |
| `JUNIPER_DATA_CORS_ORIGINS` | `["*"]`           | Allowed CORS origins      |

---

## API Versioning Strategy

### Current Version

**v1** - All endpoints are prefixed with `/v1/`

### Versioning Policy

1. **Semantic Versioning**: The API follows [SemVer](https://semver.org/):
   - **MAJOR** version for incompatible API changes
   - **MINOR** version for backward-compatible functionality additions
   - **PATCH** version for backward-compatible bug fixes

2. **URL Versioning**: Major versions are indicated in the URL path (`/v1/`, `/v2/`, etc.)

3. **Backward Compatibility Guarantees** — **in force from juniper-data 1.0.** While the package
   is `0.x`, `/v1` may change incompatibly: every such change is flagged with an uppercase
   **BREAKING** marker in `CHANGELOG.md`, the way SemVer treats a `0.y` minor. The Overtoad ruling
   2026-09-23, taken when the defect-register arc's rulings (the access counters leaving the
   metadata representation, RFC 9457 errors, 200 on dataset reuse) were found to conflict with
   the unconditional wording this section had. From 1.0 on:
   - Response fields will NOT be removed within a major version
   - New optional fields MAY be added to responses
   - New optional parameters MAY be added to requests
   - Existing endpoints will NOT change behavior within a major version

4. **Deprecation Policy** — **in force from juniper-data 1.0**, as item 3 is. Before 1.0 no
   advance notice is promised: a breaking change needs only a CHANGELOG **BREAKING** entry.
   From 1.0 on:
   - Deprecated features will be announced at least 2 minor versions in advance
   - Deprecated endpoints will return a `Deprecation` header
   - Old API versions will be supported for at least 6 months after a new major version

5. **Breaking Changes** (from 1.0, require a major version bump; before 1.0, a CHANGELOG
   **BREAKING** entry):
   - Removing an endpoint
   - Removing a response field
   - Changing the type of a response field
   - Changing the NPZ artifact schema
   - Changing default behavior of existing parameters

---

## Health Endpoints

### GET /v1/health

Combined health check endpoint (backward compatible).

**Response:**

```json
{
  "status": "ok",
  "version": "0.4.0"
}
```

**Status Codes:**

- `200 OK` - Service is healthy

---

### GET /v1/health/live

Liveness probe for container orchestration.

Used by Kubernetes/Docker to determine if the container should be restarted.

**Response:**

```json
{
  "status": "alive"
}
```

**Status Codes:**

- `200 OK` - Process is running

**Docker Configuration:**

```yaml
healthcheck:
  test: ["CMD", "curl", "-f", "http://localhost:8100/v1/health/live"]
  interval: 30s
  timeout: 10s
  retries: 3
  start_period: 5s
```

---

### GET /v1/health/ready

Readiness probe for container orchestration.

Used by Kubernetes/Docker to determine if the container can accept traffic.

**Response:**

```json
{
  "status": "ready",
  "version": "0.4.0"
}
```

**Status Codes:**

- `200 OK` - Service is ready to accept requests

**Kubernetes Configuration:**

```yaml
readinessProbe:
  httpGet:
    path: /v1/health/ready
    port: 8100
  initialDelaySeconds: 5
  periodSeconds: 10
livenessProbe:
  httpGet:
    path: /v1/health/live
    port: 8100
  initialDelaySeconds: 5
  periodSeconds: 30
```

---

## Generators Endpoints

### GET /v1/generators

List registered dataset generators.

**Response:**

```json
[
  {
    "name": "spiral",
    "version": "1.0.0",
    "description": "Multi-spiral classification dataset generator",
    "available": true
  }
]
```

`available` reports whether the generator's optional dependencies are present in the running deployment (e.g. `mnist` requires the Hugging Face `datasets` package; `equities` / `equities_seq` require the `equities` extra). Creating a dataset with an unavailable generator returns `501 Not Implemented` with an install hint.

---

### GET /v1/generators/{name}/schema

Get the JSON schema for a generator's parameters.

**Path Parameters:**

- `name` (string): Generator name (e.g., `spiral`)

**Response:**

```json
{
  "properties": {
    "n_spirals": {
      "default": 2,
      "description": "Number of spiral arms",
      "minimum": 2,
      "title": "N Spirals",
      "type": "integer"
    },
    "n_points_per_spiral": {
      "default": 100,
      "description": "Points per spiral arm",
      "minimum": 1,
      "title": "N Points Per Spiral",
      "type": "integer"
    },
    "algorithm": {
      "default": "modern",
      "enum": ["modern", "legacy_cascor"],
      "title": "Algorithm",
      "type": "string"
    }
  },
  "title": "SpiralParams",
  "type": "object",
  "available": true
}
```

`available` is an additive top-level key (JSON Schema consumers ignore unknown keywords) reporting whether the generator's optional dependencies are present in the running deployment.

**Status Codes:**

- `200 OK` - Schema returned
- `404 Not Found` - Unknown generator name

---

## Datasets Endpoints

### POST /v1/datasets

Create a new dataset or retrieve an existing one with matching parameters. The existence check
is made again, under the store's locks, just before the save: when another request created the
same dataset while this one was generating, nothing is written and that dataset is returned.

**Request Body:**

```json
{
  "generator": "spiral",
  "params": {
    "n_spirals": 2,
    "n_points_per_spiral": 100,
    "seed": 42,
    "algorithm": "modern",
    "noise": 0.25,
    "sizing_mode": "additive",
    "val_percent": 40.0,
    "test_percent": 30.0
  },
  "persist": true,
  "tags": ["baseline", "can-def-005"],
  "ttl_seconds": 86400,
  "name": "spiral-baseline",
  "description": "Reference dataset for model comparisons",
  "created_by": "ml-platform",
  "parent_dataset_id": "spiral-1.0.0-previous..."
}
```

**Request Fields:**

| Field | Type | Required | Description |
| ----- | ---- | -------- | ----------- |
| `generator` | string | Yes | Generator name (e.g., `spiral`) |
| `params` | object | No | Generator-specific parameters |
| `persist` | boolean | No | Whether to persist to storage (default: `true`) |
| `tags` | array[string] | No | Dataset tags for filtering and organization |
| `ttl_seconds` | integer | No | Dataset time-to-live in seconds (minimum `1`) |
| `name` | string | No | Logical dataset name used for version tracking |
| `description` | string | No | Free-text description (max 500 chars) |
| `created_by` | string | No | Creator identifier (max 100 chars) |
| `parent_dataset_id` | string | No | Parent dataset ID for lineage tracking |

**Spiral Generator Parameters:**

| Parameter             | Type           | Default    | Description                     |
| --------------------- | -------------- | ---------- | ------------------------------- |
| `n_spirals`           | int            | 2            | Number of spiral classes        |
| `n_points_per_spiral` | int            | 97           | Points per spiral               |
| `seed`                | int            | 42           | Random seed for reproducibility |
| `algorithm`           | string         | `"modern"`   | `"modern"` or `"legacy_cascor"` |
| `noise`               | float          | 0.25         | Noise level                     |
| `radius`              | float          | 10.0         | Maximum radius (legacy mode)    |
| `origin`              | [float, float] | [0.0, 0.0]   | Center offset                   |
| `n_rotations`         | float          | 3.0          | Number of full rotations        |
| `clockwise`           | bool           | true         | Spiral direction                |
| `sizing_mode`         | string         | `"additive"` | `"additive"` or `"carve"` -- see **Partition sizing** below |
| `val_percent`         | float          | 40.0         | Additive mode: validation rows as a percentage of the train count |
| `test_percent`        | float          | 30.0         | Additive mode: test rows as a percentage of the train count |
| `train_ratio`         | float          | 0.8          | Carve mode: training share of a fixed total |
| `val_ratio`           | float          | 0.0          | Carve mode: validation share of a fixed total |
| `test_ratio`          | float          | 0.2          | Carve mode: test share of a fixed total |
| `shuffle`             | bool           | true         | Shuffle before splitting        |

#### Partition sizing

Every dataset is partitioned **three ways** -- `train`, `val`, `test`. `val` is the
in-loop split (early stopping, candidate selection); `test` is touched once, at the end.
Two sizing models decide how many rows each gets, selected by `sizing_mode`:

- **`additive`** (the default). The generator's native size knob -- for spiral,
  `n_points_per_spiral` -- denotes the **train** count. `val` and `test` are
  *additional* rows, sized as percentages of it (`val_percent` / `test_percent`,
  defaulting to 40 / 30). Asking for more validation data does not take rows away
  from training.
- **`carve`**. The conventional division of one fixed total by `train_ratio` /
  `val_ratio` / `test_ratio`. Used where the row count is not ours to choose --
  an imported CSV, MNIST, ARC-AGI -- and those generators accept **only** this
  mode, refusing `additive` rather than pretending a native knob exists.

Ratios always denote absolute dataset rows regardless of which mode produced them.

**CSV Import Generator Parameters** (`generator: "csv_import"`):

`file_path` is relative to `JUNIPER_DATA_IMPORT_DIR` (default `/data/imports`). The source is an on-disk file, not an HTTP upload. See [CSV Import Byte Cap](../REFERENCE.md#csv-import-byte-cap).

| Parameter | Type | Default | Description |
| --------- | ---- | ------- | ----------- |
| `file_path` | string | *(required)* | Path relative to the import directory |
| `file_format` | string | `"auto"` | `"csv"`, `"json"`, or `"auto"` |
| `label_column` | string | `"label"` | Label column name |
| `feature_columns` | array[string] \| null | `null` | Feature columns (`null` = all except the label) |
| `max_bytes` | int | `134217728` (128 MiB) | Per-request byte cap. May only **lower** `JUNIPER_DATA_CSV_IMPORT_MAX_BYTES` (`min(request, deployment)`). A generated client that serialises schema defaults cannot raise a tighter operator ceiling. |
| `allow_truncation` | bool \| null | `null` | Accept a prefix when the source exceeds the cap. **Tri-state** (APD-DATA-052): `true` accepts; `false` refuses for this request even where `JUNIPER_DATA_CSV_IMPORT_ALLOW_TRUNCATION` is set; `null` (or omitted) defers to that deployment setting, which is `false` by default. |

**Response:**

```json
{
  "dataset_id": "spiral-1.0.0-a1b2c3d4e5f6...",
  "generator": "spiral",
  "meta": {
    "dataset_id": "spiral-1.0.0-a1b2c3d4e5f6...",
    "generator": "spiral",
    "generator_version": "1.0.0",
    "params": {
      "n_spirals": 2,
      "n_points_per_spiral": 100,
      "seed": 42
    },
    "n_samples": 200,
    "n_features": 2,
    "n_classes": 2,
    "n_train": 160,
    "n_test": 40,
    "class_distribution": {"0": 100, "1": 100},
    "artifact_formats": ["npz"],
    "created_at": "2026-02-05T12:00:00.000000",
    "checksum": "4bf28dcf4f5eb0866b7f2e4d3d4a2d4d4bbf2e8ab6f6fb4112d59bd95af3f412",
    "dataset_name": "spiral-baseline",
    "dataset_version": 3,
    "parent_dataset_id": "spiral-1.0.0-previous...",
    "description": "Reference dataset for model comparisons",
    "created_by": "ml-platform",
    "tags": ["baseline", "can-def-005"],
    "ttl_seconds": 86400,
    "expires_at": "2026-02-06T12:00:00.000000"
  },
  "artifact_url": "/v1/datasets/spiral-1.0.0-a1b2c3d4e5f6.../artifact"
}
```

`meta` carries no `access_count` / `last_accessed_at`: the access counters are not part of any
metadata representation (APD-DATA-032) and are read from
[`GET /v1/datasets/{id}/access`](#get-v1datasetsidaccess).

**Status Codes:**

- `201 Created` - Dataset created or retrieved
- `400 Bad Request` - Unknown generator or invalid parameters. This includes `equities` and `equities_seq` when `fundamentals_fill` is `"drop"` and `purchase_date` is at least one weekday after `start_date`. See [Equities drop with a later purchase_date](#equities-drop-with-a-later-purchase_date).
- `422 Unprocessable Content` - Schema-invalid request **or** `csv_import` source over its byte cap without an opt-in. Schema failures carry `detail` as a **list**; the over-cap refusal carries `detail` as a **string** naming the size, the cap, and `allow_truncation`. See [CSV Import Byte Cap](../REFERENCE.md#csv-import-byte-cap).
- `501 Not Implemented` - Generator's optional dependencies are missing in this deployment (the `detail` carries an actionable install hint, e.g. `pip install datasets` for `mnist`)

**Caching Behavior:**

Datasets are cached by a deterministic ID. `generate_dataset_id` hashes the generator name, the registry version, and params, and the id is `{generator}-{version}-{hash}`. The same parameters return the stored meta and do not regenerate.

`equities_seq` is version `6.0.0` with `task_type` `regression`, so a current create stores `n_classes` and `class_distribution` as `null`. The NPZ still has a one-hot next-day direction in `y_*` and a next-day close in `y_reg_*`. Flat `equities` stays `classification` at `5.0.0`. An `equities_seq-5.0.0-…` id keeps its old class meta; a current create resolves under `equities_seq-6.0.0-`. `GET /v1/generators` returns `version` and does not return `task_type`. See [equities_seq Declared Regression](../REFERENCE.md#equities_seq-declared-regression).

**Versioning Behavior (named datasets):**

- If `name` is provided, the service assigns `dataset_version` using stored datasets with the same `dataset_name`.
- Only persisted datasets (`persist=true`) advance the stored version sequence.
- The first stored version is `1`; subsequent stored versions increment by 1.
- Repeating an identical create request returns the cached dataset and preserves its existing version (no new version is assigned).

---

### GET /v1/datasets

List stored dataset IDs.

**Query Parameters:**

- `limit` (int, optional): Maximum IDs to return (default: `100`, max: `1000`)
- `offset` (int, optional): Number of IDs to skip (default: `0`)

**Query Parameters:**

- `limit` (int, optional): Maximum IDs to return (default: `100`, range: `1..1000`)
- `offset` (int, optional): Number of IDs to skip (default: `0`)

**Response:**

```json
[
  "spiral-1.0.0-a1b2c3d4e5f6...",
  "spiral-1.0.0-f6e5d4c3b2a1..."
]
```

The endpoint returns dataset IDs only. Use `GET /v1/datasets/{id}` for metadata.

---

### GET /v1/datasets/filter

Filter dataset metadata by generator, tags, creation time, size, and version fields.

**Query Parameters:**

| Parameter | Type | Default | Description |
| --------- | ---- | ------- | ----------- |
| `generator` | string | `null` | Filter by generator name |
| `tags` | string | `null` | Comma-separated tags (for example, `prod,baseline`) |
| `tags_match` | string | `"any"` | Tag matching mode: `any` or `all` |
| `created_after` | datetime | `null` | Include datasets created at/after timestamp |
| `created_before` | datetime | `null` | Include datasets created at/before timestamp |
| `min_samples` | integer | `null` | Minimum `n_samples` |
| `max_samples` | integer | `null` | Maximum `n_samples` |
| `include_expired` | boolean | `false` | Include TTL-expired datasets |
| `dataset_name` | string | `null` | Filter by logical dataset name |
| `dataset_version` | integer | `null` | Filter by version number |
| `limit` | integer | `100` | Page size (`1..1000`) |
| `offset` | integer | `0` | Page offset. Mutually exclusive with `cursor`. |
| `cursor` | string | `null` | Opaque token from a previous response's `next_cursor`. Stable under concurrent writes. |

**Response:**

```json
{
  "datasets": [
    {
      "dataset_id": "spiral-1.0.0-a1b2c3d4e5f6...",
      "generator": "spiral",
      "generator_version": "1.0.0",
      "params": {"n_spirals": 2, "seed": 42},
      "n_samples": 200,
      "n_features": 2,
      "n_classes": 2,
      "n_train": 160,
      "n_test": 40,
      "class_distribution": {"0": 100, "1": 100},
      "artifact_formats": ["npz"],
      "created_at": "2026-02-05T12:00:00.000000",
      "checksum": "f95ad2200996f29c4f9f48f2e7f1844f36f31472f17032cae78363493ee4f4b3",
      "dataset_name": "spiral-baseline",
      "dataset_version": 1
    }
  ],
  "total": 1,
  "limit": 100,
  "offset": 0
}
```

---

### GET /v1/datasets/versions

List all stored versions for a logical dataset name.

**Query Parameters:**

- `name` (string, required): Logical dataset name

**Response:**

```json
{
  "dataset_name": "spiral-baseline",
  "versions": [
    {"dataset_id": "spiral-...111", "dataset_name": "spiral-baseline", "dataset_version": 1},
    {"dataset_id": "spiral-...222", "dataset_name": "spiral-baseline", "dataset_version": 2}
  ],
  "total": 2,
  "latest_version": 2
}
```

`versions` are sorted by `dataset_version` ascending.

---

### GET /v1/datasets/latest

Get metadata for the latest stored version of a logical dataset name.

**Query Parameters:**

- `name` (string, required): Logical dataset name

**Response:**

Returns the same metadata representation `GET /v1/datasets/{id}` serves for that version, with
the same `ETag`, `Cache-Control` and precondition handling — except that this route records no
access, for a 200 or a 304, as it never has.

- **`Content-Location: /v1/datasets/<dataset_id>`** — names the canonical URI of the version
  returned (APD-DATA-029), so a client knows which dataset the body is. It does not merge cache
  entries: a cache keys by the request URI (RFC 9111), so `/latest` and `/{id}` are still cached
  separately. A `307` to the canonical URI was ruled out: it costs every caller a round trip.

```json
{
  "dataset_id": "spiral-...222",
  "dataset_name": "spiral-baseline",
  "dataset_version": 2
}
```

**Status Codes:**

- `200 OK` - Latest version metadata returned
- `304 Not Modified` - `If-None-Match` matched; `Content-Location` is still sent
- `404 Not Found` - No versions exist for the requested name
- `412 Precondition Failed` - `If-Match` did not match

---

### Additional Dataset Management Endpoints

The dataset router also includes operational endpoints:

| Endpoint | Method | Purpose |
| -------- | ------ | ------- |
| `/v1/datasets/stats` | GET | Aggregate dataset statistics |
| `/v1/datasets/batch-delete` | POST | Delete multiple datasets by ID |
| `/v1/datasets/batch-create` | POST | Create multiple datasets in one request |
| `/v1/datasets/batch-tags` | PATCH | Add/remove tags across multiple datasets |
| `/v1/datasets/batch-export` | POST | Export multiple NPZ artifacts as a ZIP |
| `/v1/datasets/cleanup-expired` | POST | Delete all expired datasets |
| `/v1/datasets/{id}/tags` | PATCH | Add/remove tags for a single dataset |

See endpoint models in `juniper_data/core/models.py` and route behavior in `juniper_data/api/routes/datasets.py`.

---

### GET /v1/datasets/filter

Filter datasets and return full metadata results with pagination.

**Query Parameters (all optional):**

- `generator` - Exact generator name
- `tags` - Comma-separated tags (example: `baseline,prod`)
- `tags_match` - `any` (OR) or `all` (AND), default `any`
- `created_after` - ISO datetime lower bound
- `created_before` - ISO datetime upper bound
- `min_samples` - Minimum sample count
- `max_samples` - Maximum sample count
- `include_expired` - Include expired datasets (`false` by default)
- `dataset_name` - Logical dataset name filter
- `dataset_version` - Exact dataset version filter
- `limit` - Page size (default `100`, max `1000`)
- `offset` - Pagination offset (default `0`); mutually exclusive with `cursor`
- `cursor` - Opaque token from a previous response's `next_cursor` (see **Ordering and pagination** below)

**Response:**

```json
{
  "datasets": [
    {
      "dataset_id": "spiral-1.0.0-a1b2c3...",
      "generator": "spiral",
      "dataset_name": "spiral-baseline",
      "dataset_version": 3,
      "created_at": "2026-02-05T12:00:00.000000"
    }
  ],
  "total": 1,
  "limit": 100,
  "offset": 0
}
```

---

### GET /v1/datasets/versions

List all versions for a logical dataset name.

**Query Parameters:**

- `name` (string, required): Dataset name to list versions for

**Response:**

```json
{
  "dataset_name": "spiral-baseline",
  "versions": [
    {"dataset_id": "spiral-1.0.0-v1...", "dataset_version": 1},
    {"dataset_id": "spiral-1.0.0-v2...", "dataset_version": 2},
    {"dataset_id": "spiral-1.0.0-v3...", "dataset_version": 3}
  ],
  "total": 3,
  "latest_version": 3
}
```

---

### GET /v1/datasets/latest

Get the latest stored version for a logical dataset name. Carries `ETag`, `Cache-Control` and
`Content-Location` as described in the first `GET /v1/datasets/latest` section above.

**Query Parameters:**

- `name` (string, required): Dataset name

**Status Codes:**

- `200 OK` - Latest version metadata returned
- `304 Not Modified` - `If-None-Match` matched
- `404 Not Found` - No versions found for the provided name

---

#### Ordering and pagination

Results are ordered **newest first**, ties broken by `dataset_id` ascending. That second
key matters: sorting on `created_at` alone is not a total order, so datasets sharing a
timestamp used to come back in whatever sequence the storage layer happened to enumerate.

Every response carries `next_cursor` — the position of the last returned row in that
order. There are two ways to page:

| | Behaviour |
|---|---|
| `offset` | Re-slices the current result set. A dataset created or deleted before the offset shifts every later page, so a row can be **returned twice or skipped**. Fine for a one-shot page; unsafe for a full walk of a live collection. |
| `cursor` | Asks for the rows strictly after a named position. Inserts and deletes ahead of the cursor cannot shift it, so a full walk neither repeats nor skips. |

Pass `cursor` **or** `offset`, never both — a request carrying both is rejected with `400`,
because a cursor already determines where the page starts. A cursor the service did not
issue is also a `400`. Treat the token as opaque: it is not a stable identifier, and its
encoding may change. **Known issue:** a cursor whose timestamp carries no timezone, and a
`created_after` without one, are answered `500`, not `400`.

```bash
# Stable walk of the whole collection.
curl "$BASE/v1/datasets/filter?limit=100" | jq -r '.next_cursor'
curl "$BASE/v1/datasets/filter?limit=100&cursor=<next_cursor>"
```

### GET /v1/datasets/stats

Get aggregate statistics across stored datasets.

**Response:**

```json
{
  "total_datasets": 42,
  "total_samples": 8400,
  "by_generator": {"spiral": 30, "xor": 12},
  "by_tag": {"baseline": 10, "prod": 8},
  "oldest_created_at": "2026-02-01T10:00:00.000000",
  "newest_created_at": "2026-02-06T17:30:00.000000",
  "expired_count": 3
}
```

---

### POST /v1/datasets/batch-create

Create multiple datasets in one request.

Each item is processed independently. A failure in one item does not fail the whole batch.

**Status codes:**

| Status | When |
|--------|------|
| `201 Created` | At least one dataset was created (`total_created > 0`), whether or not other items failed. |
| `200 OK` | No dataset was created (`total_created == 0`). The batch was processed; read `results` for the per-item reason. |
| `422 Unprocessable Entity` | The request itself is invalid — e.g. an empty `datasets` list, or more than 50 items. |

`200` is not an error status here. Because every item reports its own outcome, the body is
the authority for what happened; the status line only distinguishes "something was created"
from "nothing was". A caller that checks only the status must not read `201` as a guarantee
that *every* item succeeded — inspect `total_failed`.

**Request Body:**

```json
{
  "datasets": [
    {
      "generator": "spiral",
      "params": {"n_spirals": 2, "seed": 42},
      "persist": true,
      "name": "batch-exp",
      "tags": ["baseline"]
    },
    {
      "generator": "unknown-generator",
      "params": {},
      "persist": true
    }
  ]
}
```

**Response:**

```json
{
  "results": [
    {
      "index": 0,
      "dataset_id": "spiral-1.0.0-a1b2c3d4e5f6a7b8",
      "generator": "spiral",
      "success": true,
      "error": null,
      "artifact_url": "/v1/datasets/spiral-1.0.0-a1b2c3d4e5f6a7b8/artifact"
    },
    {
      "index": 1,
      "dataset_id": null,
      "generator": "unknown-generator",
      "success": false,
      "error": "Unknown generator 'unknown-generator'. Available: ['spiral', ...]",
      "artifact_url": null
    }
  ],
  "total_created": 1,
  "total_failed": 1
}
```

---

### POST /v1/datasets/batch-delete

Delete multiple datasets by ID.

**Request Body:**

```json
{
  "dataset_ids": ["spiral-1.0.0-a1...", "spiral-1.0.0-b2..."]
}
```

**Response:**

```json
{
  "deleted": ["spiral-1.0.0-a1..."],
  "not_found": ["spiral-1.0.0-b2..."],
  "total_deleted": 1
}
```

---

### PATCH /v1/datasets/batch-tags

Add/remove tags on multiple datasets. `If-Match` / `If-None-Match` are not evaluated here; for a
conditional tag edit, use [`PATCH /v1/datasets/{id}/tags`](#patch-v1datasetsidtags). Each
dataset's edit is applied under the same locks as that route's, so a batch edit never lands
between a conditional edit's check and its write. A dataset removed between its edit's read and
its write is reported in `not_found`, not `updated`, unless the removal lands between the store's
own existence check and its write.

**Request Body:**

```json
{
  "dataset_ids": ["spiral-1.0.0-a1...", "spiral-1.0.0-b2..."],
  "add_tags": ["prod"],
  "remove_tags": ["stale"]
}
```

---

### POST /v1/datasets/batch-export

Export multiple artifacts as a ZIP archive of `*.npz` files.

**Request Body:**

```json
{
  "dataset_ids": ["spiral-1.0.0-a1...", "spiral-1.0.0-b2..."]
}
```

**Status Codes:**

- `200 OK` - ZIP archive returned (`application/zip`)
- `404 Not Found` - None of the requested dataset IDs exist

**Partial exports:** a `200` does **not** guarantee every requested dataset is in the
archive. An id can be absent because it did not exist when the request was received, or
because it was deleted while the archive was being streamed.

When anything is missing, the archive carries an extra member, `manifest.json`:

```json
{
  "requested": ["spiral-1.0.0-a1...", "spiral-1.0.0-b2...", "spiral-1.0.0-gone..."],
  "exported": ["spiral-1.0.0-a1...", "spiral-1.0.0-b2..."],
  "missing": {"spiral-1.0.0-gone...": "not_found"}
}
```

`missing` maps each absent id to a reason: `not_found` (absent when the request was
received) or `vanished_during_export` (deleted mid-stream). `requested` always equals
`exported` plus the keys of `missing`, so a caller can reconcile without guessing.

**A complete export contains no `manifest.json`** — its presence *is* the signal that
something is missing, and an archive with every requested dataset is byte-for-byte what
this endpoint has always returned. Callers that only read `*.npz` members are unaffected
either way.

The manifest lives inside the archive rather than in a header because the response is
streamed: the status line and headers are sent before the first artifact is read, so
neither can report a dataset that disappears later.

---

### POST /v1/datasets/cleanup-expired

Delete all datasets currently past their `expires_at` timestamp.

**Response:**

```json
["spiral-1.0.0-expired1...", "spiral-1.0.0-expired2..."]
```

---

### GET /v1/datasets/{id}

Get metadata for a specific dataset.

**Path Parameters:**

- `id` (string): Dataset ID

**Response:**

```json
{
  "dataset_id": "spiral-1.0.0-a1b2c3d4e5f6...",
  "generator": "spiral",
  "generator_version": "1.0.0",
  "params": {...},
  "n_samples": 200,
  "n_features": 2,
  "n_classes": 2,
  "n_train": 160,
  "n_test": 40,
  "class_distribution": {"0": 100, "1": 100},
  "artifact_formats": ["npz"],
  "created_at": "2026-02-05T12:00:00.000000",
  "checksum": "4bf28dcf4f5eb0866b7f2e4d3d4a2d4d4bbf2e8ab6f6fb4112d59bd95af3f412",
  "dataset_name": "spiral-baseline",
  "dataset_version": 3
}
```

`meta.truncation` is omitted from the spiral example because it is `null` on a complete dataset. After an authorised `csv_import` prefix it is a dict (`truncated`, `reason`, `bytes_read`, `bytes_total`, `cap_bytes`, `records_imported`) persisted with the artifact. See [CSV Import Byte Cap](../REFERENCE.md#csv-import-byte-cap).

**Validators and caching (APD-DATA-017 / -032):**

- **`ETag`** — strong: the SHA-256 of the exact response body, quoted. It changes when, and only
  when, a byte of the representation changes — a tag edit moves it, a read does not. That is
  why the access counters are **not** in this body: they changed on every read, so no strong
  validator could describe it. They are served by [`GET /v1/datasets/{id}/access`](#get-v1datasetsidaccess).
- **`Cache-Control: private, no-cache`** — keep the body, revalidate before each use. `private`
  because the API key travels in `X-API-Key`, which a shared cache is not obliged to treat as
  authentication.
- **`If-None-Match`** — send a held `ETag` (or a list, or `*`; `W/` prefixes compare weakly; a
  list may span several header lines) and a match is answered `304 Not Modified` with no body. A
  304 still counts as an access. A field that is not `*` or a well-formed entity-tag list (only
  spaces and tabs may surround either: a `*` wrapped in anything else, such as NBSP, NEL or a
  control character, is not `*`), or is longer than 8192 characters (all its lines joined), names
  nothing here: the full body is served.
- **`If-Match`** — the current representation must carry one of the listed tags, compared
  STRONGLY (a `W/` tag never matches), or the answer is `412 Precondition Failed`. A malformed or
  over-long field fails the same way. Evaluated before `If-None-Match` (RFC 9110 §13.2.2); a 412 is
  not an access.

**Status Codes:**

- `200 OK` - Metadata returned
- `304 Not Modified` - `If-None-Match` matched the current `ETag`; no body
- `404 Not Found` - Dataset not found (preconditions are never evaluated for a missing dataset)
- `412 Precondition Failed` - `If-Match` did not match

---

### GET /v1/datasets/{id}/access

The access counters of one dataset — where they live since APD-DATA-032. They are still
maintained, exactly where they always were — every `GET /v1/datasets/{id}` and every artifact
download that answers 200 or 304 (a 412 reads nothing and records nothing, and neither does a
download whose stored metadata leads out of the storage root); `/latest`, `/filter` and
`/versions` never recorded an access — and they are no longer part of any metadata
representation. A read hands its access to a thread of its own and does not wait for it to be
recorded; this endpoint waits for those already handed over, so its counters include every read
answered before it.

**Response** (`Cache-Control: no-store`):

```json
{
  "dataset_id": "spiral-1.0.0-a1b2c3d4e5f6...",
  "access_count": 4,
  "last_accessed_at": "2026-09-22T20:31:08.114000Z"
}
```

Reading this endpoint is **not** itself recorded as an access.

**Status Codes:**

- `200 OK` - Counters returned
- `404 Not Found` - Dataset not found

---

### GET /v1/datasets/{id}/artifact

Download the dataset as an NPZ file.

**Path Parameters:**

- `id` (string): Dataset ID

**Response:**

- **Content-Type:** `application/zip` (the published binary media type, `BINARY_MEDIA_TYPE`)
- **Body:** Binary NPZ file
- **`ETag`** — **weak**, `W/"<checksum>"`: the dataset's stored `checksum`, which is **not the
  SHA-256 of these bytes**. The checksum is taken over a canonical serialization of the *arrays*
  (uncompressed, keys sorted); stores serve a compressed one, and identical arrays re-serialized
  (another numpy or zlib, another key order) can differ in bytes under the same checksum. "Same
  content, possibly different bytes" is what a weak validator means (Overtoad ruling 2026-09-23).
  `If-None-Match` compares weakly, so revalidation works; `If-Match` compares strongly, so on this
  route it can match only `*`. A dataset with no stored checksum gets no `ETag`. A truly strong
  artifact validator — each store recording the SHA-256 of the bytes it writes — is a known gap.
- **`Cache-Control: private, no-cache`**, and `If-None-Match` / `If-Match` as for
  [`GET /v1/datasets/{id}`](#get-v1datasetsid). `If-None-Match: *` answers 304 even for a dataset
  with no checksum — `*` matches any current representation. When the store confirms the dataset
  exists (on the default store, metadata AND artifact on disk), preconditions are evaluated before
  the artifact is opened, so a revalidation costs no artifact I/O; on the default store a deleted
  artifact is a 404, never a 304. The in-memory, Redis and Postgres stores' `exists()` checks the
  metadata alone, so on them a dataset whose artifact is gone can still be answered with a 304.
  An orphaned artifact — its metadata gone, the file still there — is still served,
  so its preconditions are still evaluated, against no validator: `If-Match: *` holds and
  `If-None-Match: *` is a 304, while any listed tag names nothing, so another `If-Match` is a 412.
  A dataset with neither metadata nor artifact is a 404 whatever the headers say. If the metadata
  cannot be read — a corrupt document, or a metadata file that leads out of the storage root,
  which the store refuses to follow — the artifact is still served, without an `ETag`, and a
  conditional request for it is judged as for an orphan. The access is still recorded, unless
  the metadata leads out of the storage root: there is no readable document to count it in. A
  malformed dataset ID is a `400`, as on every other route. A stored file that leads out of the
  storage root is a server fault: for the `.npz` itself here, and on every other route but the
  two batch routes, the answer is `500 Internal Server Error`. Batch delete lists such an ID in
  `not_found`, and batch-create reports the item as failed. A metadata document that does not
  parse is still answered `400` on the routes that read it — a known issue.

**Status Codes:**

- `200 OK` - Artifact returned
- `304 Not Modified` - `If-None-Match` matched the stored checksum (or was `*`); no body
- `404 Not Found` - Dataset not found
- `412 Precondition Failed` - `If-Match` did not match
- `500 Internal Server Error` - The stored `.npz` leads out of the storage root

---

### GET /v1/datasets/{id}/preview

Get a JSON preview of dataset samples.

**Path Parameters:**

- `id` (string): Dataset ID

**Query Parameters:**

- `n` (int, optional): Number of samples to return (default: 100, max: 1000)

**Response:**

```json
{
  "n_samples": 10,
  "X_sample": [[0.5, 0.3], [0.2, -0.4], ...],
  "y_sample": [[1.0, 0.0], [0.0, 1.0], ...]
}
```

**Status Codes:**

- `200 OK` - Preview returned
- `404 Not Found` - Dataset not found

---

### DELETE /v1/datasets/{id}

Delete a dataset.

`If-Match` is **not evaluated** here: the delete proceeds whatever the header names, although
[`GET /v1/datasets/{id}`](#get-v1datasetsid) serves a strong `ETag` a client could send back. Only
[`PATCH /v1/datasets/{id}/tags`](#patch-v1datasetsidtags) honours preconditions today. The delete
does take that route's locks, so it lands before or after a conditional tag edit, never between
its check and its write.

**Path Parameters:**

- `id` (string): Dataset ID

**Status Codes:**

- `204 No Content` - Dataset deleted
- `404 Not Found` - Dataset not found

---

### PATCH /v1/datasets/{id}/tags

Add/remove tags on a single dataset.

**Request Body:**

```json
{
  "add_tags": ["golden", "prod"],
  "remove_tags": ["stale"]
}
```

The response is the updated metadata representation and carries its **new** `ETag`, so a client
can hold the edited copy without a second read, and `Content-Location: /v1/datasets/<id>`
naming the resource that `ETag` describes (the request target, `.../tags`, has no GET of its own).

**Optimistic concurrency.** Send the `ETag` of the copy you edited from as `If-Match`: if the
dataset has changed since — a concurrent tag edit — the answer is `412 Precondition Failed` and
nothing is written. The check runs against the current metadata inside the same locks as the
write, and every route that creates, edits or deletes a dataset — this one,
[`POST /v1/datasets`](#post-v1datasets), [`POST /v1/datasets/batch-create`](#post-v1datasetsbatch-create),
[`PATCH /v1/datasets/batch-tags`](#patch-v1datasetsbatch-tags),
[`DELETE /v1/datasets/{id}`](#delete-v1datasetsid), batch delete and expired-dataset cleanup —
takes those locks too, so the check cannot pass and then lose the race — on one host: the
default store's cross-process lock is a per-host `flock`, and the Redis and Postgres stores have
none, so for them the guarantee holds within one process. It does not hold for
`CachedDatasetStore`, whose cache fills write without either lock. The service runs on the default
(LocalFS) store today. A dataset removed by something outside those locks — a file deleted by
hand, another host — between the read and the write is a `404`, not a `200` with an `ETag`, unless
the removal lands between the store's own existence check and its write. `If-None-Match` naming
the current representation (`*` included) is also a 412 here, not a 304 — the RFC 9110 §13.1.2
rule for a method other than GET. A header the server
cannot read — not `*` or a well-formed entity-tag list (only spaces and tabs may surround
either), or longer than 8192 characters — is a 412 too, `If-Match` or `If-None-Match`: a write
does not proceed under a condition the server could not read.

This is the **only write that honours preconditions today**. `If-Match` sent to
[`DELETE /v1/datasets/{id}`](#delete-v1datasetsid), to `PATCH /v1/datasets/batch-tags`, or to any
other write is not evaluated.

**Status Codes:**

- `200 OK` - Updated metadata returned
- `404 Not Found` - Dataset not found, or gone by the time of the write
- `412 Precondition Failed` - A precondition failed; nothing was written

---

## NPZ Artifact Schema

The NPZ artifact is the primary data contract between JuniperData and its consumers (juniper-cascor, JuniperCanopy).

### Keys and Shapes

| Key       | Shape                     | Dtype     | Description                   |
| --------- | ------------------------- | --------- | ----------------------------- |
| `X_train` | `(n_train, n_features)`   | `float32` | Training features             |
| `y_train` | `(n_train, n_classes)`    | `float32` | Training labels (one-hot)     |
| `X_val`   | `(n_val, n_features)`     | `float32` | Validation features (in-loop) |
| `y_val`   | `(n_val, n_classes)`      | `float32` | Validation labels (one-hot)   |
| `X_test`  | `(n_test, n_features)`    | `float32` | Test features                 |
| `y_test`  | `(n_test, n_classes)`     | `float32` | Test labels (one-hot)         |

`X_val` / `y_val` are **not optional**. A consumer that early-stops on `X_test`
because `X_val` was absent is selecting on the split it reports, and its reported
score is no longer held out. Consumers should refuse an artifact without them
rather than fall back.

### Spiral Dataset Specifics

For spiral datasets:

- `n_features = 2` (x, y coordinates)
- `n_classes = n_spirals` (typically 2)
- `n_samples = n_spirals × n_points_per_spiral`

### Label Encoding

Labels are **one-hot encoded**:

```python
# Class 0: [1.0, 0.0]
# Class 1: [0.0, 1.0]
```

Each row sums to 1.0 and contains exactly one 1.0 value.

### Loading Example

```python
import numpy as np

# Load from file
with np.load("dataset.npz") as data:
    X_train = data["X_train"]  # (194, 2) float32  -- 2 spirals x 97 points
    y_train = data["y_train"]  # (194, 2) float32
    X_val = data["X_val"]      # (78, 2)  float32  -- 40% of train, additively
    y_val = data["y_val"]      # (78, 2)  float32
    X_test = data["X_test"]    # (58, 2)  float32  -- 30% of train, additively
    y_test = data["y_test"]    # (58, 2)  float32

# Load from API response
import io
response = requests.get(f"{BASE_URL}/v1/datasets/{dataset_id}/artifact")
with np.load(io.BytesIO(response.content)) as data:
    X_train = data["X_train"]
    y_train = data["y_train"]
```

### PyTorch Conversion

```python
import torch

with np.load("dataset.npz") as data:
    X_train = torch.from_numpy(data["X_train"])  # torch.float32
    y_train = torch.from_numpy(data["y_train"])  # torch.float32
```

### Schema Validation

JuniperData guarantees:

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

Guarantee 6 has now been rewritten twice in one day, and the second rewrite is the
reason it is stated over the partitions rather than over an array. It read
`len(X_train) + len(X_test) == len(X_full)` while the contract was two-way; 0.13.0
made that `len(X_train) + len(X_val) + len(X_test) == len(X_full)`; decision 11 then
removed `X_full`, invalidating the right-hand side. An invariant expressed over a
DERIVED array is only as durable as that array.

`X_full` / `y_full` are no longer emitted. Stored artifacts produced before
2026-09-05 still carry them and readers tolerate that — but nothing requires them,
and no new artifact has them. Artifacts remain distinguishable without unpacking:
every generator that gained the `val` partition bumped its `generator_version` to
`2.0.0`, and that version is hashed into the `dataset_id`.

---

## Error Handling

### Error Response Format

Every error response is a JSON object with a `detail` key. **`detail` has two shapes, and
which one you get depends on the status code** — check the type before consuming it.

Most errors carry a human-readable **string**:

```json
{
  "detail": "Unknown generator 'nope'. Available: ['spiral', ...]"
}
```

A schema `422` carries a **list of per-field error objects**, so a caller can report which field
failed and why:

```json
{
  "detail": [
    {"type": "missing", "loc": ["body", "generator"], "msg": "Field required"}
  ]
}
```

An over-cap `csv_import` is also `422`, but `detail` is a **string** (the `InputTooLargeError`
message: source size, cap, and `allow_truncation` as the remedy). Check the type of `detail`
before iterating. `batch-create` copies that string into the per-item `error` field.

This split is a known limitation, not an accident: unifying the two shapes requires a
response envelope (RFC 9457 problem details), which is tracked separately. `juniper-data-client`
already handles both — it renders the list as `body.generator: Field required` for the
exception message while leaving the structure intact on `exc.detail`.

### Common Status Codes

| Code                        | Description                                      | `detail` shape |
| --------------------------- | ------------------------------------------------ | -------------- |
| `200 OK`                    | Request succeeded                                | —              |
| `201 Created`               | Resource created                                 | —              |
| `204 No Content`            | Resource deleted                                 | —              |
| `400 Bad Request`           | Schema-valid, but semantically wrong             | `str`          |
| `404 Not Found`             | Resource not found                               | `str`          |
| `422 Unprocessable Content` | Schema violation, **or** `csv_import` over its byte cap | `list[object]` (schema) or `str` (over-cap) |
| `500 Internal Server Error` | Server error                                     | `str`          |
| `501 Not Implemented`       | Generator's optional dependency is not installed | `str`          |

#### 400 vs 422 — the rule

Both mean "the caller sent something wrong", and the boundary between them is deliberate:

- **`422`** — the request violates the **declared schema**, and is rejected before the
  handler runs: a missing required field, `ttl_seconds: 0`, or `params` that is not an object.
  **Exception:** an over-cap `csv_import` source also answers 422 (string `detail`) so the
  API does not grow a new status code. See [CSV Import Byte Cap](../REFERENCE.md#csv-import-byte-cap).
- **`400`** — the request is schema-valid but **semantically wrong for the generator it
  names**: an unknown generator, or params that the named generator rejects. `params` is
  typed as a free-form object, so only the resolved generator can validate its contents.

#### Equities drop with a later purchase_date

`equities` and `equities_seq` share `EquitiesParams`. `cost_basis` (feature column 9) is NaN on every row before the purchase session. Under `fundamentals_fill="drop"`, a `purchase_date` at least one weekday after `start_date` is refused rather than minting an artifact the caller asked to be complete and then deleting the start of the series.

The create route raises **400** with a string `detail` that begins `Invalid parameters:` and names both dates and `fundamentals_fill='drop'`. The rest of the string is pydantic's rendering of the validation error: the model name (`EquitiesParams` for `equities`, `EquitiesSeqParams` for `equities_seq`), then the message with the weekday count and the remedies (set `purchase_date` on or before `start_date`, move `start_date` to the purchase date, or use `fundamentals_fill="nan"` to keep the earlier rows with a NaN `cost_basis`), then pydantic's `[type=value_error, ...]` suffix. For `equities_seq` with `"symbols": ["AAPL"]`, `"start_date": "2015-01-01"` and `"purchase_date": "2016-01-04"`:

```json
{"detail": "Invalid parameters: 1 validation error for EquitiesSeqParams\n  Value error, purchase_date 2016-01-04 is after start_date 2015-01-01 under fundamentals_fill='drop' (262 weekday(s) apart). Rows dated before the purchase have no cost basis, so 'drop' would have to delete them and the series would silently start at the purchase instead of at start_date. Set purchase_date on or before start_date, move start_date to the purchase date, or use fundamentals_fill='nan' to keep those rows with a NaN cost_basis. [type=value_error, input_value={'symbols': ['AAPL'], 'fu...ase_date': '2016-01-04'}, input_type=dict]\n    For further information visit https://errors.pydantic.dev/2.13/v/value_error"}
```

Match on the prefix and the named dates, not the whole string: the pydantic wrapper (and the version in its URL) belongs to the installed pydantic.

The check runs in `EquitiesParams` **before** the route hashes `dataset_id` or reads the store, so a previously minted artifact cannot answer the refused request, and the refusal does not download prices.

"After" counts weekdays (`numpy.busday_count` over `[start_date, purchase_date)`), not calendar days. The defaults — `start_date` `2000-01-01` (a Saturday) and `purchase_date` `2000-01-03` (the Monday that opens that window) — are accepted. Exchange holidays are not modelled: a start on a weekday holiday with a purchase on the next session is refused; set `purchase_date` to `start_date`.

`fundamentals_fill` of `"nan"` or `"zero"` still accepts a later purchase and emits those earlier rows with a NaN `cost_basis`.

#### Recurrence-ready equities_seq

Bare `equities_seq` defaults leave NaN in `X` columns 7, 8 and 14 (`total_shares`, `market_cap`, `days_since_report`) before each ticker's first SEC filing. juniper-recurrence refuses that artifact (`X_train has non-finite values`). The dataset half of the documented bundle is:

```json
{"generator": "equities_seq", "params": {"symbols": ["AAPL"], "fundamentals_fill": "drop", "normalize_features": false, "regression_target": "log_return"}}
```

`symbols` must be an explicit list of at most 14 names; omitting it asks for the 503 bundled constituents, which the symbol cap refuses. `normalize_features: false` restates the default. The model half (`readout`, `ridge`, `rff_features`, `rff_gamma`) belongs on the juniper-recurrence train or cross-validation body. `EquitiesSeqParams` ignores keys it does not declare, so those four sent to `POST /v1/datasets` do nothing. Under `drop`, keep `purchase_date` on or before `start_date`, or leave both at the defaults above.

The values, why each one is stated, and the pins are in [Equities Sequence: Recurrence-Ready Parameters](../REFERENCE.md#equities-sequence-recurrence-ready-parameters).

#### equities_seq feature_set

`equities_seq` takes an opt-in `feature_set` (juniper-data#560). `"levels"`, the default, is the 15 level columns. `"log_return_range"` replaces them with two scale-free columns built from the prices alone: `log_return` = ln(close_t / close_{t−1}) (a ticker's first row uses its own open) and `log_range` = ln(high_t / low_t). The rows, windows, dates, `dt` and targets are the ones the same request returns under `"levels"`.

```json
{"generator": "equities_seq", "params": {"symbols": ["AAPL"], "fundamentals_fill": "drop", "regression_target": "log_return", "feature_set": "log_return_range"}}
```

- With `"normalize_features": true` it is a **400** `Invalid parameters: …`, decided before the cache.
- A ticker with a non-positive or non-finite price that a column reads is a **400** with the generic detail `Invalid request parameters`: the `ValueError` naming the ticker and the first such session is logged at DEBUG only (`batch-create` reports `Dataset creation failed (ref: …)`).
- A request that omits the field, or states `"levels"`, keeps the `dataset_id` it had before the field existed. An opt-in request hashes to an id of its own and `meta.params.feature_set` records it.
- A deployment older than the field ignores the key, as it ignores any key it does not declare, and returns the 15 levels: check `meta.n_features` is `2`.

Details: [equities_seq Feature Set](../REFERENCE.md#equities_seq-feature-set).

---

## Client Examples

### Python (requests)

```python
import requests
import numpy as np
import io

BASE_URL = "http://localhost:8100"

# Create dataset
response = requests.post(f"{BASE_URL}/v1/datasets", json={
    "generator": "spiral",
    "params": {
        "n_spirals": 2,
        "n_points_per_spiral": 100,
        "seed": 42
    }
})
result = response.json()
dataset_id = result["dataset_id"]

# Download artifact
response = requests.get(f"{BASE_URL}/v1/datasets/{dataset_id}/artifact")
with np.load(io.BytesIO(response.content)) as data:
    X_train = data["X_train"]
    y_train = data["y_train"]
    print(f"Training set: {X_train.shape}")
```

### curl

```bash
# Health check
curl http://localhost:8100/v1/health

# Create dataset
curl -X POST http://localhost:8100/v1/datasets \
  -H "Content-Type: application/json" \
  -d '{"generator": "spiral", "params": {"n_spirals": 2, "seed": 42}}'

# Download artifact
curl -O http://localhost:8100/v1/datasets/{dataset_id}/artifact
```

### Docker Compose Integration

```yaml
services:
  juniper-data:
    build: ./JuniperData
    ports:
      - "8100:8100"
    volumes:
      - juniper-data:/app/data/datasets
    environment:
      - JUNIPER_DATA_LOG_LEVEL=INFO
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8100/v1/health')"]
      interval: 30s
      timeout: 10s
      retries: 3

volumes:
  juniper-data:
```

---

## See Also

- [INTEGRATION_DEVELOPMENT_PLAN.md](../../notes/history/INTEGRATION_DEVELOPMENT_PLAN.md) - Integration roadmap
- [CHANGELOG.md](../../CHANGELOG.md) - Version history
- [README.md](../../README.md) - Quick start guide
