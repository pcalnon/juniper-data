# CI/CD Reference

## juniper-data CI/CD Jobs, Hooks, and Configuration

**Version:** 0.4.12
**Status:** Active
**Last Updated:** December 12, 2026
**Project:** Juniper - Dataset Generation Service

---

## Table of Contents

- [Workflow Files](#workflow-files)
- [Claude Code Workflow](#claude-code-workflow)
- [CI Jobs Reference](#ci-jobs-reference)
- [Pre-commit Hook Reference](#pre-commit-hook-reference)
- [Ruff Configuration](#ruff-configuration)
- [MyPy Configuration](#mypy-configuration)
- [GitHub Actions Pinned Versions](#github-actions-pinned-versions)
- [Environment Variables](#environment-variables)
- [GitHub Environments](#github-environments)
- [Secrets Reference](#secrets-reference)
- [Dependabot Configuration](#dependabot-configuration)
- [CI Scripts Reference](#ci-scripts-reference)
- [Artifact Retention](#artifact-retention)

---

## Workflow Files

| File | Purpose | Trigger |
|------|---------|---------|
| `.github/workflows/ci.yml` | Main CI pipeline (v0.4.0) | Push, PR, schedule, dispatch |
| `.github/workflows/publish.yml` | PyPI publishing: one build, uploaded to TestPyPI then PyPI and checked by sha256 against each | GitHub Release published; `workflow_dispatch` from a release tag (republish only) |
| `.github/workflows/notify-consumers.yml` | Tell PyPI consumers a release is installable, then wait for a run | `workflow_call` from `publish.yml` after PyPI; `workflow_dispatch` to re-send |
| `.github/workflows/lockfile-update.yml` | Lockfile auto-update (v0.1.1) | Push to `dependabot/pip/**` by `dependabot[bot]`; `pull_request` when `pyproject.toml` changes (same repo, not `release/**`) |
| `.github/workflows/codeql.yml` | Code quality analysis (v1.0.0) | Push to main/develop, PRs, weekly |
| `.github/workflows/publish-image.yml` | GHCR image (amd64 + arm64). Serve-and-version gate runs before any tag | Release `v*`, PR on image inputs (build-only), manual |
| `.github/workflows/claude.yml` | `@claude` assistant | Issue comments, review comments, submitted reviews, issue opened/assigned |

---

## Claude Code Workflow

`.github/workflows/claude.yml` is the live `@claude` assistant for this repo. The file header names `juniper-ml/.github/workflows/claude.yml` as the fleet source-of-truth copy. The action pin stays in the `# vX.Y.Z` comment on the `uses:` line.

The job checks out with `fetch-depth: 1` and passes one input: `anthropic_api_key: ${{ secrets.ANTHROPIC_API_KEY }}`. `trigger_phrase`, `assignee_trigger`, `prompt`, and `allowed_bots` are left unset. The action's default phrase is `@claude`, assignee triggering is off, bots are not allowed, and a matching mention runs in tag mode because no `prompt` is passed.

### Events

| Event | Types subscribed | Workflow `if` |
|-------|------------------|---------------|
| `issue_comment` | `created` | `github.event.comment.body` contains `@claude` |
| `pull_request_review_comment` | `created` | `github.event.comment.body` contains `@claude` |
| `pull_request_review` | `submitted` | `github.event.review.body` contains `@claude` |
| `issues` | `opened`, `assigned` | `github.event.issue.body` or `github.event.issue.title` contains `@claude` |

GitHub's `contains` is not case sensitive and matches a substring, so `@Claude`, `email@claude.com`, and `@claudefoo` all start the job. The action's phrase check below then accepts `@Claude` and rejects the other two.

### Action gate

The action runs only after that `if` is true. In the action's `src/entrypoints/run.ts` the order is:

1. **Write check** (`checkWritePermissions`), for these entity events. Permission must be `admin` or `write`, or the step throws `Actor does not have write permissions to the repository`. A login ending in `[bot]` returns success from this check without a collaborator lookup.
2. **Phrase check** (`checkContainsTrigger`). The default phrase is `@claude`. The match is case-insensitive and must sit at the start of the text or after whitespace, and must end at whitespace or one of `. , ! ? ; :`. A miss logs `No trigger found, skipping remaining steps` and the job succeeds without a reply.
3. **Human check** (`checkHumanActor` in tag mode), only after the phrase matches. `allowed_bots` is empty, so a non-user actor fails with `Workflow initiated by non-human actor`.

An `issues` `assigned` delivery never satisfies step 2: `assignee_trigger` is unset, and the action reads the title and body only when `eventAction` is `opened`. The workflow `if` still starts the job when the title or body already contains the substring.

`label_trigger` defaults to `claude` inside the action. This workflow does not subscribe to `labeled`, so that default never runs. The workflow also does not subscribe to `pull_request`, so a phrase in a pull-request title or body never schedules the job. The action would honor `pull_request_review` `edited`; this workflow subscribes only to `submitted`.

A run that passes the phrase check and then finds `ANTHROPIC_API_KEY` empty throws `Environment variable validation failed` with: `Either ANTHROPIC_API_KEY, CLAUDE_CODE_OAUTH_TOKEN, or workload identity federation (ANTHROPIC_FEDERATION_RULE_ID and ANTHROPIC_ORGANIZATION_ID) is required when using direct Anthropic API.` This workflow sets none of the alternatives. `use_bedrock`, `use_vertex`, and `use_foundry` stay at their default `false`.

### Open pull request checkout

After the workflow step checks out with `fetch-depth: 1`, an open pull request is checked out again by the action. `prepareTagMode` (`src/modes/tag/index.ts`) calls `setupBranch` (`src/github/operations/branch.ts`) with the trigger time. `setupBranch` loads `headRefOid` from the PR query, requires a 40-hex SHA, fetches that object from `origin`, and runs `git checkout -B <local> <sha>`. The step fails with `PR #<n>: checked out <actual>, expected <sha>` when `HEAD` disagrees. The local branch name is the head branch on a same-repo pull request and `pr-<n>` on a fork. The activity request below uses the head repository in both cases. A closed or merged pull request skips the pin and creates a new branch from the repository's default branch (this workflow sets no `base_branch` input), the same path an issue uses.

The pin accepts the SHA only when its push time is strictly earlier than the mention. `headPushedAt` calls `GET /repos/{owner}/{repo}/activity` with `ref=refs/heads/<head branch>` and `per_page=1`. It sets no `direction` and no `activity_type`. GitHub's default `direction` is `desc`, so the first item is the newest activity on that ref: a push, force-push, branch creation, branch deletion, pull-request merge, or merge-queue merge. That item's `after` must equal the head SHA, and its `timestamp` must be earlier than the trigger time. `extractTriggerTimestamp` uses `comment.created_at` for `issue_comment` and `pull_request_review_comment`, and `review.submitted_at` for `pull_request_review`. This workflow subscribes to comment `created` and review `submitted`. An edited comment would pass `comment.updated_at` instead; that delivery is outside this workflow.

When the timestamp is greater than or equal to the mention, the tracking comment posted at the start of tag mode is replaced with the error text and the step throws:

```text
PR #<n> was updated after the trigger (<pushedAt> >= <triggerTime>). Mention Claude again to run on the latest version.
```

When the newest activity's `after` is missing or is a different SHA, the same replacement uses `Could not determine when <sha> was pushed to <owner>/<repo>:<branch>`. A missing head repository uses `PR #<n>: head repository is not available, cannot pin the PR version`.

Leave the branch still from the moment of the mention through that checkout. A push recorded at the same time as the mention fails the comparison. Mention `@claude` again once the commit you want is the tip.

A `pull_request` delivery compares the webhook head SHA to the loaded SHA and fails with `PR #<n> was updated after the trigger (<eventSha> -> <headSha>). Push again or mention Claude to run on the latest version.` This workflow's `on:` lists `issue_comment`, `pull_request_review_comment`, `pull_request_review`, and `issues`, so the timestamp form above is the one a run here produces.

Read from `anthropics/claude-code-action` v1.0.265 (`6d5ae526d25ce88daa2200be073e1a373167f064`) on 2026-11-04. The pin is the row in [GitHub Actions Pinned Versions](#github-actions-pinned-versions).

---

## CI Jobs Reference

### ci.yml Jobs

| Job | Depends On | Python | Condition | Purpose |
|-----|-----------|--------|-----------|---------|
| `pre-commit` | -- | 3.12, 3.13, 3.14 | Always | Code quality (ruff, mypy, bandit) |
| `docs` | -- | 3.12 | Always | Link check, workflow script paths, AGENTS.md version and header. Required context name: `Documentation Links`. Pre-commit runs only the link check. See [Job: docs](CICD_MANUAL.md#job-docs) |
| `async-route-audit` | -- | 3.12 | Always | `ruff check --select ASYNC` over `juniper_data/` |
| `unit-tests` | pre-commit | 3.12, 3.13, 3.14 on Ubuntu; 3.12 on macOS; 3.15 on Ubuntu (informational, never blocks) | Always | Unit tests with the coverage gates |
| `build` | unit-tests | 3.14 | Always | Package build verification |
| `dependency-docs` | build | 3.14 | Always | Dependency documentation |
| `integration-tests` | unit-tests | 3.14 | PRs or main/develop | Integration workflow tests |
| `security` | pre-commit | 3.12 | Always | Gitleaks + Bandit SARIF + pip-audit |
| `lockfile-check` | -- | 3.14 | Always | Lockfile freshness validation |
| `docker-build` | build | -- | PRs or main/develop | Image build, container start, import and `/v1/health` check |
| `memory-budget` | -- | 3.14 | PRs | `AGENTS.md` character ceiling (`util/memory_budget_check.py`) |
| `required-checks` | pre-commit, unit-tests, build, dependency-docs, integration-tests, security, docs, lockfile-check, docker-build | -- | `always()` | Quality gate aggregator |
| `slow-tests` | -- | 3.14 | Schedule/dispatch | Long-running tests |
| `notify` | required-checks | -- | `always()` | Build notification |

`async-route-audit`, `memory-budget` and `slow-tests` are not in the Quality Gate's `needs:`. The first two are required contexts in their own right, and so is `Slow Tests`, which a pull request reports as skipped.

### publish.yml Jobs

| Job | Depends On | Environment | Purpose |
|-----|-----------|-------------|---------|
| `build` | -- | -- | `Build and Validate`: build once (`python -m build`, `twine check`), record `SHA256SUMS`, upload `dist/` and `SHA256SUMS` as `juniper-data-dist` (kept 90 days). Runs only for a release tag starting with `v`, so a dispatch builds nothing; a re-run attempt reuses the run's artifact |
| `testpypi` | build | `testpypi` | Check the artifact against `SHA256SUMS`, publish it to TestPyPI, require TestPyPI's JSON to list exactly those sha256. Holds `id-token: write` alone: it checks nothing out and runs no install check |
| `verify-testpypi-install` | testpypi | -- (`contents: read` alone) | `Verify the TestPyPI install` (ruling 2 of 2026-11-16): from `$RUNNER_TEMP`, outside any checkout, install `juniper-data==<version>` from `https://test.pypi.org/simple/` only (`--no-deps`; up to 5 tries, 10 s apart, then an error naming index lag), print the installed metadata and find the package with `importlib.util.find_spec`, failing unless it is found with an origin. It does not compare the version with the tag. No `id-token`, so nothing it runs can mint a credential. See [TestPyPI install check](../REFERENCE.md#testpypi-install-check) |
| `pypi` | testpypi, verify-testpypi-install | `pypi` | Publish the same artifact to production PyPI: check it against `SHA256SUMS`, check TestPyPI's JSON again, upload, check PyPI's JSON. Builds nothing |
| `notify-consumers` | pypi | -- (`permissions: {}`) | Call `notify-consumers.yml` with the release tag. A republish dispatch skips it |
| `republish` | -- (dispatch only) | `pypi` | `Republish the tested files (dispatch only)`: on a `workflow_dispatch` from a release tag with `republish_from_testpypi`, copy TestPyPI's files for the version to PyPI, then check PyPI's JSON, and only once the tag's newest release run passed both TestPyPI jobs in their latest attempt (ruling 1 of 2026-11-16). Builds nothing. See [Recovering a release that did not reach PyPI](CICD_MANUAL.md#recovering-a-release-that-did-not-reach-pypi) |

### Consumer release notification

`notify-consumers.yml` posts `juniper-data-published` to `pcalnon/juniper-recurrence` and `pcalnon/juniper-canopy` using `CROSS_REPO_DISPATCH_TOKEN` (`curl --fail-with-body`). The version is `X.Y.Z` after a leading `v` is stripped. A 204 only means GitHub accepted the event.

The confirm step then looks for a run titled `juniper-data-published` (no `run-name:` on the listener): 12 listings, 10 seconds apart, `created` at or after 30 seconds before the POST. No successful listing and a listing with no matching run are different failures.

Contract: [Consumer release notification](../REFERENCE.md#consumer-release-notification).

### publish-image.yml serve check

`util/check_image_serves.py` is invoked from the build job with `--dist juniper-data --module juniper_data --port 8100`. Build-only runs address `data-smoke:<arch>` and pass `pyproject.toml`'s version. Publish runs address `ghcr.io/pcalnon/juniper-data@<digest>`. On a release, `--expect-version` is the tag with the leading `v` removed, and the step exits before the script when that string disagrees with `pyproject.toml`.

Defaults left in place: health path `/v1/health` (version field required), no enveloped path, 120s timeout. The merge job is the only tag writer. It refuses an empty tag list, requires linux `amd64` and `arm64`, requires an `X.Y.Z` tag on a release, and resolves each pushed digest to its linux image before comparing it with the published list. A provenance attestation makes the pushed digest an OCI index; the list names the image manifest. Contract: [Image serve-and-version gate](../REFERENCE.md#image-serve-and-version-gate) and [Publish manifest gates](../REFERENCE.md#publish-manifest-gates).

---

## Pre-commit Hook Reference

### Hook Versions

| Repository | Version | Hooks |
|-----------|---------|-------|
| `pre-commit/pre-commit-hooks` | v6.0.0 | File checks (11 hooks) |
| `astral-sh/ruff-pre-commit` | v0.15.2 | ruff, ruff-format, ruff `--select ASYNC` (alias `ruff-async-audit`) |
| `pre-commit/mirrors-mypy` | v1.13.0 | mypy (2 hooks) |
| `PyCQA/bandit` | 1.9.4 | bandit |
| `adrienverge/yamllint` | v1.35.1 | yamllint |
| `igorshubovych/markdownlint-cli` | v0.42.0 | markdownlint |
| `shellcheck-py/shellcheck-py` | v0.10.0.1 | shellcheck |
| Local | -- | juniper-check-doc-links, coverage-check (pre-push), no-unencrypted-env, require-requirements-lock |

### Hook File Patterns

| Hook | Files Pattern | Excludes |
|------|--------------|----------|
| ruff | `^juniper_data/.*\.py$` | -- |
| ruff-format | `^juniper_data/.*\.py$` | -- |
| mypy (prod) | `^juniper_data/(?!tests/).*\.py$` | Test files |
| mypy (test) | `^juniper_data/tests/.*\.py$` | -- |
| bandit | `^juniper_data/(?!tests).*\.py$` | Test files |
| markdownlint | `\.(md\|markdown)$` | `CHANGELOG.md`, `notes/`, `docs/`, `history/`, `.serena/` |
| shellcheck | Shell scripts | `last_mod_update-ORIG.bash$`, `last_mod_update-local.bash$`, `no_canopy.bash$` |
| no-unencrypted-env | `^\.env(\.secrets)?$` | -- |

### Global Exclusions

```
.git/, venv/, __pycache__/, .pytest_cache/, .mypy_cache/,
data/, reports/, logs/, htmlcov/, images/, *.egg-info/
```

---

## Ruff Configuration

From `pyproject.toml`:

### General

| Setting | Value |
|---------|-------|
| `line-length` | 320 (ruff 0.15 caps it there; the ecosystem's 512 cannot be set, and `E501` is ignored, so it governs only the formatter) |
| `target-version` | `"py312"` |

### Lint Rules

**Enabled:**

| Code | Plugin | Description |
|------|--------|-------------|
| `E` | pycodestyle | Style errors |
| `W` | pycodestyle | Style warnings |
| `F` | pyflakes | Logical errors |
| `B` | flake8-bugbear | Bug-prone patterns (including B9xx) |
| `C4` | flake8-comprehensions | Comprehension simplification |
| `I` | isort | Import sorting |
| `UP` | pyupgrade | Python upgrade suggestions |
| `SIM` | flake8-simplify | Code simplification |

**Ignored:**

| Code | Reason |
|------|--------|
| `E203` | Formatter conflict (whitespace before ':') |
| `E265`, `E266` | Block comment formatting preference |
| `E501` | Line length (formatter handles) |
| `E402` | Module-level import ordering |
| `E226` | Missing whitespace around operator |
| `C409` | Unnecessary literal within tuple call |
| `SIM102`, `SIM105`, `SIM117` | Style preferences |
| `B904`, `B905` | Exception handling preferences |

### Per-file Ignores

| Pattern | Ignored | Reason |
|---------|---------|--------|
| `juniper_data/__main__.py` | `T201` | Allow print statements |
| `juniper_data/api/routes/*.py` | `B008` | Allow Pydantic defaults in function args |
| `juniper_data/tests/**/*.py` | `F841`, `C901` | Unused vars, complexity in tests |
| `juniper_data/tests/fixtures/*.py` | `T201` | Allow prints in fixture generators |

### Import Sorting

| Setting | Value |
|---------|-------|
| `known-first-party` | `["juniper_data"]` |
| `section-order` | future, standard-library, third-party, first-party, local-folder |

### Formatting

| Setting | Value |
|---------|-------|
| `quote-style` | `"double"` |
| `line-ending` | `"lf"` |

### McCabe Complexity

| Setting | Value |
|---------|-------|
| `max-complexity` | 15 |

---

## MyPy Configuration

From `pyproject.toml`:

### General Settings

| Setting | Value |
|---------|-------|
| `python_version` | `"3.14"` |
| `warn_return_any` | `false` |
| `warn_unused_configs` | `true` |
| `ignore_missing_imports` | `true` |
| `exclude` | `["^data/", "^logs/", "^reports/", "^htmlcov/"]` |

### Module Overrides

| Module Pattern | `ignore_missing_imports` | `disallow_untyped_defs` |
|---------------|------------------------|------------------------|
| `numpy.*`, `pydantic.*`, `fastapi.*`, `uvicorn.*` | `true` | -- |
| `juniper_data.tests.*` | -- | `false` (relaxed) |

---

## GitHub Actions Pinned Versions

Every third-party action is pinned to a full commit SHA, with its release in a `# vX.Y.Z` comment on the `uses:` line. `agents-md-touch-up.yml` was the one exception, checking out with the `actions/checkout@v7.0.1` tag, until 2026-11-01. The table was re-derived on 2026-10-29 from all 14 files in `.github/workflows/` at `95ce8190`, and each SHA is the commit its commented tag resolves to (`gh api repos/<owner>/<repo>/commits/<tag> --jq .sha`). Three rows changed after that derivation: `actions/checkout` gained `agents-md-touch-up.yml` on 2026-11-01 (juniper-data#503), `actions/setup-python` moved to v7.1.0 (`6d4fd22b20465ccc0f7354476588e8df7c9ca0e0`) in the seven workflows that use it (juniper-data#507), and `anthropics/claude-code-action` moved to v1.0.265 (`6d5ae526d25ce88daa2200be073e1a373167f064`, juniper-data#508). On 2026-11-07 every row was re-checked against the same 14 files at `28078558`, and the other rows are unchanged since 2026-10-29. `publish.yml` also calls `./.github/workflows/notify-consumers.yml`, a reusable workflow in this repository, which takes no pin. `notify-consumers.yml`, `pr-base-branch-guard.yml` and `pr-budget-alarm.yml` use no action. On 2026-11-15 `publish.yml` began using `actions/upload-artifact` and `actions/download-artifact`, at the pins those rows already held (the one-artifact publish).

| Action | Version | SHA | Used in |
|--------|---------|-----|---------|
| `actions/checkout` | v7.0.1 | `3d3c42e5aac5ba805825da76410c181273ba90b1` | `agents-md-touch-up.yml`, `ci.yml`, `claude.yml`, `codeql.yml`, `lockfile-update.yml`, `main-verify.yml`, `publish-image.yml`, `publish.yml`, `scheduled-tests.yml`, `security-scan.yml`, `sequence-safety.yml` |
| `actions/setup-python` | v7.1.0 | `6d4fd22b20465ccc0f7354476588e8df7c9ca0e0` | `ci.yml`, `lockfile-update.yml`, `main-verify.yml`, `publish.yml`, `scheduled-tests.yml`, `security-scan.yml`, `sequence-safety.yml` |
| `actions/cache` | v6.1.0 | `55cc8345863c7cc4c66a329aec7e433d2d1c52a9` | `ci.yml` |
| `actions/upload-artifact` | v7.0.2 | `cf430e030ddbb5b0abf93d22962f4752f3646cd9` | `ci.yml`, `main-verify.yml`, `publish-image.yml`, `publish.yml`, `scheduled-tests.yml`, `security-scan.yml`, `sequence-safety.yml` |
| `actions/download-artifact` | v8.0.2 | `9000827ccba6bdab643e8b6fd33ac0654aef8333` | `publish-image.yml`, `publish.yml` |
| `codecov/codecov-action` | v7.1.1 | `303a32d7a59b442fa8d48b6a1cc6825c09c847a5` | `ci.yml` |
| `gitleaks/gitleaks-action` | v3.0.0 | `e0c47f4f8be36e29cdc102c57e68cb5cbf0e8d1e` | `ci.yml` |
| `github/codeql-action/*` (`init`, `autobuild`, `analyze`, `upload-sarif`) | v4.39.1 | `9b3254085494b55a0f7c4c2b3d2d52cc712ce370` | `codeql.yml`; `upload-sarif` in `ci.yml` |
| `pypa/gh-action-pypi-publish` | v1.14.3 | `7245906fb61fa33a13554f9d5fb856fe61758086` | `publish.yml` |
| `conda-incubator/setup-miniconda` | v4.1.0 | `be893c923ea9cf1cf7cd510fbdde27c7e18cbdcb` | `ci.yml` |
| `docker/setup-buildx-action` | v4.4.1 | `f87e5991a6d7451dcb8d9637bfbc97413f497069` | `publish-image.yml` |
| `docker/login-action` | v4.7.0 | `81c6f93d4bc991e510b342a00b419b3bb4efc5c6` | `publish-image.yml` |
| `docker/build-push-action` | v7.4.0 | `c3c9e263c25d99ce0380d002d59b67737d91b0dc` | `publish-image.yml` |
| `docker/metadata-action` | v6.2.0 | `dc802804100637a589fabce1cb79ff13a1411302` | `publish-image.yml` |
| `anthropics/claude-code-action` | v1.0.265 | `6d5ae526d25ce88daa2200be073e1a373167f064` | `claude.yml` |

Dependabot's `github-actions` updates move these pins (see [Dependabot Configuration](#dependabot-configuration)). After one lands, re-derive the table from `grep -rn "uses:" .github/workflows/`.

### Gitleaks engine

The `gitleaks/gitleaks-action` row is the action SHA (v3.0.0). The engine is a separate pin on that step, `GITLEAKS_VERSION: "8.24.3"`, which is also the version the action installs when the variable is unset. Scan ranges, the `[extend] useDefault = true` requirement, the AND-scoped conda `generic-api-key` allowlist, and the commit-scoped `.gitleaksignore` entries are in the [CI/CD manual](CICD_MANUAL.md#gitleaks-ruleset).

A pull request skips the action, whose `pull_request` path never scans past a pull request's 30th commit and, through `--first-parent`, drops every commit a merge brought into the branch. `Install Gitleaks (pull request)` downloads the same 8.24.3 release tarball, `gitleaks_8.24.3_linux_x64.tar.gz`, and checks it against the step's `GITLEAKS_SHA256` (`9991e0b2903da4c8f6122b5c3186448b927a5da4deef1fe45271c3793f4ee29c`, the `linux_x64` line of the release's `gitleaks_8.24.3_checksums.txt`) before unpacking it. `Run Gitleaks over the pull request` then scans every commit in `base..head` from the event payload, and with `--remerge-diff` what each two-parent merge commit in it changed itself; it refuses a range that holds an octopus merge, for which git prints no such patch, and hands the engine a `git` that drops the `remerge` notes git writes into a merge's file headers, so a finding there keeps the merge's SHA. The download is not an action, so it has no row in the table above. The install step's version and digest are pinned in `juniper_data/tests/unit/test_gitleaks_config.py`, beside the action's version. The scan step has no version of its own: it runs the binary the install put on `PATH`.

`security-scan.yml` does not run Gitleaks. On `repository_dispatch`, `ci.yml` skips the action step: the action exits on that event. The job's self-test runs `juniper_data/tests/unit/test_gitleaks_config.py` with `GITLEAKS_PARITY_REQUIRED=1` after the action, or on a pull request the install step, has put the binary on `PATH`.

---

## Environment Variables

### CI Workflow Variables

| Variable | Value | Used By |
|----------|-------|---------|
| `SERVICE_NAME` | `"JuniperData"` | ci.yml |
| `PYTHON_TEST_VERSION` | `"3.14"` | ci.yml |
| `COVERAGE_FAIL_UNDER` | `"80"` | ci.yml, check_module_coverage.py |

### Concurrency

| Setting | Value |
|---------|-------|
| Group | `ci-${{ github.ref }}` |
| Cancel in progress | `true` |

### Permissions

| Workflow | Default | Additional |
|----------|---------|-----------|
| ci.yml | `contents: read` | `security-events: write` (security job) |
| publish.yml | `{}` | Per job: `build` `contents: read`, `actions: read`; `testpypi` `id-token: write` (OIDC); `verify-testpypi-install` `contents: read`; `pypi` `id-token: write`; `republish` `actions: read`, `id-token: write`; `notify-consumers` `{}` |
| lockfile-update.yml | -- | `contents: write` |
| codeql.yml | -- | `actions: read`, `contents: read`, `security-events: write` |
| claude.yml | -- | job: `contents: write`, `pull-requests: write`, `issues: write`, `id-token: write`, `actions: read` |

---

## GitHub Environments

| Environment | Wait Timer | Reviewer Required | Deployments From | Purpose |
|-------------|-----------|-------------------|------------------|---------|
| `testpypi` | None | No | Tags `v*`, `rc*`, `hf*`, `juniper-*-v*`, `juniper-*-rc*`, `juniper-*-hf*` | TestPyPI publishing |
| `pypi` | 5 minutes | Yes (the Overtoad) | The same six tag patterns | Production PyPI publishing: the `pypi` job, and the `republish` job on its dispatch from a release tag |

Read on 2026-10-29 with `gh api repos/pcalnon/juniper-data/environments` and each environment's `deployment-branch-policies`. `testpypi`'s only protection rule is the tag policy: no timer and no approval hold the TestPyPI job once a release whose tag matches is published. The waits in that job are for index lag: `Verify TestPyPI serves exactly these files` polls TestPyPI's JSON (up to 20 times, 15 seconds apart), then `publish.yml` sleeps 30 seconds before the install check. The repository also has `copilot` and `dockerhub` environments; no workflow here names either.

---

## Secrets Reference

| Secret | Used By | Purpose |
|--------|---------|---------|
| `CODECOV_TOKEN` | ci.yml (unit-tests, Python 3.14 leg) | Codecov.io upload token. **Set** in both secret stores: as an Actions secret since 2026-10-29 (22:15:30 UTC), and as a Dependabot secret since 2026-11-04 (11:18:44 UTC). A run that Dependabot triggers reads only the Dependabot store, so its upload was tokenless until 2026-11-04 and carries the token since: run 47920551710 (2026-12-07, `Secret source: Dependabot`) logged `Token set from input`. Before 2026-10-29 every upload was tokenless: Codecov rejected each one through 2026-10-27 22:51 UTC with `Token required - not valid tokenless upload`, and accepted them from 23:47 UTC. `fail_ci_if_error: false` keeps the step green either way, so it gates nothing |
| `GITHUB_TOKEN` | ci.yml (security); publish-image.yml | Built-in. The Gitleaks action uses it in ci.yml on `push`, `schedule` and `workflow_dispatch`; the pull-request Gitleaks scan makes no API call and reads no token. `docker/login-action` uses it to log in to `ghcr.io` in publish-image.yml |
| `SLACK_WEBHOOK_URL` | main-verify.yml (`Notify on Failure` job); pr-budget-alarm.yml | Slack incoming-webhook URL for two notifications: a failed post-merge verification of `main`, and an open-PR budget breach. **Not set** (Actions secrets read 2026-10-29). Without it, main-verify.yml's step logs that it skipped, and pr-budget-alarm.yml's step writes a `::warning::` annotation instead. Both steps are `continue-on-error: true`, so a failed post never fails a run |
| `CROSS_REPO_DISPATCH_TOKEN` | lockfile-update.yml; notify-consumers.yml | PAT. The lockfile lane uses it to author the signed lockfile commit so CI re-triggers: Dependabot-triggered runs read the Dependabot secret store, where an empty token is a green skip, and a non-Dependabot run without the token fails. Consumer notification uses it to `repository_dispatch` into another repo (`GITHUB_TOKEN` cannot) and to list that repo's Actions runs |
| `ANTHROPIC_API_KEY` | claude.yml | Passed as the action's `anthropic_api_key`. A repository secret: juniper-data is user-owned, so no organization secret can reach it |

---

## Dependabot Configuration

From `.github/dependabot.yml`:

### Python Dependencies (`pip`)

| Setting | Value |
|---------|-------|
| Directory | `/` |
| Schedule | Weekly, Monday 9 AM ET |
| Open PR limit | 5 |
| Labels | `dependencies`, `security` |
| Commit prefix | `deps` |
| Grouping | Minor + patch updates together (`python-minor`, patterns `*`) |

The pip group rewrites committed requirement files, including `conf/requirements.txt`, `conf/requirements-ORIG.txt`, and `conf/requirements_ci.txt`. `pyproject.toml` is unchanged when its `>=` floors already accept the new releases. `lockfile-update.yml` still compiles `requirements.lock` with `--upgrade` and the `api`, `observability`, `mnist`, and `equities` extras on that push. The lockfile pin set can differ from the freeze. `lockfile-check` uses `--constraint requirements.lock` and stays green while the lock still satisfies `pyproject.toml`.

Review steps: [Dependency Update Workflow](../../notes/DEPENDENCY_UPDATE_WORKFLOW.md).

### GitHub Actions

| Setting | Value |
|---------|-------|
| Directory | `/` |
| Schedule | Weekly, Monday |
| Open PR limit | 3 |
| Labels | `dependencies`, `ci` |
| Commit prefix | `ci` |
| Grouping | Only `github/codeql-action*` (group `codeql-action`). Other actions, including `anthropics/claude-code-action`, each open their own PR |

---

## CI Scripts Reference

| Script | Purpose | Usage |
|--------|---------|-------|
| `juniper-coverage-gap-map` | CI's per-file coverage gate, in each `unit-tests` leg. With `--enforce` it fails when a file's statement coverage is below 90% or a sub-module's (directory's) pooled statement coverage is below 95%, the tool's defaults. Package `juniper-ci-tools>=0.10.1,<0.12.0`, the `[test]` extra's range. See [Coverage Gates](../REFERENCE.md#coverage-gates) | `juniper-coverage-gap-map --coverage-json reports/coverage.json --enforce` |
| `scripts/check_module_coverage.py` | The pre-push `coverage-check` hook. Fails below 80% aggregate (`COVERAGE_FAIL_UNDER`) or when a test file is measured; a module below 85% is printed as `WARN` and does not fail. A pass with warnings does not print `PASS: All`. No CI job runs it | `python scripts/check_module_coverage.py [--run-tests]` |
| `juniper-check-doc-links` | Markdown link validation. Installed from `juniper-doc-tools>=0.1.0,<0.2.0` in the `docs` job and as a local pre-commit hook (`>=0.1.1,<0.2.0`); there is no `scripts/check_doc_links.py` | `juniper-check-doc-links --exclude templates ... --cross-repo skip` (the `docs` job's exclude list, which the hook repeats) |
| `juniper-lint-workflow-paths` | `docs` job, no arguments. Every `*.yml` / `*.yaml` under `.github/workflows/`: a YAML string token with a `/` ending in `.py`, `.sh`, or `.bash` must exist under the step's working directory or at the repo root. Skips `python -m`, absolute paths, `${` / `$(`, and the eight sibling-repo prefixes. A workflow that does not parse contributes no paths. Exit 1 when a path is missing, 2 when the workflows directory cannot be found. Package `juniper-ci-tools>=0.9.0,<0.10.0` | `juniper-lint-workflow-paths` |
| `juniper-lint-agents-md-version` | `docs` job, no arguments. The `**Version**:` line in `AGENTS.md` equals `[project].version` as a string. No such line exits 0. A second line, anywhere in the file, exits 2. Drift exits 1 | `juniper-lint-agents-md-version` |
| `juniper-lint-agents-md-header` | `docs` job, no arguments. Six header bullets, in relative order, before the first `---` or `## `: Project, Repository, Author, License, Version, Last Updated (`YYYY-MM-DD`). Extra bullets may sit between them. Accepts any date that matches the pattern. Currency of that date is `agents-md-touch-up.yml`, which verifies and does not commit | `juniper-lint-agents-md-header` |
| `juniper-generate-dep-docs` | `dependency-docs` capture of `conf/requirements_ci.txt` and `conf/conda_environment_ci.yaml`. Pip body is `python -m pip list --format=freeze`. Conda body is the `dependencies:` block of `conda env export --no-builds` (stops before `prefix:` / `variables:`). Package `juniper-ci-tools>=0.10.1,<0.12.0`, the `[test]` extra's range. The job uploads the capture and does not commit it; Dependabot may still edit the committed freeze. | CI: `juniper-generate-dep-docs` (no arguments, login shell). Local headers: `--pip-header PIP_DEPENDENCY_FILE_HEADER.md --conda-header CONDA_DEPENDENCY_FILE_HEADER.md` |

The `dependency-docs` job runs that command after `conda-incubator/setup-miniconda` (`miniforge-version: latest`, `auto-activate-base: true`, `python-version` = `PYTHON_TEST_VERSION`) in `shell: bash -l {0}`. No-argument mode looks for `notes/JUNIPER_2026-03-11_JUNIPER-ML_PIP-DEPENDENCY-FILE-HEADER.md` and `notes/JUNIPER_2026-03-15_JUNIPER-ML_CONDA-DEPENDENCY-FILE-HEADER.md`. This repo's templates are `notes/PIP_DEPENDENCY_FILE_HEADER.md` and `notes/CONDA_DEPENDENCY_FILE_HEADER.md`, so the upload uses the two-line fallback header. The conda template ends with `dependencies:`; the fallback does not, and the uploaded conda document is a YAML list. If `conda` is absent from `PATH`, the yaml is skipped and the command still exits 0. A YAML parse failure exits 1. Timestamped backups of the previous files are included in the 90-day artifact. The job does not commit the files. Full steps: [CI/CD manual](CICD_MANUAL.md#job-dependency-docs).

---

## Artifact Retention

| Artifact | Retention | Job |
|----------|-----------|-----|
| Coverage reports (`coverage-report-py*`) | 30 days | unit-tests |
| Build artifacts (`dist/`) | 30 days | build |
| Dependency docs (`conf/requirements_ci*`, `conf/conda_environment_ci*`) | 90 days | dependency-docs |
| Security reports (`reports/security/`: Bandit's SARIF, pip-audit's requirements, and on a pull request the Gitleaks report, `gitleaks.sarif`) | 30 days | security |
| Gitleaks report from the action (`gitleaks-results.sarif`, on `push`, `schedule` and `workflow_dispatch`) | 90 days, the repository default; the action sets none | security |
| Integration test reports | 30 days | integration-tests |

---

**Last Updated:** December 12, 2026
**Version:** 0.4.12
**Maintainer:** Paul Calnon
