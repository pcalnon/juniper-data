# CI/CD Manual

## Comprehensive CI/CD Pipeline Guide for juniper-data

**Version:** 0.4.12
**Status:** Active
**Last Updated:** December 12, 2026
**Project:** Juniper - Dataset Generation Service

---

## Table of Contents

1. [Introduction](#introduction)
2. [Pipeline Overview](#pipeline-overview)
3. [GitHub Actions Workflows](#github-actions-workflows)
   - [ci.yml -- Main CI Pipeline](#ciyml----main-ci-pipeline)
   - [publish.yml -- PyPI Publishing](#publishyml----pypi-publishing)
   - [notify-consumers.yml -- Consumer release notification](#notify-consumersyml----consumer-release-notification)
   - [lockfile-update.yml -- Dependency Lockfile Auto-Update](#lockfile-updateyml----dependency-lockfile-auto-update)
   - [publish-image.yml -- Container Image](#publish-imageyml----container-image)
   - [codeql.yml -- Code Quality Analysis](#codeqlyml----code-quality-analysis)
   - [claude.yml -- Claude Code](#claudeyml----claude-code)
4. [Pre-commit Hooks](#pre-commit-hooks)
   - [Hook Overview](#hook-overview)
   - [File Checks](#file-checks)
   - [Ruff (Lint + Format)](#ruff-lint--format)
   - [MyPy (Type Checking)](#mypy-type-checking)
   - [Bandit (Security)](#bandit-security)
   - [Coverage Gate (Pre-push)](#coverage-gate-pre-push)
   - [Shell and YAML Linting](#shell-and-yaml-linting)
   - [SOPS Encrypted Files](#sops-encrypted-files)
5. [Dependabot Configuration](#dependabot-configuration)
6. [Quality Gate](#quality-gate)
7. [Release Process](#release-process)
8. [Troubleshooting](#troubleshooting)

---

## Introduction

juniper-data uses a multi-layer CI/CD strategy:

- **Pre-commit hooks**: Local code quality enforcement (ruff, mypy, bandit, yamllint, shellcheck)
- **Pre-push hooks**: Coverage check (fails below 80% aggregate; lists modules below 85% without failing)
- **GitHub Actions CI**: Automated testing across Python 3.12/3.13/3.14 on Ubuntu and 3.12 on macOS (plus an informational Python 3.15 leg on Ubuntu that reports but never blocks), coverage gates (80% aggregate, 90% statement coverage per file, 95% pooled per sub-module), security scanning, build verification, documentation validation
- **GitHub Actions publishing**: Two-stage PyPI publishing (TestPyPI then production PyPI), then a consumer dispatch that waits for a run to start
- **Dependabot**: Automated dependency updates with lockfile synchronization
- **CodeQL**: Weekly semantic code analysis
- **Claude Code**: `@claude` on issue comments, pull-request review comments, submitted reviews, and newly opened issues

---

## Pipeline Overview

### Job Dependency Graph

```bash
pre-commit ──┬─→ unit-tests ──┬─→ build ──┬─→ dependency-docs ──┐
             │                │           └─→ docker-build ─────┤
             │                └─→ integration-tests ────────────┤
             └─→ security ──────────────────────────────────────┤
docs ───────────────────────────────────────────────────────────┤
lockfile-check ─────────────────────────────────────────────────┘
                                                                │
                                                                └─→ required-checks ──→ notify

Outside the Quality Gate, with no dependencies:
  async-route-audit   memory-budget (pull requests)   slow-tests (schedule, dispatch)
```

### Trigger Matrix

| Workflow              | Push to main/develop | Push to feature/fix | Pull Requests | Schedule            | Release | Manual |
|-----------------------|----------------------|---------------------|---------------|---------------------|---------|--------|
| `ci.yml`              | Yes                  | No (removed 2026-08-13) | Yes       | Daily 6 AM UTC      | No      | Yes    |
| `publish.yml`         | No                   | No                  | No            | No                  | Yes     | Republish only, from a release tag |
| `notify-consumers.yml` | No                  | No                  | No            | No                  | via `publish.yml` | Yes |
| `lockfile-update.yml` | No                   | `dependabot/pip/**` by `dependabot[bot]` | `pyproject.toml` paths, same repo, not `release/**` | No | No | No |
| `codeql.yml`          | Yes                  | No                  | Yes (to main) | Weekly Mon 6 AM UTC | No      | No     |
| `publish-image.yml`   | No                   | No                  | Image inputs    | No                  | `v*`    | Yes    |

`claude.yml` is omitted from this matrix. It runs on `issue_comment` (`created`), `pull_request_review_comment` (`created`), `pull_request_review` (`submitted`), and `issues` (`opened`, `assigned`). See [claude.yml](#claudeyml----claude-code).

---

## GitHub Actions Workflows

### ci.yml -- Main CI Pipeline

The primary CI workflow has 14 jobs, with concurrency control (`ci-${{ github.ref }}`, cancel-in-progress). Not every job runs on every event: each job's condition is below and in the [jobs table](CICD_REFERENCE.md#ciyml-jobs).

#### Job: `pre-commit`

Multi-version code quality validation across Python 3.12, 3.13, and 3.14 with `fail-fast: false`.

- Runs all pre-commit hooks: ruff, mypy, bandit, yamllint, file checks
- Caches `~/.cache/pre-commit` keyed on `.pre-commit-config.yaml` hash
- First job to run; blocks `unit-tests` and `security`

#### Job: `docs`

Required context name: **Documentation Links**. Python 3.12, no `needs:`, on every `ci.yml` event. The job runs four commands. The first failure turns the job red. Pre-commit runs only the link check, with the same arguments.

1. **Link check.** `juniper-check-doc-links` from `juniper-doc-tools>=0.1.0,<0.2.0`, with `--cross-repo skip`. Excludes `templates`, `history`, `legacy`, `pull_requests`, `releases`, `analysis`, `fixes`, `development`, `tmp`, and `CHANGELOG.md`. The local hook installs `juniper-doc-tools>=0.1.1,<0.2.0` and passes that same list.

2. **Workflow script paths.** `juniper-lint-workflow-paths` with no arguments, from `juniper-ci-tools>=0.9.0,<0.10.0`. The 0.9.1 release leaves this lint unchanged. It parses every `*.yml` and `*.yaml` under `.github/workflows/` and scans every YAML string for a token that contains a `/` and ends in `.py`, `.sh`, or `.bash`. A YAML comment is not a string, so a comment that names a deleted script does not fail. `python -m` is not a path. A token is skipped when it has no `/`, starts with `/` or `-`, contains `${` or `$(`, or starts with one of `juniper-canopy/`, `juniper-cascor/`, `juniper-cascor-client/`, `juniper-cascor-worker/`, `juniper-data/`, `juniper-data-client/`, `juniper-deploy/`, `juniper-ml/`. A path is missing only when it is absent both from the step's working directory and from the repo root. Working directory, highest precedence first: the step's `working-directory`, the job's `defaults.run.working-directory`, the workflow's `defaults.run.working-directory`, then the repo root. A workflow that does not parse as YAML contributes no paths (yamllint owns that failure). Exit 0 when nothing is missing, 1 when a path is missing, 2 when the repo root or the workflows directory cannot be found. When the report names a working directory, leave the path in the workflow as written: the step already runs in that directory, and prefixing the path applies the directory twice.

3. **AGENTS.md version.** `juniper-lint-agents-md-version` with no arguments. The one line `**Version**: <value>` must equal `pyproject.toml`'s `[project].version` as a string (both were `0.17.1` on 2026-11-07). The walk-up looks for a directory that contains both files. A file with no such line exits 0 (`SKIP`). Two or more such lines exit 2, and the search is the whole file, so a second line after the header rule still fails. A `pyproject.toml` with no `[project].version` exits 2. Drift exits 1.

4. **AGENTS.md header.** `juniper-lint-agents-md-header` with no arguments. The header is everything before the first line that is `---` or starts with `## `. It must contain these six bullets in this relative order, each with a non-empty value. Extra bullets may sit between them:

   - `**Project**:`
   - `**Repository**:`
   - `**Author**:`
   - `**License**:`
   - `**Version**:`
   - `**Last Updated**:` matching `YYYY-MM-DD` (that pattern; the lint does not check that the day exists)

   A missing field is named in the report, which also prints the required fields that were present, because that list no longer matches the six. Exit 0 when the header conforms, 1 on a schema miss, 2 when `AGENTS.md` or a repo root (`AGENTS.md` beside `.github/`) cannot be found. This lint does not read `pyproject.toml`. Deleting `**Version**:` to take the version lint's skip still fails here.

The header lint accepts any `**Last Updated**:` value that matches `YYYY-MM-DD`. It does not compare that date with today, and it does not edit the file. A pull request that changes `AGENTS.md` is also checked by `agents-md-touch-up.yml` (workflow name **AGENTS.md Date Check**, job **Verify AGENTS.md Last Updated**). That workflow is not a required context, and it never commits. It warns and passes when the field is absent, fails a value that is not `YYYY-MM-DD` or is later than today's UTC date, passes when the value already equals today's UTC date, and otherwise passes only when this pull request's diff adds a `**Last Updated**:` line. The `juniper-ci-tools` 0.9.1 module text still describes that workflow as rewriting the date on every push. This repository's workflow verifies.

Reproduce the three lints from a checkout:

```bash
pip install "juniper-ci-tools>=0.9.0,<0.10.0"
juniper-lint-workflow-paths
juniper-lint-agents-md-version
juniper-lint-agents-md-header
```

The job calls those console scripts. `scripts/check_doc_links.py`, `util/test_workflow_script_paths.py`, and `util/test_agents_md_version_drift.py` are not in this repository.

#### Job: `async-route-audit`

`ruff check --select ASYNC` over `juniper_data/` (Python 3.12), the CI half of the pre-commit async-route audit.

- Runs independently (no dependencies); a required context outside the Quality Gate

#### Job: `unit-tests`

Core test execution with coverage enforcement across Python 3.12, 3.13, and 3.14 on Ubuntu, and 3.12 on macOS. All four legs are required contexts; none is allowed to fail. A fifth leg, Python 3.15 on Ubuntu, is informational (phase 1 of the Python 3.15 migration): it runs the same steps, but its `include` entry sets `experimental: true`, so the job-level `continue-on-error: ${{ matrix.experimental == true }}` lets it fail without failing the job, and no ruleset requires its context.

- **Depends on**: `pre-commit`
- **Markers**: `-m "unit and not slow"`
- **Timeout**: 60 seconds per test, `--maxfail=5`
- **Coverage**: `python -m coverage report --fail-under=80` (aggregate, branches counted), then `juniper-coverage-gap-map --coverage-json reports/coverage.json --enforce`, which fails the leg when a file's statement coverage is below 90% or a sub-module's (directory's) pooled statement coverage is below 95%. See [Coverage Gates](../REFERENCE.md#coverage-gates)
- **Installs juniper-data-client** from `main` branch via git+https
- **Reports**: JUnit XML, HTML coverage, Cobertura XML, JSON coverage
- **Codecov upload**: Python 3.14 leg only, with `token: ${{ secrets.CODECOV_TOKEN }}`. Both secret stores hold `CODECOV_TOKEN`: the Actions store since 2026-10-29, and the Dependabot store, which a run that Dependabot triggers reads instead, since 2026-11-04. So a Dependabot run uploads with the token too: run 47920551710 (2026-12-07) logged `Token set from input`. Until 2026-11-04 those runs uploaded tokenless. `fail_ci_if_error: false` keeps the step green either way, so it gates nothing. See the notes under [`REFERENCE.md` § GitHub Actions Workflows](../REFERENCE.md#github-actions-workflows)

#### Job: `build`

Package build and verification.

- **Depends on**: `unit-tests`
- Builds sdist and wheel with `python -m build`
- Verifies `.tar.gz` and `.whl` files exist
- Uploads `dist/` as artifact (30 day retention)

#### Job: `dependency-docs`

Captures the environment that installed this repo and uploads it. The capture is a diagnostic artifact. CI does not commit it, and it leaves `conf/requirements.txt` and `conf/requirements-ORIG.txt` alone. Those two files remain the supplemental pip list for `util/setup_environment.bash`.

- **Depends on**: `build`
- **Python**: `PYTHON_TEST_VERSION` (`3.14`)
- **Conda setup**: `conda-incubator/setup-miniconda` with `miniforge-version: latest`, `auto-activate-base: true`, and `python-version` set to `PYTHON_TEST_VERSION`. The version record is the `# vX.Y.Z` comment on that step's SHA pin.
- **Shell**: the install and generate steps use `bash -l {0}` (a login shell). That login shell is what puts Miniforge `conda` and the activated base on `PATH`.
- **Installed before capture**: `juniper-data-client` from `git+https://github.com/pcalnon/juniper-data-client.git@main`, then `pip install ".[all]"`, whose `[test]` extra installs juniper-ci-tools, then `juniper-ci-tools>=0.10.1,<0.12.0`, the same range, so the freeze records the juniper-ci-tools the test jobs install. The freeze is that environment, which is separate from `requirements.lock`.
- **Command**: `juniper-generate-dep-docs` with no arguments. In `juniper-ci-tools` 0.9.0 that console script is `juniper_ci_tools.cli:main`. This repository has no `scripts/generate_dep_docs.sh`.
- **Pip file**: `conf/requirements_ci.txt`. The body is `python -m pip list --format=freeze` for the interpreter running the tool.
- **Conda file**: `conf/conda_environment_ci.yaml`. The body is the `dependencies:` block of `conda env export --no-builds`: lines after `dependencies:` and before the next top-level key (`prefix:` or `variables:`). The generator does not run `conda list --explicit`.
- **Headers**: with no arguments the tool reads `notes/JUNIPER_2026-03-11_JUNIPER-ML_PIP-DEPENDENCY-FILE-HEADER.md` and `notes/JUNIPER_2026-03-15_JUNIPER-ML_CONDA-DEPENDENCY-FILE-HEADER.md`. This repo ships `notes/PIP_DEPENDENCY_FILE_HEADER.md` and `notes/CONDA_DEPENDENCY_FILE_HEADER.md` under different names, so CI writes the two-line fallback (`# <filename> - Generated <date>` and `# Python: <version>`). The conda template ends with a `dependencies:` key. The fallback does not, so the uploaded conda document is a YAML list of dependency lines. `yaml.safe_load` accepts that list, and the step still exits 0.
- **Backups**: an existing output is copied to `conf/requirements_ci_<YYYY-MM-DD_HH-MM-SS>.txt` or `conf/conda_environment_ci_<YYYY-MM-DD_HH-MM-SS>.yaml` before overwrite.
- **Conda missing**: if `conda` is not on `PATH`, the yaml is skipped, a warning is printed, and the command still exits 0. A YAML parse failure exits 1. A missing `pyproject.toml`, or one with no `[project].version`, exits 1.
- **Upload**: artifact `dependency-docs`, retained 90 days: `conf/requirements_ci.txt`, `conf/requirements_ci_*.txt`, `conf/conda_environment_ci.yaml`, `conf/conda_environment_ci_*.yaml`.

Regenerate locally with this repo's headers, from a login shell whose base environment is active:

```bash
pip install "juniper-ci-tools>=0.10.1,<0.12.0"
juniper-generate-dep-docs \
  --pip-header PIP_DEPENDENCY_FILE_HEADER.md \
  --conda-header CONDA_DEPENDENCY_FILE_HEADER.md
```

The checked-in copies under `conf/` are snapshots from the previous generator. The next CI run uploads new artifacts and leaves those committed files in place. Dependabot's `python-minor` group still rewrites the `==` pins in the committed `conf/requirements_ci.txt`, so that file is not the CI capture either.

#### Job: `integration-tests`

Full workflow integration tests.

- **Depends on**: `unit-tests`
- **Condition**: Only on PRs or main/develop branches
- **Markers**: `-m "integration and not slow"`
- **Timeout**: 120 seconds per test, `--maxfail=3`

#### Job: `security`

Multi-tool security scanning. Depends on `pre-commit`. Python 3.12.

1. **Gitleaks**: Secret detection. `gitleaks/gitleaks-action` on `push`, `schedule` and `workflow_dispatch`. A pull request runs two steps of the job's own instead, `Install Gitleaks (pull request)` and `Run Gitleaks over the pull request`. The ruleset, the engine pin, and which commits each event scans are in [Gitleaks ruleset](#gitleaks-ruleset).
2. **Bandit SAST**: Static security analysis with SARIF report
   - Blocking check: fails on medium+ severity and confidence
   - SARIF uploaded to GitHub Security tab
3. **pip-audit**: Dependency vulnerability scanning
   - Filters out `juniper-data` packages (self-referencing)
   - Runs in `--strict` mode
4. **Gitleaks config self-test**: `pytest juniper_data/tests/unit/test_gitleaks_config.py` with `GITLEAKS_PARITY_REQUIRED=1`, after pip-audit. Skipped on `repository_dispatch`.

#### Gitleaks ruleset

Secret detection inside the `security` job. The weekly `security-scan.yml` workflow does not run Gitleaks.

On `push`, `schedule` and `workflow_dispatch` the step is `gitleaks/gitleaks-action` at `e0c47f4f8be36e29cdc102c57e68cb5cbf0e8d1e` (v3.0.0). `GITLEAKS_VERSION` is `8.24.3`, which is also the version that action uses when the variable is unset (`src/index.js` at that SHA). The variable is set so a later action SHA cannot change the engine on its own. A pull request runs the same engine through two steps of the job's own; see **Pull requests** below. `juniper_data/tests/unit/test_gitleaks_config.py` reads the version on both paths from `ci.yml`, and the pull-request install's SHA-256 too.

The action accepts `push`, `pull_request`, `workflow_dispatch`, and `schedule`, and exits on any other event. `ci.yml` also runs on `repository_dispatch`, so the action step and the self-test are both skipped when `github.event_name` is `repository_dispatch`. The action step is skipped on `pull_request` as well.

The job checks out with `fetch-depth: 0`. In `actions/checkout` v7.0.1 that input fetches all history for all branches and tags. The range passed to gitleaks depends on the event. The sources are `src/index.js` and `src/gitleaks.js` at the pinned SHA for the action, the pull-request scan step in `ci.yml`, and gitleaks 8.24.3 `sources/git.go`, which runs `git log -p -U0` followed by the log options, or by `--full-history --all` when there are none:

| Event | What is scanned |
|-------|-----------------|
| `push` with an empty `commits` array | Nothing. The action exits 0. |
| `push` of one commit | `git log -1` on the checked-out tip. |
| `push` of several commits | `--no-merges --first-parent <first>^..<last>`, where `<first>` and `<last>` are the first and last SHAs in the push payload. GitHub caps that array at 2048 commits. |
| `pull_request` | Every commit in `<base>..<head>`, from the event payload's `pull_request.base.sha` and `pull_request.head.sha`, with no `--first-parent`, and with `--remerge-diff`, which adds each two-parent merge commit's own changes. A range that holds an octopus merge fails instead. This is the job's own step, not the action. |
| `schedule`, `workflow_dispatch` | No `--log-opts`. Gitleaks 8.24.3 then runs `git log -p -U0 --full-history --all`: every commit in that full checkout. |

The pull-request scan passes `--remerge-diff` (git 2.36 or later), so `git log -p` also prints, for each two-parent merge commit in `<base>..<head>`, what the merge changed beyond a plain re-merge of its parents: a conflict resolution, or a file added during the merge. A finding in that patch is reported under the merge commit's SHA, with the file's own path, because gitleaks reads the log through a `git` that deletes the notes `--remerge-diff` writes into the merge's file headers (`remerge CONFLICT ...`, `remerge warning: ...`). gitleaks 8.24.3 parses the log with go-gitdiff v0.9.1, which ends a file header at the first line it does not know and re-reads any preamble that holds the word `commit` as a commit header. With the notes left in, a finding in the conflicted file was named `b/<path>`, and a note that named a path such as `.pre-commit-config.yaml`, or quoted a parent subject such as `pre-commit autoupdate`, dropped the merge's SHA from that finding and from every later one in the merge, whose fingerprints were then file-scoped. The filter cannot help a conflicted path that holds a newline: gitleaks' parser skips that file's header, so a finding there can still come back as b/<path>, or without its commit. git prints no such patch for an octopus merge (`diff: warning: Skipping remerge-diff for octopus merges.`), so the step refuses a range that holds one. A clean merge prints nothing, so merging `main` into a pull request does not scan `main`'s side again. No other event scans a merge commit's own patch: `schedule` and `workflow_dispatch` pass none of `--diff-merges`, `-m`, `-c`, `--cc`, `--remerge-diff` or `--first-parent`, so `git log -p` prints none, and the action's `push` range pairs `--first-parent` (which alone would print a merge's first-parent diff) with `--no-merges`, which drops the merge commit. A change made in a merge commit on a pull request's branch is therefore caught by the pull-request scan, before the merge. When the pull request is squash-merged, the change also reaches `main` inside the squash commit, which the `push` of that commit and every later `schedule` scan; when it is merged with a merge commit, the pull-request scan is the only one that sees it. A known value inside a conflict region can surface again under the merge's SHA, and then needs a `.gitleaksignore` entry for that commit. On a `push` of a merge commit, `--first-parent` also leaves out the commits the merge brought in. When those commits came through a pull request, its scan covered them.

`BASE_REF`, when set, replaces the start commit of a `push` range. The pull-request scan does not read it.

Neither the action nor the pull-request scan passes `--config`, and neither sets a config variable. Precedence in 8.24.3 (`cmd/root.go`) is `--config`, then `GITLEAKS_CONFIG` (a path), then `GITLEAKS_CONFIG_TOML` (the TOML text itself), then `<source>/.gitleaks.toml`. The real-engine tests unset both variables so they exercise that last file. A missing `.gitleaks.toml` loads the built-in ruleset. A file that is present replaces it.

The action looks up the repository owner. An organization owner has to set `GITLEAKS_LICENSE` or the step exits 1. A user owner skips that check. This workflow does not set the secret; juniper-data is user-owned.

**Pull requests.** gitleaks-action v3.0.0 lists a pull request's commits with a single unpaginated request, `GET /repos/{owner}/{repo}/pulls/{pull_number}/commits` (`src/gitleaks.js` at the pinned SHA; its bundled `dist/index.js`, the file the action runs, has no `paginate` call). That endpoint returns 30 commits per page by default, oldest first, and lists at most 250 in total. The action scanned `--no-merges --first-parent <page[0]>^..<page[-1]>`. A pull request of more than 30 commits was therefore never scanned past its 30th commit. On a pull request of any length, `--first-parent` from the page's last commit also dropped every commit a merge had brought into the branch, and could walk into `main` instead. On juniper-ml#1797 (88 commits, 39 of them merges) the action's log reads `12 commits scanned.`: one commit of the pull request, plus 11 that were already on `main`. Of juniper-data's 507 pull requests to 2026-11-08, the largest had 18 commits, so the page never cut a scan short here; `--first-parent` did. On #370 (18 commits, nine of them merges) the action logged `14 commits scanned.`: one of the pull request's nine non-merge commits, plus 13 already on `main`. Each of the other eight was the head of its own single-commit pull request (#337, #338, #341, #344, #346, #352, #356 and #360), but those pull requests' scans, like #370's own, ran before 2026-10-25, when `.gitleaks.toml` loaded no rules (**Default ruleset** below), so none of them could have found anything. `BASE_REF` cannot repair the window, because it moves only the start.

A pull request therefore skips the action. `Install Gitleaks (pull request)` downloads `gitleaks_8.24.3_linux_x64.tar.gz` from the gitleaks release and checks it with `sha256sum --check --strict` against `GITLEAKS_SHA256`, the `linux_x64` line of the release's `gitleaks_8.24.3_checksums.txt`. Only then does it unpack the binary into `$RUNNER_TEMP` and put it on `PATH`. `Run Gitleaks over the pull request` then:

- checks that `pull_request.base.sha` and `pull_request.head.sha` are 40-hex commits in the checkout, and fails before it scans when either is not
- logs the commit count of `<base>..<head>` (`git rev-list --count`) next to the payload's `pull_request.commits`, and warns when the two differ
- fails before it scans when `<base>..<head>` holds an octopus merge (`git rev-list --count --min-parents=3`), whose own changes `--remerge-diff` cannot print
- puts a `git` filter, written into `$RUNNER_TEMP`, first on the engine's `PATH`: it runs the runner's `git`, deletes the lines of its output that start with `remerge `, and exits with `git`'s status
- runs the action's own arguments, `detect --redact -v --exit-code=2 --report-format=sarif --log-level=debug`, with `--log-opts=--remerge-diff <base>..<head>` and the report at `reports/security/gitleaks.sarif`, which the `security-reports` artifact uploads
- fails the way the action does: a leak (gitleaks exit 2) fails the step with 1, and any other non-zero gitleaks exit fails it with that code

The scan makes no API call and needs no token. It posts no review comment. The action's comments needed `pull-requests: write`, which this job does not grant, so they could not post either. A finding is in the step log, with its `Fingerprint:` line, and in the report. The job summary carries only the commit count and gitleaks' exit code, not the action's findings table. `util/ad-hoc/2026-11-08_reproduce_gitleaks_pr_commit_window.py` rebuilds the old window and the new range on a scratch clone, and `util/ad-hoc/2026-11-08_verify_gitleaks_pr_scan_tests_are_not_vacuous.py` shows the tests below fail when the old window comes back, or when `--remerge-diff`, the octopus refusal or the `git` filter goes, or when a failure stops failing the required check.

**Known limit: force-pushes.** A commit that a force-push removes from the branch is scanned only by a run started while the branch still held it, and `cancel-in-progress` (the workflow's `concurrency` group) cancels such a run when the next push lands before its scan step; no later `<base>..<head>`, branch or daily scan then reaches the commit, although GitHub still serves it by SHA. The action had the same gap, and scanning the previous head as well (`^<base> <head> <before>`, from the `synchronize` payload) is a follow-up.

**Default ruleset.** `[extend] useDefault = true` is what loads gitleaks' built-in rules. A v8 file with no `[extend]` table loads only the `[[rules]]` written in it. Until 2026-10-25 this file had an `[allowlist]` and no `[[rules]]`, so the step ran with zero rules and a planted token could not fail it. The file now also has a `generic-api-key` entry with no regex of its own. Removing `[extend]` while that entry remains makes gitleaks refuse the config (`generic-api-key: both |regex| and |path| are empty, this rule will have no effect`, from `config/rule.go` in 8.24.3) and the step fails. The zero-rule pass returns when the file is still present and both the table and that rule are gone. The real-engine test builds a `github-pat`-shaped value at runtime and requires that rule to fire through the auto-discovered config.

**Allowlists stay narrow.** In gitleaks 8.24.3 the global `[allowlist]` is OR-only (`condition` is not read there), so a path on it exempts every rule in that file. A top-level `[[allowlists]]` table and a `targetRules` key are both dropped by the loader. The global list in this repo names one historical commit, `4bd37a6c7057e7380cd4470fcc717a76289fa193`, an ARC-AGI public identifier that was later removed.

Conda build strings are the class that comes back on every environment refresh. A spec line is `<package>=<version>=<build>`. `generic-api-key` treats `api` or `key` inside the package name as a key name, and the secret it captures is `<version>=<build>`. A commit-scoped ignore entry cannot name the commit a future refresh will create. `.gitleaks.toml` therefore adds one `[[rules]]` entry with `id = "generic-api-key"` and no `regex` of its own. `extend()` merges that entry into the default rule and keeps the default regex, entropy, keywords, and allowlists. The added allowlist has `condition = "AND"`, so a finding is dropped only when both halves match:

- the path matches one of the two regexes in the file: `conf/conda_environment*.yaml` or `.yml`, or `conf/requirements-conda.txt`
- the whole secret matches the file's regex: a version that starts with a digit, `=`, then a conda build string of the form `h<7 hex>_<n>`, `pyh<7 hex>_<n>`, or `py<digits>h<7 hex>_<n>`

A secret of any other shape in those files still fires. The same spec line outside those paths still fires. Every other rule, including `github-pat`, still fires inside a conda file. The real-engine cases in `test_gitleaks_config.py` pin all three.

**Ignore file.** Each `.gitleaksignore` entry is `<40-hex commit>:<file>:<rule>:<line>`. The nearest non-entry line above a group is a comment that names the class. A file-scoped entry (`<file>:<rule>:<line>`) would also hide a later secret on that line, and the test rejects it. The `Fingerprint:` line that `-v` prints for each finding, on every event and for a finding in a merge commit's own changes too, is already in the entry form, commit first; append it as it stands. A fingerprint that does not start with a commit is file-scoped: never append one.

**Self-test.** pip-audit's `.[all]` install is what puts pytest on the runner. After that install, on every event except `repository_dispatch`, the job runs:

```bash
GITLEAKS_PARITY_REQUIRED=1 python -m pytest juniper_data/tests/unit/test_gitleaks_config.py -v
```

The binary is the one the action placed on `PATH`, or on a pull request the one `Install Gitleaks (pull request)` placed there. With `GITLEAKS_PARITY_REQUIRED=1`, a missing binary fails the step. The unit-test job runs the same file and skips the real-engine cases when `gitleaks` is absent. Its other cases run everywhere: they pin the pull-request wiring in `ci.yml`, and what keeps a leak failing the required `Security Scans` check: the job's name, and no job-level `if` or `continue-on-error`; no `continue-on-error` on the install, the scan or the self-test; the self-test's whole command and its one condition, the `repository_dispatch` skip; the whole digest line; and the report upload under `if: always()`, of `reports/security/`, after the scan. They also run `Run Gitleaks over the pull request`'s own shell under `bash -e` with a stand-in `gitleaks` that records its arguments and exits with the status under test, or that runs `git log` the way gitleaks does, to show that the engine's `git` drops the `remerge` notes and nothing else, not even a line of the merge's own that holds the word `remerge`. One of them has the step refuse an octopus merge. The real-engine run adds the same shell against the engine, in a scratch repository: it has to report a token in the 1st and the 35th commit of a 35-commit range, one on a side branch merged into the range, and one that only a merge commit's own changes hold, added during the merge or written into a conflict resolution. Such a finding has to carry the merge's SHA and the file's own path even when the conflict note says `commit`, and its `Fingerprint:` lines, appended to `.gitleaksignore`, have to clear the next run. It has to pass a clean range whose base commit holds a token, and a clean merge of a base branch that holds one.

Local commands, all of which discover the two files at the repo root:

```bash
gitleaks git --redact .
gitleaks dir --redact .
gitleaks git --redact --log-opts="--remerge-diff origin/main..HEAD" .
```

`git` scans history. `dir` scans the working tree, including gitignored files. The third scans what a pull request from the current branch into an up-to-date `main` would, but without the step's `git` filter, so a finding in a merge's own changes can come back as `b/<path>`, or without its commit. The action and the pull-request scan both invoke the deprecated `detect` subcommand; on 8.24.3 that subcommand uses the same `git log` path as `git`.

#### Job: `lockfile-check`

Validates `requirements.lock` freshness.

- Runs independently (no dependencies)
- Uses `uv pip compile` to regenerate lockfile
- Diffs against committed `requirements.lock`
- Prints remediation command on failure

#### Job: `docker-build`

Builds the image, starts a container, and checks the package import and `GET /v1/health`.

- **Depends on**: `build`
- **Condition**: Only on PRs or main/develop branches

#### Job: `memory-budget`

Runs `util/memory_budget_check.py` against the base branch: each always-loaded memory file that `conf/memory_budget.json` governs (`AGENTS.md`) must stay under its character ceiling.

- **Condition**: pull requests only (its `merge_group` arm cannot fire: the workflow declares no `merge_group` trigger)
- Runs independently (no dependencies); a required context outside the Quality Gate

#### Job: `required-checks`

Quality gate aggregator. Runs `if: always()` and checks status of all required jobs.

**Required to pass** (`success` only): pre-commit, unit-tests, build, docs, lockfile-check

**Conditional** (`success` or `skipped` passes; `failure` or `cancelled` fails the gate): dependency-docs, security, integration-tests, docker-build

#### Job: `slow-tests`

Long-running test execution.

- **Trigger**: Schedule (daily 6 AM UTC) or manual dispatch only
- **Markers**: `-m "slow"`
- **Timeout**: 600 seconds (10 minutes) per test
- **Verdict**: pytest's exit status. A failing slow test fails the job, and so does a run that selects no test (pytest exit 5, with an `::error` annotation naming it): a lane that runs nothing must not pass. `Slow Tests` is a required context; a pull request reports it skipped, which counts as passing

#### Job: `notify`

Build completion notification summary.

---

### publish.yml -- PyPI Publishing

Triggered by a published GitHub Release whose tag starts with `v`. The package is built once, and TestPyPI and then production PyPI publish that one artifact, each upload checked by sha256, with the install check between them in a job that cannot mint a credential: see [One artifact, checked against TestPyPI](#one-artifact-checked-against-testpypi). A `workflow_dispatch` from a release tag only republishes TestPyPI's files, and only for a release run whose TestPyPI jobs passed: see [Recovering a release that did not reach PyPI](#recovering-a-release-that-did-not-reach-pypi).

#### Stage 0: Build and Validate

1. On a re-run attempt, `Reuse an earlier attempt's artifact` looks for this run's `juniper-data-dist` and, when it finds one, skips every later step: a re-run does not rebuild once an artifact exists (a first attempt that failed before its upload leaves none, and its re-run builds)
2. Build package with `python -m build` and validate with `twine check dist/*`
3. `Record SHA256SUMS`, then `Upload dist artifacts`: `dist/` and `SHA256SUMS` as one artifact, `juniper-data-dist`, kept 90 days (the `pypi` gate may wait 30)

No environment and no `id-token`, so the build cannot mint a publishing token. Its guard, `startsWith(github.event.release.tag_name, 'v')`, gates the whole pipeline: every juniper-data release tag is `v<version>`, and a dispatch has no release tag, so it builds nothing.

#### Stage 1: TestPyPI

1. Download `juniper-data-dist` and check `dist/` against `SHA256SUMS`: exactly the recorded files, with their sha256
2. Publish to TestPyPI via `pypa/gh-action-pypi-publish` (OIDC trusted publishing), with no `skip-existing`
3. `Verify TestPyPI serves exactly these files`: TestPyPI's JSON for the version must list exactly those files with those sha256. A file not listed yet is index lag, polled up to 20 times 15 seconds apart; a file listed with another sha256, or one this run did not build, fails at once

The job holds `id-token: write` alone, and runs these steps alone: it checks nothing out and runs no install check.

**Environment**: `testpypi` (no wait timer and no reviewer; deployments only from a release tag matching `v*`, `rc*`, `hf*`, `juniper-*-v*`, `juniper-*-rc*` or `juniper-*-hf*`)

#### Stage 1b: Verify the TestPyPI install

`Verify the TestPyPI install` is a job of its own (ruling 2 of 2026-11-16). It needs `Publish to TestPyPI` and holds `contents: read` alone, with no environment and no `id-token`, so nothing it installs or runs can mint a credential. It sets up Python 3.12, checks nothing out, and runs every command from `$RUNNER_TEMP`, outside any checkout (`python -c` puts its working directory first on `sys.path`, and this repository's root holds `juniper_data/`):

1. Wait 30 seconds for index sync
2. Install from TestPyPI only (`--index-url https://test.pypi.org/simple/`, `--no-deps`, `juniper-data==<version>` with one leading `v` stripped from the tag, which the step reads through its `env`, `RELEASE_TAG`), up to 5 tries 10 seconds apart. The fifth failure fails the step with `… is not installable from TestPyPI after 5 tries (index lag?): Re-run failed jobs; a real failure repeats`
3. Print the installed version from its metadata, and find the package with `importlib.util.find_spec`, which locates `juniper_data` without running it: the step fails, through `SystemExit`, unless the package is found with an origin, so a wheel that holds the metadata alone fails. The print does not compare that version with the tag; the pip pin does. `import juniper_data` would fail a good publish, because `dotenv` is imported at import time and `--no-deps` does not install it. A second index does not fetch dependencies under `--no-deps`; it only widens which `juniper-data` pip will accept. A non-zero `pip` (five times) or `python` fails the step. See [TestPyPI install check](../REFERENCE.md#testpypi-install-check).

Its name holds `TestPyPI`, so juniper-ml's release-train ceremony reads its failure as `HALT_TESTPYPI`, as it reads the TestPyPI job's.

#### Stage 2: Production PyPI

Needs both TestPyPI jobs, `Publish to TestPyPI` and `Verify the TestPyPI install`. Downloads the same `juniper-data-dist`, checks it against `SHA256SUMS`, checks TestPyPI's JSON again (`Verify TestPyPI still serves exactly these files`), publishes to production PyPI, then checks PyPI's JSON (`Verify PyPI serves exactly these files`). It checks out and builds nothing. There is no install check in it.

**Environment**: `pypi` (5-minute wait timer + required reviewer approval)

Both stages use SHA-pinned actions. Neither sets the publish action's `attestations` input, so the pinned `pypa/gh-action-pypi-publish` (v1.14.3) uses its default, `true`: under Trusted Publishing each upload carries PEP 740 attestations. Only the TestPyPI install check reads the version from the release tag (with a leading `v` stripped); the build takes it from `pyproject.toml`, and the sha256 checks from the file names in `SHA256SUMS`.

The `notify-consumers` job runs only after `pypi` succeeds, so a republish dispatch never runs it. A failed notification does not unpublish the release. See [notify-consumers.yml -- Consumer release notification](#notify-consumersyml----consumer-release-notification).

#### One artifact, checked against TestPyPI

Until 2026-11-15 the `testpypi` and `pypi` jobs each ran `python -m build`, so PyPI served a second build of every release: the 0.17.1 wheel is `cce2c167…` on PyPI and `3b8f1a84…` on TestPyPI, 0.17.0's `680c37b5…` against `2842d5b1…`, and 0.16.0's `8560d60c…` against `ead4708d…`; their sdists differ too. The Overtoad's directive (2026-11-15): "deploy to pypi should send the same artifact that was already sent to testpypi. an identical hash check, of the artifacts after testpypi deploy and prior to pypi deploy, might also be helpful here to prevent this from slipping through the cracks again."

Now both publish jobs upload the build job's artifact, and each checks it against `SHA256SUMS` first. TestPyPI's JSON must list exactly those files and sha256 after the TestPyPI upload, before the install check, and again before the PyPI upload; PyPI's JSON must list them after the PyPI upload. An index never takes a second file under a name it already holds, so TestPyPI's record witnesses the files this run built and TestPyPI took: the install check installed their wheel; no check installs the sdist. Only the jobs that upload hold `id-token: write`: the workflow grants nothing (`permissions: {}`), `Build and Validate` holds `contents: read` and `actions: read`, `Publish to TestPyPI` `id-token: write` alone, `Verify the TestPyPI install` `contents: read` alone, `Publish to PyPI` `id-token: write`, the republish job `actions: read` and `id-token: write`, and `notify-consumers` nothing. So the job that can mint runs only the template steps and the upload, and the job that installs the package TestPyPI serves can mint nothing.

The steps marked `One-artifact publish template`, and the whole `republish` job, are juniper-cascor's `publish.yml` copied verbatim (juniper-cascor#763 and #767, swept by #777). They read nothing from this repository but the workflow `env` values `PUBLISH_PACKAGE` (`juniper-data`), `PUBLISH_DIST_DIR` (`dist`) and `PUBLISH_TAG_PREFIX` (`v`: every juniper-data release tag is `v<version>`, and the republish job takes the version from the rest of the tag; the build job's guard repeats the prefix, since a job-level `if:` cannot read `env`), each JSON check's `INDEX_URL`, and the runner's own variables. `juniper_data/tests/unit/test_publish_one_artifact.py` pins the wiring and each job's exact steps, rehearses each template step's own Python, and pins each template step and the republish job, by digest, to juniper-cascor's `publish.yml` at `f5ed30177766` (#777's merge), the commit this port copied: by the digest of each parsed step and, since this change, by the sha256 of each block's text, comments included, which the parsed digests cannot see. Each digest is taken with every `uses:` reduced to its action's name, so a Dependabot bump of an action needs no re-port (the test pins each action to one ref). Those digests are a snapshot, not a link: a template change in juniper-cascor must be re-ported here and the digests updated with it. The contract in full: juniper-cascor's [MANUAL § One Artifact, Checked Against TestPyPI](https://github.com/pcalnon/juniper-cascor/blob/main/docs/ci_cd/MANUAL.md#one-artifact-checked-against-testpypi).

#### Recovering a release that did not reach PyPI

The Overtoad's ladder (ruling of 2026-11-15), in this order. Every rung publishes the files TestPyPI took, or nothing:

1. **Republish TestPyPI's files.** Dispatch `publish.yml` from the release tag:

   ```bash
   gh workflow run publish.yml --repo pcalnon/juniper-data --ref v<version> -f republish_from_testpypi=true
   ```

   Only `Republish the tested files (dispatch only)` runs, behind the same `pypi` gate (a fresh approval, then the 5-minute timer). Its first step then refuses unless the tag's newest release run of `publish.yml` exists and each of its jobs whose name holds `TestPyPI`, `Publish to TestPyPI` and `Verify the TestPyPI install`, concluded success in its latest attempt (ruling 1 of 2026-11-16). A re-run gives every job a record in the new attempt: one it runs again gets its new result, and one "Re-run failed jobs" carries over gets a copy of its earlier one, so each job counts with its newest result. Then it builds nothing: it downloads the version's files from TestPyPI, checks each file's bytes against TestPyPI's JSON and, while the release run's artifact exists (90 days), against its `SHA256SUMS`, uploads them, and checks PyPI's JSON. Once the artifact has expired, TestPyPI's JSON is the only record the files are checked against. It needs neither the release run's artifact nor its re-run window: only the run's record and TestPyPI still holding the files.
2. **If that fails, within 30 days of the release run: "Re-run failed jobs"** on the release run. The re-run reuses the run's artifact and waits at the gate again (a fresh approval, then the 5-minute timer). GitHub refuses a re-run after 30 days.
3. **Otherwise, cut a new patch version.**

**When rung 1 refuses, or a release run failed before PyPI:**

- **A TestPyPI job failed on index lag** (a JSON check gave up, or the install check stopped with `… is not installable from TestPyPI after 5 tries (index lag?)`, before TestPyPI served the version): within 30 days, "Re-run failed jobs" on the release run. It runs the failed job and those after it again. A re-run `Publish to TestPyPI` uploads the same bytes, from the run's artifact, which the index accepts (HTTP 200 for a byte-identical file), and repeats its JSON check; the install check then runs again. Once both pass, the PyPI job waits at the gate as usual, and rung 1 has a release run to accept.
- **The install check failed for real** (the package does not install, or its check fails, and a re-run fails the same way): cut a new patch version. If unsure, Re-run failed jobs first: index lag passes on a re-run, and a real failure repeats. Neither a re-run nor a same-version re-cut can fix a real failure, because the index refuses new bytes under a file name it already holds.
- **A Release that was re-cut**: never delete a Release and publish it again to retry; use "Re-run failed jobs". A re-cut starts a new release run, which builds again. Once TestPyPI holds the version, it refuses the new run's files (it holds those file names), and that failed run is then the tag's newest release run, so rung 1 refuses the tag for good: what is left is "Re-run failed jobs" on the original release run, within 30 days of it, then a new patch version.
- **A tag that is not `v` followed by the exact version**: the republish takes the version from the tag (`PUBLISH_TAG_PREFIX`, then the version), so such a tag cannot be republished, and the job fails without publishing.

A failed `Verify PyPI serves exactly these files` is not in that list: the step runs after the upload, so this run's files are already on PyPI. It has two causes, and only one needs a new version. If PyPI lists a file this run did not build, or one with another sha256, find which upload put it there; only a new patch version ships tested files under a clean version. If the check gave up waiting (PyPI's JSON did not list the files within its 20 attempts), that is index lag: "Re-run failed jobs" on the run whose check gave up (the release run, or the republish's dispatch run), within 30 days of that run, uploads the same bytes again, which the index accepts, and repeats the check; re-running a job behind the `pypi` gate needs a fresh approval, then the 5-minute timer. The PyPI job's `Verify TestPyPI still serves exactly these files` giving up waiting, before the upload, takes the same re-run, on the release run.

Each rung acts on the workflow file as of the tag: a tag cut before juniper-data#543 merged (2026-11-16) has no rung 1, and one cut before this change runs rung 1 without the check of the release run's TestPyPI jobs.

**Never "Re-run all jobs"** on a publish run, nor `gh run rerun <id>` without `--failed`. download-artifact takes the newest artifact of a name, so a re-run build became the file every later job uploaded: juniper-ml's run 38045867684 published a rebuild of juniper-ci-tools 0.9.1 that way. The build job's reuse step now skips such a rebuild, but a tag cut before juniper-data#543 lacks it. The ladder in full: juniper-cascor's [MANUAL § Recovering a Release That Did Not Reach PyPI](https://github.com/pcalnon/juniper-cascor/blob/main/docs/ci_cd/MANUAL.md#recovering-a-release-that-did-not-reach-pypi).

**A republish does not notify consumers.** `notify-consumers` needs the `pypi` job, which a dispatch skips, and sends the release event's tag, which a dispatch lacks. Once the republish run's `Verify PyPI serves exactly these files` passes, re-send from the same tag, so the payload's `sha` is the tag's commit, as a release run's would be:

```bash
gh workflow run notify-consumers.yml --repo pcalnon/juniper-data --ref v<version> -f version=<version>
```

---

### notify-consumers.yml -- Consumer release notification

Tells repos that install `juniper-data` from PyPI that a release is on PyPI. Today the matrix is `juniper-recurrence` and `juniper-canopy`.

- **From a release:** `publish.yml` calls this workflow with the release tag after the production PyPI job. A leading `v` is stripped. The value must be `X.Y.Z`.
- **Manual:** `workflow_dispatch` with a `version` input re-sends for a version already on PyPI. It does not publish.
- **Auth:** `CROSS_REPO_DISPATCH_TOKEN`. `GITHUB_TOKEN` cannot dispatch into another repository. An empty token fails before the POST. `curl --fail-with-body` makes a 403 or 404 fail the step.
- **Event:** `juniper-data-published`, payload `{source: "juniper-data", version, sha}`. `sha` is `github.sha` of this run.
- **204 is not delivery.** GitHub returns 204 whether or not a workflow listens. The next step polls up to 12 times, 10 seconds apart, for a `repository_dispatch` run created at or after 30 seconds before the POST whose `display_title` is `juniper-data-published`. The listener must not set `run-name:`.
- **Two failures.** No successful listing means the step cannot tell whether a run started (check the repo name, and Actions: Read if the consumer is private). A successful listing with no matching run means no listener started. If some listings failed, that second error says how many.

Full contract: [Consumer release notification](../REFERENCE.md#consumer-release-notification).

---

### lockfile-update.yml -- Dependency Lockfile Auto-Update

Regenerates `requirements.lock` from `pyproject.toml` and, when the file changes, pushes a GitHub-signed commit.

- **Push trigger**: `dependabot/pip/**` when `github.actor == dependabot[bot]`. A grouped pip push qualifies even when it edits only `conf/requirements*.txt`.
- **Pull request trigger**: `pyproject.toml` changed, the head repo is this repo, and the branch is not `release/**`. Forks are skipped.
- **Token gate**: `CROSS_REPO_DISPATCH_TOKEN`. Dependabot-triggered runs read the Dependabot secret store. An empty token there skips the rest of the job (green notice). A non-Dependabot run without the token fails the job. Repository Actions secrets are a different store.
- **Compile**: `uv pip compile pyproject.toml --extra api --extra observability --extra mnist --extra equities --upgrade -o requirements.lock`
- **Commit**: `[dependabot skip] Update requirements.lock` via `createCommitOnBranch` when `git diff` shows the regenerated `requirements.lock` changed. The PAT is the author, so the push re-triggers CI.

The lockfile is the Docker pin set for those four extras. `conf/requirements.txt` and `conf/requirements-ORIG.txt` are the local setup snapshots (`util/setup_environment.bash`); keep that pair on the same floors. `conf/requirements_ci.txt` is the committed freeze the `python-minor` group rewrites. The lockfile and the freeze can name different versions, and `--upgrade` can add a transitive the freeze does not list.

`lockfile-check` compiles with `--constraint requirements.lock` and compares pin lines. It fails when the lock no longer satisfies `pyproject.toml`. A newer release inside the current ranges leaves it green, which is why a conf-only Dependabot push can be freshness-green before the `--upgrade` commit lands.

Full review steps: [Dependency Update Workflow](../../notes/DEPENDENCY_UPDATE_WORKFLOW.md).

---

### publish-image.yml -- Container Image

Publishes `ghcr.io/pcalnon/juniper-data` as one manifest for linux/amd64 and linux/arm64. It is not a required check, and it does not run as part of `publish.yml`.

- **Build-only** (pull request touching image inputs, or a manual run with `push` left false): load `data-smoke:<arch>`, no registry login. Smoke-test the import, assert CPU-only (`EXPECT_TORCH=absent`), scan for credentials, then run the serve-and-version check against `pyproject.toml`'s version.
- **Publish** (a `v*` release, or a manual run with `push` true): push each arch by digest with no tag, run the same content checks plus the serve check against that digest, then let the merge job write tags. A release's expected version is the tag minus the leading `v`, and the job stops when that string disagrees with `pyproject.toml`.

The serve check is `util/check_image_serves.py --dist juniper-data --module juniper_data --port 8100`. It starts the image `CMD` and requires `GET /v1/health` to return 200 with a `version` equal to the installed package metadata and to `juniper_data.__version__`. Full contract, including what a failed check leaves in GHCR: [Image serve-and-version gate](../REFERENCE.md#image-serve-and-version-gate).

The merge job (`Publish manifest`) is the only tag writer. It refuses an empty tag list, requires the published list's linux entries to be exactly `amd64` and `arm64` (a non-linux entry does not count), and on a release requires an `X.Y.Z` tag so `:latest` alone cannot go green. Before the CPU-only pull of the tag, it resolves each pushed digest to the one linux image inside it. With provenance attestations on, that digest is an OCI index, and the published list names the image manifests; comparing the two directly fails the job. No step in this job names a `shell:`, so each runs under `bash -e`. See [Publish manifest gates](../REFERENCE.md#publish-manifest-gates).

---

### codeql.yml -- Code Quality Analysis

GitHub CodeQL semantic analysis for Python.

- **Trigger**: Push to main/develop, PRs to main, weekly Monday 6 AM UTC
- Runs `security-and-quality` query suite
- Results appear in GitHub Security tab

---

### claude.yml -- Claude Code

`.github/workflows/claude.yml` replies when someone writes `@claude` in a place the workflow watches. The job checks out with `fetch-depth: 1` and passes a single action input, `anthropic_api_key`, from `secrets.ANTHROPIC_API_KEY`. That is a repository secret: juniper-data is user-owned, so no organization secret can reach it.

Write the phrase in one of these:

- the body of a new issue comment, including a comment on a pull request (`issue_comment`)
- the body of a pull-request review comment
- the body of a submitted pull-request review
- the title or body of an issue at the moment it is opened

The workflow `if` uses `contains(..., '@claude')`. GitHub's `contains` is not case sensitive, so `@Claude` starts the job too. It is also a substring test, so `email@claude.com` and `@claudefoo` start the job as well.

When the job starts, the action checks the phrase again. The default phrase is `@claude`. The match is case-insensitive, and the phrase must sit at the start of the field or after whitespace, and must end at whitespace or one of `. , ! ? ; :`. A miss logs `No trigger found, skipping remaining steps` and the job succeeds with no reply. That is what an `issues` `assigned` delivery does: the workflow starts because the title or body already contains the substring, and `assignee_trigger` is unset so the action does not treat the assignment as a request. The action reads the issue title and body only on `opened`.

The action checks write access before the phrase check. A commenter who is neither `admin` nor `write` fails with `Actor does not have write permissions to the repository`. A login ending in `[bot]` passes that lookup. After a real phrase match, a non-user actor fails with `Workflow initiated by non-human actor` because `allowed_bots` is empty.

A matching run with an empty `ANTHROPIC_API_KEY` fails later:

```text
Environment variable validation failed:
  - Either ANTHROPIC_API_KEY, CLAUDE_CODE_OAUTH_TOKEN, or workload identity federation (ANTHROPIC_FEDERATION_RULE_ID and ANTHROPIC_ORGANIZATION_ID) is required when using direct Anthropic API.
```

This workflow does not set the OAuth token or the federation inputs, and it leaves `use_bedrock`, `use_vertex`, and `use_foundry` at their default `false`.

A phrase in a pull-request title or body never schedules the job: `on:` does not include `pull_request`. The action's default `label_trigger` is `claude`, and this workflow does not subscribe to `labeled`. The action accepts an edited review body; this workflow subscribes only to `submitted`.

The action version is the `# vX.Y.Z` comment on the `uses:` line. Dependabot groups only `github/codeql-action*`, so a bump of `anthropics/claude-code-action` arrives as its own pull request. The behaviour below was read from v1.0.265, the pin on 2026-11-07. After a bump, re-read `src/github/operations/branch.ts`, `src/modes/tag/index.ts` and `src/github/data/fetcher.ts` at the new SHA ([Open pull request checkout](CICD_REFERENCE.md#open-pull-request-checkout)).

On an open pull request that release checks out the head SHA the action loaded (`headRefOid`). The newest repository-activity timestamp on the head branch must be strictly earlier than the mention: `comment.created_at` for a comment, `review.submitted_at` for a submitted review. A push at or after that time fails the job, and the tracking comment is replaced with:

```text
PR #<n> was updated after the trigger (<pushedAt> >= <triggerTime>). Mention Claude again to run on the latest version.
```

Push the commit you want, then mention `@claude`, and leave the branch still until the job checks out. A fork pull request is checked out as the local branch `pr-<number>`; the activity read uses the head repository. Checkout, activity lookup, and the other error strings: [Open pull request checkout](CICD_REFERENCE.md#open-pull-request-checkout).

Tables for events, permissions, and the secret are in [Claude Code Workflow](CICD_REFERENCE.md#claude-code-workflow).

---

## Pre-commit Hooks

### Hook Overview

| Hook                    | Stage        | Tool                 | Files                           | Auto-fix?     |
|-------------------------|--------------|----------------------|---------------------------------|---------------|
| check-yaml              | commit       | pre-commit-hooks     | `*.yaml`, `*.yml`               | No            |
| check-toml              | commit       | pre-commit-hooks     | `*.toml`                        | No            |
| check-json              | commit       | pre-commit-hooks     | `*.json`                        | No            |
| end-of-file-fixer       | commit       | pre-commit-hooks     | All                             | Yes           |
| trailing-whitespace     | commit       | pre-commit-hooks     | All (md linebreaks preserved)   | Yes           |
| check-merge-conflict    | commit       | pre-commit-hooks     | All                             | No            |
| check-added-large-files | commit       | pre-commit-hooks     | All (max 1000 KB)               | No            |
| check-case-conflict     | commit       | pre-commit-hooks     | All                             | No            |
| check-ast               | commit       | pre-commit-hooks     | `*.py`                          | No            |
| debug-statements        | commit       | pre-commit-hooks     | `*.py`                          | No            |
| detect-private-key      | commit       | pre-commit-hooks     | All                             | No            |
| ruff                    | commit       | Ruff v0.15.2         | `juniper_data/**/*.py`          | Yes (`--fix`) |
| ruff-format             | commit       | Ruff v0.15.2         | `juniper_data/**/*.py`          | Yes           |
| mypy (prod)             | commit       | MyPy v1.13.0         | `juniper_data/(?!tests/).*\.py` | No            |
| mypy (test)             | commit       | MyPy v1.13.0         | `juniper_data/tests/.*\.py`     | No            |
| bandit                  | commit       | Bandit v1.7.9        | `juniper_data/(?!tests).*\.py`  | No            |
| yamllint                | commit       | yamllint v1.35.1     | `*.yaml`, `*.yml`               | No            |
| shellcheck              | commit       | ShellCheck v0.10.0.1 | Shell scripts                   | No            |
| no-unencrypted-env      | commit       | Local                | `.env`, `.env.secrets`          | No (blocks)   |
| coverage-check          | **pre-push** | Local                | All (always_run)                | No            |

### File Checks

Standard pre-commit-hooks (v6.0.0) validate file integrity: YAML/TOML/JSON syntax, trailing whitespace, merge conflict markers, large files (max 1000 KB), case conflicts, Python AST validity, debug statements, and private key patterns.

### Ruff (Lint + Format)

Ruff replaces black, isort, flake8, and related tools. Runs on `juniper_data/**/*.py` only.

- **Linting**: Auto-fixes violations with `--fix`
- **Formatting**: Enforces consistent style
- **Config**: `[tool.ruff]` in pyproject.toml (line-length=320, target-version=py312)

### MyPy (Type Checking)

Two separate hooks with different strictness levels:

- **Production code**: `--ignore-missing-imports --no-strict-optional` (requires `types-redis`)
- **Test code**: Same as above plus `--allow-untyped-defs` (relaxed for test functions)

### Bandit (Security)

Runs on production code only (excludes `tests/`). Skips `B101` (assert) and `B311` (random module).

### Coverage Gate (Pre-push)

Runs `scripts/check_module_coverage.py --run-tests` on the pre-push stage: the whole suite under coverage, then the checks. It blocks the push when aggregate coverage is below `COVERAGE_FAIL_UNDER` (default 80%) or a test file is measured. A module below 85% is printed as `WARN` and does not block it. A pass with those warnings prints `PASS: aggregate >= 80.0%; K of N modules below 85.0% (warned above, not enforced)`, not `PASS: All`. CI's per-file gate (90% statement coverage per file, 95% pooled per sub-module) is stricter and does not run here, so a push this hook allows can still fail CI. See [Coverage Gates](../REFERENCE.md#coverage-gates).

### Shell and YAML Linting

- **ShellCheck**: Severity level `warning` (skips style/info). Excludes specific legacy scripts.
- **yamllint**: Relaxed preset with parsable output.

### SOPS Encrypted Files

Blocks commits of unencrypted `.env` or `.env.secrets` files. Ensures secrets are SOPS-encrypted before committing.

---

## Dependabot Configuration

### Python Dependencies

- **Schedule**: Weekly on Mondays at 9 AM ET
- **PR limit**: 5 open PRs
- **Labels**: `dependencies`, `security`
- **Grouping**: Minor + patch updates grouped together
- **Commit prefix**: `deps`

### GitHub Actions

- **Schedule**: Weekly on Mondays
- **PR limit**: 3 open PRs
- **Labels**: `dependencies`, `ci`
- **Commit prefix**: `ci`
- **Grouping**: only `github/codeql-action*` (group `codeql-action`). Other actions, including `anthropics/claude-code-action`, each open their own PR

When Dependabot pushes to `dependabot/pip/**`, `lockfile-update.yml` compiles `requirements.lock` with `--upgrade` and commits when the file changes. That includes grouped updates that never touch `pyproject.toml`. The commit is skipped, green, when `CROSS_REPO_DISPATCH_TOKEN` is absent from the Dependabot secret store.

---

## Quality Gate

The `required-checks` job in ci.yml acts as the merge quality gate. All of these must pass:

| Check                                    | Required    | Failure Impact                                             |
|------------------------------------------|-------------|------------------------------------------------------------|
| pre-commit (code quality)                | Yes         | Blocks merge                                               |
| unit-tests (all Python versions)         | Yes         | Blocks merge                                               |
| build (package verification)             | Yes         | Blocks merge                                               |
| dependency-docs                          | Soft        | Failure or cancellation blocks, skip OK                    |
| security (gitleaks + bandit + pip-audit) | Soft        | Failure or cancellation blocks, skip OK                    |
| docs (link validation)                   | Yes         | Blocks merge                                               |
| lockfile-check                           | Yes         | Blocks merge                                               |
| integration-tests                        | Conditional | Failure or cancellation blocks, skip OK (feature branches) |
| docker-build (image build + smoke test)  | Conditional | Failure or cancellation blocks, skip OK (feature branches) |

A Soft or Conditional lane passes the gate only when its result is `success` or `skipped`. `skipped` is the pass for a lane that does not run on every event. `cancelled` fails the gate: a lane cut short by a newer push or a manual cancel never finished.

The Quality Gate is not the whole merge requirement. The `main` ruleset also requires contexts outside its `needs:`, among them **`Sequence Safety`**, which comes from its own workflow (`sequence-safety.yml`) and so cannot be named there. A green Quality Gate therefore does not mean a PR is mergeable. See [Sequence Safety (required check)](../REFERENCE.md#sequence-safety-required-check) for the ruleset query.

---

## Release Process

1. **Create a GitHub Release** with a tag matching the version (e.g., `v0.4.2`)
2. `publish.yml` triggers automatically
3. **Build, then TestPyPI stage**: `Build and Validate` builds once and uploads `juniper-data-dist` with its `SHA256SUMS`; the TestPyPI job checks the artifact, publishes it, requires TestPyPI's JSON to list exactly those sha256, then `Verify the TestPyPI install`, a job of its own with `contents: read` alone, install-tests it (no environment wait; it sleeps 30 seconds, then tries the install up to 5 times)
4. **PyPI stage**: needs both TestPyPI jobs and requires manual reviewer approval, then publishes the same artifact after checking TestPyPI's JSON again, and checks PyPI's JSON. Nothing is rebuilt. If it never succeeds, follow [Recovering a release that did not reach PyPI](#recovering-a-release-that-did-not-reach-pypi)
5. Approve the PyPI deployment via GitHub environment approval or `gh api`
6. **Notify consumers**: after PyPI succeeds, `notify-consumers.yml` dispatches `juniper-data-published` and waits until the consumer starts a run. A red notify job means the package is already on PyPI. The `pypi` job is the publish verdict.
7. The same release event starts `publish-image.yml` when the tag starts with `v`. That workflow is independent: PyPI success does not prove the image serves or that its tag matches the package. See [publish-image.yml](#publish-imageyml----container-image).

See [PyPI Publishing Procedure](../../../juniper-ml/notes/JUNIPER_2026-06-18_JUNIPER-ECOSYSTEM_PYPI-PUBLISH-PROCEDURE.md) for ecosystem-wide publishing lessons.

---

## Troubleshooting

**Pre-commit hooks not running**: Ensure you've run both `pre-commit install` and `pre-commit install --hook-type pre-push`.

**Ruff modifies files on commit**: This is by design. Ruff auto-fixes lint violations and reformats code. Stage the changes and commit again.

**CI fails but local passes**: Check Python version matrix. CI tests on 3.12, 3.13, and 3.14, plus an informational 3.15 leg whose failure blocks nothing. Ensure your local environment matches.

**Lockfile check fails**: The committed pins no longer satisfy `pyproject.toml`. Refresh with the same extras the workflow uses:

```bash
uv pip compile pyproject.toml --extra api --extra observability --extra mnist --extra equities --upgrade -o requirements.lock
```

**Dependabot PR and `requirements.lock`**: A `python-minor` PR can edit only `conf/requirements*.txt` and still receive `[dependabot skip] Update requirements.lock`. That commit is the `--upgrade` resolution of `pyproject.toml`, so its pins can differ from `conf/requirements_ci.txt`. When the commit is missing, open the Update Lockfile run. A notice that `CROSS_REPO_DISPATCH_TOKEN` is unavailable means the PAT is missing from the Dependabot secret store; the job stays green and `lockfile-check` still enforces freshness. See [Dependency Update Workflow](../../notes/DEPENDENCY_UPDATE_WORKFLOW.md).

**Gitleaks stays green on a token you planted**: The step did not load the built-in ruleset, or the event's range did not include that commit. `.gitleaks.toml` has to keep `[extend] useDefault = true`. `GITLEAKS_CONFIG` (a path) and `GITLEAKS_CONFIG_TOML` (TOML text) are used instead of the file in the tree when either is set. A `push` whose payload has an empty `commits` array exits 0 without scanning. A `repository_dispatch` run skips the step. On a pull request the range is `<base>..<head>`, so a token in a commit that is already on the base branch is outside it, even when the pull request has merged that branch in. A present config with no `[extend]` table and no `[[rules]]` is the zero-rule pass; removing only `[extend]` from the current file fails the step, because the conda `generic-api-key` entry has no regex. See [Gitleaks ruleset](#gitleaks-ruleset).

**A conda environment refresh fails `generic-api-key`**: The new line sits outside the two path regexes, or the captured secret is not `<version>=<build>` in the three build-string shapes in [Gitleaks ruleset](#gitleaks-ruleset). Leave those paths off the global `[allowlist]`; a path there would exempt every rule in the file. A one-off historical finding is a commit-scoped `.gitleaksignore` line under a class comment. The AND allowlist is what covers the next refresh of a matching build string.

**Gitleaks config self-test errors at setup**: `GITLEAKS_PARITY_REQUIRED=1` is set and the fixture finds no binary: `GITLEAKS_BIN` is unset and no `gitleaks` is on `PATH`. Collection succeeds and the static tests pass. Each test that needs the binary reports `ERROR at setup` with `GITLEAKS_PARITY_REQUIRED=1 but no gitleaks binary`, and pytest exits 1, so the step fails. The action step is what installs the pinned 8.24.3 binary on `push`, `schedule` and `workflow_dispatch`, and `Install Gitleaks (pull request)` installs it on a pull request. The unit-test job is allowed to skip the real-engine cases when the binary is absent.

**`Install Gitleaks (pull request)` fails at `sha256sum`**: The tarball the runner downloaded does not match `GITLEAKS_SHA256`. After an engine bump, set `GITLEAKS_VERSION` on this step and on the action step, and take the digest from the `linux_x64` line of the new release's `gitleaks_<version>_checksums.txt`, never from the file the runner downloaded. `test_gitleaks_config.py` pins the version and the digest, so it has to move in the same change. The step also refuses a runner that is not `Linux/X64`, because the digest is for that build.

**`Run Gitleaks over the pull request` fails with `is not a commit in this checkout`**: `pull_request.base.sha` or `pull_request.head.sha` is not a 40-hex commit the checkout holds. The step fails before it scans rather than scan a different range. Check that the job's checkout still sets `fetch-depth: 0`.

**`Run Gitleaks over the pull request` fails with `octopus merge(s)`**: `<base>..<head>` holds a merge of three or more parents. `--remerge-diff` prints no patch for such a merge, so what the merge changed itself could not be scanned, and the step fails rather than pass it unscanned. Redo it as two-parent merges, one branch at a time, and push.

**CodeQL findings**: Review them in the GitHub Security tab. They are not part of the Quality Gate job (`codeql.yml` is its own workflow), but they do block the merge. The `main` ruleset (`juniper-data-rules`) has a `code_scanning` rule for CodeQL and Bandit that blocks a pull request on an alert of severity `error`, or a security alert of severity `high` or `critical` (thresholds `errors` and `high_or_higher`). `Analyze (python)` is a required check, and the ruleset requires review threads to be resolved, so an open code-scanning comment on the diff blocks too. Check the thresholds with `gh api repos/pcalnon/juniper-data/rulesets/14748749 --jq '.rules[] | select(.type == "code_scanning")'`.

**`@claude` produced no reply**: Put the phrase in an issue comment, a pull-request review comment, a submitted review body, or the title or body of an issue when it is opened. Case does not matter (`@Claude` works); a word boundary does. A green run that logs `No trigger found, skipping remaining steps` means the action's word-boundary check rejected the phrase, or the event was an assignment. See [claude.yml](#claudeyml----claude-code).

**`@claude` failed before a reply**: `Actor does not have write permissions to the repository` means the commenter lacks write. `Workflow initiated by non-human actor` means a bot; `allowed_bots` is unset. `Environment variable validation failed` naming `ANTHROPIC_API_KEY` means the secret was empty for this repo.

**`@claude` on a pull request stops with `was updated after the trigger`**: The head commit's push time is at or after the mention. The tracking comment is that error. Push the commit you want, mention `@claude` again, and leave the branch still until the job checks out. `Could not determine when <sha> was pushed` means the newest activity on the head branch did not end at that SHA. See [Open pull request checkout](CICD_REFERENCE.md#open-pull-request-checkout).

**TestPyPI publish fails**: Check that the release tag matches the version in `pyproject.toml`. Version is extracted by stripping one leading `v` from the tag. The install check (`Verify the TestPyPI install`, a job of its own) uses only `https://test.pypi.org/simple/` and `--no-deps`. Do not add a second index. Its Python line prints installed metadata and finds the package with `importlib.util.find_spec`, without running it; it does not compare the version with the tag, and `import juniper_data` is the wrong check (`dotenv` is not installed). See [TestPyPI install check](../REFERENCE.md#testpypi-install-check).

**A publish sha256 check fails**: `Verify the dist against SHA256SUMS` means the downloaded `dist/` holds a file the build did not record, or misses or alters one: re-run the failed jobs, and if it fails again do not publish that artifact. `Verify TestPyPI serves exactly these files` (TestPyPI job) or `Verify TestPyPI still serves exactly these files` (PyPI job, before its upload) failing at once means TestPyPI lists a file this run did not build, or one with another sha256, usually an earlier upload of the same version: nothing has reached PyPI, so do not publish this version from this run. `Verify PyPI serves exactly these files` runs after the PyPI upload, so when it fails the files are already on PyPI: compare PyPI's JSON for the version with the run's `SHA256SUMS` (TestPyPI's JSON holds the same digests), and if they differ, cut a new patch version, since PyPI never takes a file name twice. A JSON check that gives up after 20 attempts is index lag (19 sleeps of 15 seconds, plus up to 20 request timeouts of 30 seconds): use **Re-run failed jobs** on the run whose check gave up (the release run, or the republish's dispatch run), within 30 days of that run, since an index accepts a re-upload of identical files. See [Recovering a release that did not reach PyPI](#recovering-a-release-that-did-not-reach-pypi).

**Image merge job: `manifest list references` vs `verified build digests`**: The arch digest is an OCI index when provenance attestations are on, and the published list names the linux image inside it. The job resolves each pushed digest to that image before it compares, so this error means the list does not name exactly the images the build jobs verified: one is missing, or another is listed. See [Publish manifest gates](../REFERENCE.md#publish-manifest-gates).

**Image merge job: `produced no X.Y.Z image tag`**: The release still applied `:latest`. The semver rules did not match the tag. `:latest` alone is not a successful versioned publish.

**Publish run red after PyPI succeeded**: The `notify-consumers` job failed. PyPI already has the release. A 204 from the dispatch API is only acceptance.

If the error says the consumer's runs could not be listed, check `CROSS_REPO_DISPATCH_TOKEN` and Actions: Read on a private consumer. If it says no `juniper-data-published` run started in about two minutes, the consumer workflow needs `repository_dispatch: types: [juniper-data-published]` and must not set `run-name:`. Re-send with `workflow_dispatch` once that is fixed; do not cut another release to retry.

See [Consumer release notification](../REFERENCE.md#consumer-release-notification).

**Image job fails the serve-and-version step**: The arch was already pushed by digest. No tag is written unless every arch exports its digest. Read the `::error::` from `util/check_image_serves.py`: metadata, `juniper_data.__version__`, and `/v1/health` `version` must all equal the expected `X.Y.Z`. On a release that value is the tag without `v`, and it must equal `pyproject.toml`. See [Image serve-and-version gate](../REFERENCE.md#image-serve-and-version-gate).

**Per-file coverage gate fails in CI**: The leg's log lists each file below 90% statement coverage and each sub-module below 95% pooled. Reproduce it with the three commands under [Coverage Gates](../REFERENCE.md#coverage-gates). `scripts/check_module_coverage.py` uses another threshold (85%, warning only) on another basis (branches counted), so it can pass where the gate fails.

**`Documentation Links` is red and pre-commit was green**: The hook runs `juniper-check-doc-links` only, so pre-commit never checks the workflow script paths, AGENTS.md version, or AGENTS.md header steps. When the failed step is the link check: locally, the hook runs only when the commit includes a `.md` file (`files: \.md$`). CI's `Pre-commit` job runs it on every push (`pre-commit run --all-files`), with the job's arguments, so a red link check beside a green `Pre-commit` check points at the two having resolved different `juniper-doc-tools` releases. The job installs `juniper-doc-tools>=0.1.0,<0.2.0` afresh, while the hook's environment is restored from `actions/cache`. Run `juniper-check-doc-links` with the job's arguments. Commands and exit codes: [Job: docs](#job-docs).

**The date check failed after `Documentation Links` passed**: `agents-md-touch-up.yml` is a different workflow. It runs when the pull request changes `AGENTS.md`, it is not a required context, and it never rewrites the date. Set `**Last Updated**:` to today's UTC date, or to another `YYYY-MM-DD` that this pull request's diff adds. A value that already equals today's UTC date passes without appearing in the diff.

**`dependency-docs` conda artifact is a YAML list**: the job calls `juniper-generate-dep-docs` with no arguments, so it does not load `notes/CONDA_DEPENDENCY_FILE_HEADER.md`. Pass `--conda-header CONDA_DEPENDENCY_FILE_HEADER.md` and `--pip-header PIP_DEPENDENCY_FILE_HEADER.md` when you want the committed header shape.

**`dependency-docs` succeeds and uploads no conda file**: `conda` was not on `PATH`. The tool warns and exits 0. The job's install and generate steps need `shell: bash -l {0}` after `setup-miniconda`. A non-login shell does not see the activated base.

---

## End of CI/CD Manual
