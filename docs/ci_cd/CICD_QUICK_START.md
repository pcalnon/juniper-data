# CI/CD Quick Start

## Run juniper-data CI Checks Locally in 5 Minutes

**Version:** 0.4.8
**Status:** Active
**Last Updated:** November 30, 2026
**Project:** Juniper - Dataset Generation Service

---

## Table of Contents

- [Prerequisites](#prerequisites)
- [Install Pre-commit](#install-pre-commit)
- [Run All Local Checks](#run-all-local-checks)
- [Run Individual Checks](#run-individual-checks)
- [Run Coverage Gate](#run-coverage-gate)
- [Verify Before Push](#verify-before-push)
- [Common Issues](#common-issues)
- [Next Steps](#next-steps)

---

## Prerequisites

- [ ] Python >= 3.12 installed
- [ ] Conda environment `JuniperData` activated (`conda activate JuniperData`)
- [ ] Dev dependencies installed: `pip install -e ".[all]"`

---

## Install Pre-commit

```bash
# Install pre-commit hooks (one-time)
pre-commit install
pre-commit install --hook-type pre-push
```

After installation, hooks run automatically on `git commit` (code quality) and `git push` (coverage gate).

---

## Run All Local Checks

```bash
# Run all pre-commit hooks on all files
pre-commit run --all-files
```

This runs:

1. **File checks** -- YAML, TOML, JSON validation; trailing whitespace; merge conflicts; large files; debug statements
2. **Ruff** -- linting + auto-fix + formatting
3. **MyPy** -- type checking (production code strict, test code relaxed)
4. **Bandit** -- security scan
5. **yamllint** -- YAML linting
6. **ShellCheck** -- shell script linting

---

## Run Individual Checks

```bash
# Ruff linting only
pre-commit run ruff --all-files

# Ruff formatting only
pre-commit run ruff-format --all-files

# MyPy type checking only
pre-commit run mypy --all-files

# Bandit security scan only
pre-commit run bandit --all-files

# YAML lint only
pre-commit run yamllint --all-files
```

---

## Run Coverage Gate

The coverage check is on the **pre-push** stage (not pre-commit) to keep commits fast:

```bash
# Run coverage check manually
pre-commit run coverage-check --all-files --hook-stage pre-push

# Or run the script directly
python scripts/check_module_coverage.py --run-tests
# Fails below 80% aggregate; lists modules below 85% without failing
```

CI's per-file gate is stricter, and this hook does not run it: 90% statement coverage per file and 95% pooled per sub-module (`juniper-coverage-gap-map --enforce`). See [Coverage Gates](../REFERENCE.md#coverage-gates) for the commands that reproduce it.

---

## Verify Before Push

Complete pre-push checklist:

```bash
# 1. Run all code quality checks
pre-commit run --all-files

# 2. Run tests with coverage
pytest --cov=juniper_data --cov-report=term-missing --cov-fail-under=80

# 3. Check coverage the way CI does (90% per file, 95% per sub-module)
pytest -m "unit and not slow" juniper_data/tests/unit --cov=juniper_data --cov-report=json:reports/coverage.json
juniper-coverage-gap-map --coverage-json reports/coverage.json --enforce   # pip install "juniper-ci-tools>=0.10.1,<0.12.0" (the [test] extra installs it)

# 4. Validate documentation links: the CI docs job's command (pip install juniper-doc-tools)
juniper-check-doc-links --exclude templates --exclude history --exclude legacy --exclude pull_requests --exclude releases --exclude analysis --exclude fixes --exclude development --exclude CHANGELOG.md --exclude tmp --cross-repo skip

# 5. The rest of Documentation Links. Pre-commit does not run these.
pip install "juniper-ci-tools>=0.9.0,<0.10.0"
juniper-lint-workflow-paths
juniper-lint-agents-md-version
juniper-lint-agents-md-header
```

---

## Common Issues

**`pre-commit` not found**: Install with `pip install pre-commit` or ensure `.[all]` extras are installed.

**Ruff auto-fix changes files**: This is expected. Ruff applies fixes on commit. Stage the changes and commit again.

**MyPy import errors**: MyPy is configured with `--ignore-missing-imports` for third-party packages. If you see persistent errors, ensure `types-redis` is installed.

**Coverage below 80%**: Run `python scripts/check_module_coverage.py --run-tests` to see the aggregate and the modules below 85%. A pass that still printed `WARN` says `PASS: aggregate >= 80.0%; K of N modules below 85.0% (warned above, not enforced)`. `PASS: All` means no module was under 85%. CI also fails a file below 90% statement coverage or a sub-module below 95% pooled; its log names them.

**`Documentation Links` fails after pre-commit passed**: Pre-commit runs only the link check: locally only when the commit includes a `.md` file, and in CI's `Pre-commit` job on every push. Run the three commands in step 5, and step 4's link check when that is the failed step. A date-check failure on `AGENTS.md` is `agents-md-touch-up.yml`, which verifies `**Last Updated**:` and does not rewrite it. See [Job: docs](CICD_MANUAL.md#job-docs).

**Lockfile check fails in CI**: The pins no longer satisfy `pyproject.toml`. Regenerate with `uv pip compile pyproject.toml --extra api --extra observability --extra mnist --extra equities --upgrade -o requirements.lock`.

**Grouped Dependabot PR, lockfile differs from `conf/requirements_ci.txt`**: `lockfile-update.yml` compiles with `--upgrade` on every `dependabot/pip/**` push by `dependabot[bot]`, including pushes that leave `pyproject.toml` unchanged. Review `[dependabot skip] Update requirements.lock` as that resolution. A missing commit with a green Update Lockfile run usually means `CROSS_REPO_DISPATCH_TOKEN` is absent from the Dependabot secret store. See [Dependency Update Workflow](../../notes/DEPENDENCY_UPDATE_WORKFLOW.md).

**Image publish fails after a green import**: `publish-image.yml` also runs `util/check_image_serves.py`. `GET /v1/health` must return 200, and its `version`, `juniper_data.__version__`, and the installed `juniper-data` metadata must equal one `X.Y.Z`. On a release that value is the tag without a leading `v`, and it must match `pyproject.toml`. A docs-only change does not run the workflow. See [Image serve-and-version gate](../REFERENCE.md#image-serve-and-version-gate).

**Image publish: `manifest list references` vs `verified build digests`**: The merge job resolves each pushed digest (an OCI index when provenance attestations are on) to its one linux image before comparing it with the published list, so the error means the list does not name exactly the images the build jobs verified. A release that only applied `:latest` fails `produced no X.Y.Z image tag`. See [Publish manifest gates](../REFERENCE.md#publish-manifest-gates).

**Release publish is red after PyPI succeeded**: `notify-consumers.yml` did not see a consumer run. GitHub's dispatch `204` is not delivery. The listener must declare `repository_dispatch: types: [juniper-data-published]` and must not set `run-name:`. Re-send with `workflow_dispatch`; do not republish. See [Consumer release notification](../REFERENCE.md#consumer-release-notification).

**A release did not reach PyPI**: dispatch `publish.yml` from the release tag with `-f republish_from_testpypi=true`. It copies TestPyPI's files to PyPI behind the same approval and builds nothing, and it refuses unless the tag's newest release run passed both its TestPyPI jobs (`Publish to TestPyPI` and `Verify the TestPyPI install`) in their latest attempt. A dispatch runs the workflow file at its tag, so a tag cut before juniper-data#543 merged (2026-11-16) has no republish dispatch. If that fails, within 30 days of the release run use **Re-run failed jobs** on it (never "Re-run all jobs"); otherwise cut a new patch version. A TestPyPI job that failed on index lag takes **Re-run failed jobs** too; an install check that fails for real takes a new patch version. A republish does not notify consumers. See [Recovering a release that did not reach PyPI](CICD_MANUAL.md#recovering-a-release-that-did-not-reach-pypi).

**`@claude` in a pull-request title does nothing**: Comment on the PR, or put `@claude` in a submitted review body. The workflow does not subscribe to `pull_request`, so a title or body there never schedules it. The workflow `if` is a case-insensitive substring test, and the action then requires the phrase at a word boundary. A green log line `No trigger found, skipping remaining steps` means the job started and the action declined. See [claude.yml](CICD_MANUAL.md#claudeyml----claude-code).

**`@claude` on a pull request fails with `was updated after the trigger`**: The head branch moved at or after the comment or submitted review. Mention `@claude` again once the commit you want is the tip, and leave the branch still while the job checks out. See [claude.yml](CICD_MANUAL.md#claudeyml----claude-code).

---

## Next Steps

- [CI/CD Manual](CICD_MANUAL.md) -- comprehensive guide to all CI/CD pipelines and workflows
- [CI/CD Reference](CICD_REFERENCE.md) -- complete job, hook, and environment variable reference
- [Testing Quick Start](../testing/TESTING_QUICK_START.md) -- get tests running locally

---

**Last Updated:** November 30, 2026
**Version:** 0.4.8
**Status:** Active
