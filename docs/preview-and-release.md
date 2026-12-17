# Preview and release

## Run the preview

```bash
python -m pip install -r requirements.txt
npm --prefix frontend ci
(cd frontend && npx --no-install playwright install chromium)
bash scripts/run_e2e.sh
```

Use Python 3.12, Node 22, and Docker Compose. Set `E2E_PYTHON` to use a
virtualenv. The test creates a temporary Compose project, applies Alembic to an
empty PostgreSQL database, indexes two synthetic titles in Elasticsearch, and
runs the FastAPI and Vite processes on loopback. Set `E2E_API_PORT` and
`E2E_FRONTEND_PORT` if their defaults (18000 and 13000) are in use. The
preview uses deterministic embeddings and disables neural intent and reranking.
Logs and Playwright failure artifacts are under `.tmp/e2e/`.

## Approve a merge and release

For the Windows site, review the current SeenemAll PR on GitHub and choose
**Merge & Deploy** on its Code Agent dashboard card. The App merges the reviewed
revision, and the release workflow builds images after both push workflows pass
at that merge commit. The Windows runner uses the dashboard request to select
that release, checks the site, and reports the outcome in Deployments.

For a manually dispatched release:

1. Review the PR at its current commit and check that CI and SeenemAll E2E have
   passed before approving. GitHub invalidates stale approvals when new commits
   are pushed. When merging via GitHub CLI, pass the reviewed commit as
   `gh pr merge --squash --match-head-commit <reviewed-sha> <number>`.
2. Dispatch **SeenemAll Release** from `master` after both push workflows
   succeed. Review the exact source commit and the API and frontend digests in
   the job summary before approving `seenemall-production` as `natanayalo`.
3. Run the approved release on the separate, operator-managed Linux deployment
   host. Use a read-only GitHub credential for the workflow and registry. Use
   the site's existing Compose file and project with working `api` and
   `frontend` services. The production Compose file must use image contents
   at `/app` and any site credentials or volumes must be defined by the owner.

```bash
export SEENEMALL_COMPOSE_FILE=/path/to/seenemall-production.yml
export SEENEMALL_COMPOSE_PROJECT=seenemall-production
bash scripts/deploy_approved_release.sh <approved-actions-run-id>
```

The deployment script checks GitHub's approval record, pulls the approved
digests, and replaces only API and frontend. It checks API `/healthz` and the
frontend root, records the active image override beside the production Compose
file, and restores the previous images if rollout or either health check fails.
Database or index migrations need a separate rollout when a release requires
them. Bootstrap an initial site before using this update-and-rollback procedure.

The public repository uses GitHub-hosted runners for pull requests. Keep the
deployment host outside public pull-request execution and outside Code Agent's
task containers.
