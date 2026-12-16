#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
project="seenemall-e2e-${GITHUB_RUN_ID:-local}-$$"
export COMPOSE_DISABLE_ENV_FILE=1
compose=(docker compose --project-name "$project" -f tests/e2e/compose.yml)
artifacts="$PWD/.tmp/e2e"
mkdir -p "$artifacts"

cleanup() {
  result=$?
  trap - EXIT
  if [[ -n ${api_pid:-} ]]; then kill "$api_pid" 2>/dev/null || true; fi
  if [[ -n ${frontend_pid:-} ]]; then kill "$frontend_pid" 2>/dev/null || true; fi
  "${compose[@]}" logs --no-color > "$artifacts/services.log" 2>&1 || true
  "${compose[@]}" down --volumes --remove-orphans || result=1
  exit "$result"
}
trap cleanup EXIT

python_bin=${E2E_PYTHON:-python}
api_port=${E2E_API_PORT:-18000}
frontend_port=${E2E_FRONTEND_PORT:-13000}
export E2E_API_URL="http://127.0.0.1:$api_port"
export E2E_FRONTEND_URL="http://127.0.0.1:$frontend_port"
export E2E_OUTPUT_DIR="$artifacts/playwright"

"${compose[@]}" up --detach --wait --wait-timeout 150
db_address=$("${compose[@]}" port db 5432)
search_address=$("${compose[@]}" port search 9200)
export DATABASE_URL="postgresql+psycopg2://seenemall_e2e:seenemall_e2e@$db_address/seenemall_e2e"
export ELASTICSEARCH_URL="http://$search_address"
export ELASTICSEARCH_ITEMS_INDEX=seenemall_e2e_items ANN_BACKEND=elasticsearch EMBED_VERSION=v1
export PYTHONPATH="$PWD" TESTING=1 TMDB_API_KEY="" EVAL_DB_DSN=""
export API_AUTH_ENABLED=0 RERANK_ENABLED=0 INTENT_ENABLED=0

"$python_bin" -m alembic upgrade head
"$python_bin" tests/e2e/catalog.py

"$python_bin" -m uvicorn --app-dir tests/e2e e2e_app:app --host 127.0.0.1 --port "$api_port" > "$artifacts/api.log" 2>&1 &
api_pid=$!
(
  cd frontend
  export API_PROXY_TARGET="$E2E_API_URL" VITE_API_URL="" VITE_API_KEY=""
  exec node node_modules/vite/bin/vite.js --host 127.0.0.1 --port "$frontend_port" --strictPort
) > "$artifacts/frontend.log" 2>&1 &
frontend_pid=$!

wait_for_http() {
  local url=$1 pid=$2
  for ((attempt = 0; attempt < 60; attempt++)); do
    kill -0 "$pid" 2>/dev/null || break
    if curl --fail --silent --max-time 2 "$url" > /dev/null; then return 0; fi
    sleep 1
  done
  printf 'Service did not become ready at %s\n' "$url" >&2
  return 1
}
wait_for_http "$E2E_API_URL/healthz" "$api_pid"
wait_for_http "$E2E_FRONTEND_URL/" "$frontend_pid"
(cd frontend && npx --no-install playwright test)
