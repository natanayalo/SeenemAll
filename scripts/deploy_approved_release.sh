#!/usr/bin/env bash
set -euo pipefail

repo=natanayalo/SeenemAll
run_id=${1:-}
if [[ ! $run_id =~ ^[0-9]+$ || $# != 1 ]]; then
  printf 'Usage: %s APPROVED_GITHUB_RUN_ID\n' "$0" >&2
  exit 2
fi
: "${SEENEMALL_COMPOSE_FILE:?Set the operator-owned production Compose file}"
: "${SEENEMALL_COMPOSE_PROJECT:?Set the existing production Compose project name}"
if [[ ! $SEENEMALL_COMPOSE_PROJECT =~ ^[a-z0-9][a-z0-9_-]*$ ]]; then
  printf 'Invalid Compose project name\n' >&2
  exit 2
fi
project_file=$(realpath "$SEENEMALL_COMPOSE_FILE")
project_dir=$(dirname "$project_file")
active_images="$project_dir/.${SEENEMALL_COMPOSE_PROJECT}-release-images.yml"
compose=(docker compose --project-name "$SEENEMALL_COMPOSE_PROJECT" -f "$project_file")
exec 9>"$project_dir/.${SEENEMALL_COMPOSE_PROJECT}-deploy.lock"
flock -n 9
if [[ -f $active_images ]]; then compose+=(-f "$active_images"); fi

temp_dir=$(mktemp -d "$project_dir/.seenemall-release.XXXXXXXX")
trap 'rm -rf -- "$temp_dir"' EXIT
run=$(gh api "repos/$repo/actions/runs/$run_id")
commit=$(jq -er '
  select(.event == "workflow_dispatch" and .head_branch == "master" and .conclusion == "success"
    and (.path | split("@")[0]) == ".github/workflows/release.yml")
  | .head_sha | select(test("^[a-f0-9]{40}$"))
' <<< "$run")
gh api "repos/$repo/actions/runs/$run_id/approvals" |
  jq -e 'any(.[]; .state == "approved" and .user.login == "natanayalo" and
    any(.environments[]; .name == "seenemall-production"))' >/dev/null
gh run download "$run_id" --repo "$repo" --name seenemall-approved-release --dir "$temp_dir"
manifest="$temp_dir/seenemall-release.json"
jq -e --arg commit "$commit" '.commit == $commit' "$manifest" >/dev/null
api=$(jq -er '.api | select(test("^ghcr\\.io/natanayalo/seenemall-api@sha256:[a-f0-9]{64}$"))' "$manifest")
frontend=$(jq -er '.frontend | select(test("^ghcr\\.io/natanayalo/seenemall-frontend@sha256:[a-f0-9]{64}$"))' "$manifest")

write_images() {
  printf 'services:\n  api:\n    image: "%s"\n  frontend:\n    image: "%s"\n' "$2" "$3" > "$1"
}

write_images "$temp_dir/candidate.yml" "$api" "$frontend"
"${compose[@]}" -f "$temp_dir/candidate.yml" config --format json | jq -e '
  [ .services.api, .services.frontend ] | all(. != null and
    all((.volumes // [])[]; (.target == "/app" or (.target | startswith("/app/"))) | not))
' >/dev/null

previous_api=$("${compose[@]}" ps --status running -q api)
previous_frontend=$("${compose[@]}" ps --status running -q frontend)
if [[ -z $previous_api || -z $previous_frontend ]]; then
  printf 'An existing running API and frontend are required for rollback.\n' >&2
  exit 1
fi
rollback_api="seenemall-rollback-api-$SEENEMALL_COMPOSE_PROJECT:$run_id"
rollback_frontend="seenemall-rollback-frontend-$SEENEMALL_COMPOSE_PROJECT:$run_id"
docker image tag "$(docker inspect --format '{{.Image}}' "$previous_api")" "$rollback_api"
docker image tag "$(docker inspect --format '{{.Image}}' "$previous_frontend")" "$rollback_frontend"
write_images "$temp_dir/rollback.yml" "$rollback_api" "$rollback_frontend"
docker pull "$api"
docker pull "$frontend"

healthy() {
  for ((attempt = 0; attempt < 30; attempt++)); do
    if "${compose[@]}" -f "$1" exec -T api python -c \
      'from urllib.request import urlopen; urlopen("http://127.0.0.1:8000/healthz", timeout=2).close()' \
      && "${compose[@]}" -f "$1" exec -T frontend node -e \
      'fetch("http://127.0.0.1:3000/", {signal: AbortSignal.timeout(2000)}).then(r => {if (!r.ok) process.exit(1)}).catch(() => process.exit(1))'; then
      return 0
    fi
    sleep 2
  done
  return 1
}

rollout() {
  "${compose[@]}" -f "$1" up --detach --no-deps --no-build --pull never --wait --wait-timeout 60 api frontend \
    && healthy "$1"
}

if rollout "$temp_dir/candidate.yml" && mv -fT -- "$temp_dir/candidate.yml" "$active_images"; then
  printf 'Deployed approved SeenemAll commit %s from run %s\n' "$commit" "$run_id"
  exit 0
fi
printf 'Rollout failed; restoring the previous API and frontend images.\n' >&2
if ! rollout "$temp_dir/rollback.yml"; then
  printf 'Rollback failed. Previous images: %s %s\n' "$rollback_api" "$rollback_frontend" >&2
  exit 2
fi
printf 'Previous images restored and healthy.\n' >&2
exit 1
