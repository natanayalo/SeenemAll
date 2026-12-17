"""Exercise the release gate and rollback without a production host."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or not all(shutil.which(tool) for tool in ("jq", "flock")),
    reason="The external deployment runner uses Linux, jq, and flock",
)

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("mode", "exit_code"),
    [
        ("approved", 0),
        ("unapproved", 1),
        ("rollback", 1),
        ("api_health_fail", 1),
        ("frontend_health_fail", 1),
        ("rollback_fail", 2),
    ],
)
def test_approved_release(mode, exit_code, tmp_path, monkeypatch):
    command = tmp_path / "stub"
    command.write_text(
        """#!/usr/bin/env bash
set -eu
printf '%s %s\n' "${0##*/}" "$*" >> "$CALLS"
case "${0##*/} $*" in
  "gh api "*"/approvals")
    if [[ $MODE == unapproved ]]; then echo '[]'
    else echo '[{"state":"approved","user":{"login":"natanayalo"},"environments":[{"name":"seenemall-production"}]}]'
    fi ;;
  "gh api "*)
    jq -n --arg sha "$SHA" '{head_sha:$sha,event:"workflow_dispatch",head_branch:"master",
      conclusion:"success",path:".github/workflows/release.yml"}' ;;
  "gh run download "*)
    jq -n --arg sha "$SHA" --arg digest "$DIGEST" '{commit:$sha,
      api:("ghcr.io/natanayalo/seenemall-api@sha256:"+$digest),
      frontend:("ghcr.io/natanayalo/seenemall-frontend@sha256:"+$digest)}' > "${@: -1}/seenemall-release.json" ;;
  "docker compose "*config*"--format json") echo '{"services":{"api":{},"frontend":{}}}' ;;
  "docker compose "*ps*"--status running -q "*) echo "running-${@: -1}" ;;
  "docker inspect "*) printf 'sha256:%s\n' "$DIGEST" ;;
  "docker compose "*candidate.yml*"up "*)
    [[ $MODE != rollback ]] ;;
  "docker compose "*candidate.yml*"exec -T api "*)
    [[ $MODE != api_health_fail && $MODE != rollback_fail ]] ;;
  "docker compose "*candidate.yml*"exec -T frontend "*)
    [[ $MODE != frontend_health_fail ]] ;;
  "docker compose "*rollback.yml*"up "*)
    [[ $MODE != rollback_fail ]] ;;
  "sleep "*) : ;;
esac
""",
        encoding="utf-8",
    )
    command.chmod(0o755)
    for name in ("gh", "docker", "sleep"):
        (tmp_path / name).symlink_to(command)
    site_file = tmp_path / "compose.yml"
    site_file.touch()
    calls = tmp_path / "calls.log"
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("CALLS", str(calls))
    monkeypatch.setenv("MODE", mode)
    monkeypatch.setenv("SHA", "a" * 40)
    monkeypatch.setenv("DIGEST", "b" * 64)
    monkeypatch.setenv("SEENEMALL_COMPOSE_FILE", str(site_file))
    monkeypatch.setenv("SEENEMALL_COMPOSE_PROJECT", "seenemall-production")

    result = subprocess.run(
        ["bash", str(REPO / "scripts/deploy_approved_release.sh"), "123"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == exit_code, result.stderr
    log = calls.read_text(encoding="utf-8")
    active = tmp_path / ".seenemall-production-release-images.yml"
    if mode == "approved":
        assert "Deployed approved SeenemAll commit" in result.stdout
        assert active.read_text(encoding="utf-8").count("@sha256:") == 2
    elif mode == "unapproved":
        assert "docker " not in log
        assert not active.exists()
    else:
        assert "rollback.yml up " in log
        assert not active.exists()

        if mode in {"api_health_fail", "rollback_fail"}:
            assert "candidate.yml exec -T api " in log
            assert "candidate.yml exec -T frontend " not in log
        elif mode == "frontend_health_fail":
            assert "candidate.yml exec -T api " in log
            assert "candidate.yml exec -T frontend " in log

        if mode == "rollback_fail":
            assert "Rollback failed. Previous images:" in result.stderr
            assert "Previous images restored and healthy" not in result.stderr
            assert "rollback.yml exec -T api " not in log
        else:
            assert "Previous images restored and healthy" in result.stderr
            assert "rollback.yml exec -T api " in log
            assert "rollback.yml exec -T frontend " in log
