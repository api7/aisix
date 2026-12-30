#!/usr/bin/env bash
# One `docker login` to the registry in $1, run by .github/actions/registry-login
# through registry-retry.sh. The credentials come from the environment, because
# registry-retry.sh prints the command it retries. `read` drops whitespace
# around a pasted secret.
set -euo pipefail
read -r username <<<"$REGISTRY_USERNAME"
read -r password <<<"$REGISTRY_PASSWORD"
printf %s "$password" | docker login --username "$username" --password-stdin "$1"
