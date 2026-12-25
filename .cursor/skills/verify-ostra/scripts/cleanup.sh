#!/usr/bin/env bash
# Tear down the verify sandbox. Keeps evidence and the shared model cache.
#
# Usage:
#   OSTRA_VERIFY_STATE=/tmp/ostra-verify-.../verify.env \
#     .cursor/skills/verify-ostra/scripts/cleanup.sh
#
# ostra is a short-lived CLI: there is no long-running server to kill. This script only
# removes the sandbox directory that launch.sh created. It never kills by process name.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"

require_state

if [[ ! -d "${SANDBOX}" ]]; then
  echo "verify-ostra cleanup: sandbox already gone: ${SANDBOX}" >&2
else
  # Refuse to delete anything outside /tmp (or OSTRA_VERIFY_ROOT) that does not look like our prefix.
  case "${SANDBOX}" in
    "${OSTRA_VERIFY_ROOT}/ostra-verify-"*) ;;
    *)
      echo "verify-ostra cleanup: refusing to remove unexpected path ${SANDBOX}" >&2
      exit 2
      ;;
  esac
  rm -rf "${SANDBOX}"
  echo "verify-ostra cleanup: removed ${SANDBOX}" >&2
fi

if [[ ! -d "${EVIDENCE}" ]]; then
  echo "verify-ostra cleanup: ERROR evidence directory missing after cleanup: ${EVIDENCE}" >&2
  exit 1
fi

echo "verify-ostra cleanup: evidence preserved at ${EVIDENCE}"
ls -la "${EVIDENCE}" >&2
