#!/usr/bin/env bash
# Shared paths and helpers for verify-ostra. Sourced by the other scripts; not run alone.
set -euo pipefail

VERIFY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(cd "${VERIFY_ROOT}/../../.." && pwd)"
FIXTURES_CORPUS="${VERIFY_ROOT}/fixtures/corpus"

# Disposable per-run state. Evidence lives outside this tree so cleanup can delete it.
OSTRA_VERIFY_ROOT="${OSTRA_VERIFY_ROOT:-/tmp}"
# Shared FastEmbed/HF model cache across runs (avoids re-downloading ~500 MB each proof).
OSTRA_VERIFY_CACHE="${OSTRA_VERIFY_CACHE:-${OSTRA_VERIFY_ROOT}/ostra-verify-model-cache}"

require_uv() {
  if ! command -v uv >/dev/null 2>&1; then
    echo "verify-ostra: uv is required. Install from https://docs.astral.sh/uv/ and retry." >&2
    exit 127
  fi
}

require_state() {
  if [[ -z "${OSTRA_VERIFY_STATE:-}" ]]; then
    echo "verify-ostra: set OSTRA_VERIFY_STATE to the path printed by launch.sh" >&2
    exit 2
  fi
  # shellcheck disable=SC1090
  source "${OSTRA_VERIFY_STATE}"
  if [[ -z "${SANDBOX:-}" || -z "${EVIDENCE:-}" || -z "${VERIFY_HOME:-}" ]]; then
    echo "verify-ostra: state file ${OSTRA_VERIFY_STATE} is incomplete" >&2
    exit 2
  fi
}

ostra_env() {
  # Isolate config + data under the sandbox home. Keep the model cache shared via XDG_CACHE_HOME.
  export HOME="${VERIFY_HOME}"
  export XDG_CACHE_HOME="${OSTRA_VERIFY_CACHE}"
  unset XDG_CONFIG_HOME XDG_DATA_HOME OSTRA_EMBEDDING_MODEL OSTRA_DIRECTORIES OSTRA_DATABASE_PATH
  unset OLLAMA_MODEL
}

run_ostra() {
  ostra_env
  (
    cd "${REPO_ROOT}"
    uv run ostra "$@"
  )
}
