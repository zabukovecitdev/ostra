#!/usr/bin/env bash
# Create an isolated ostra sandbox from an empty data dir, seed the fixture corpus,
# write config with --defaults, and (by default) index so search is ready.
#
# Usage (from repo root or anywhere):
#   .cursor/skills/verify-ostra/scripts/launch.sh
#   .cursor/skills/verify-ostra/scripts/launch.sh --no-index   # config only
#
# Prints OSTRA_VERIFY_STATE=... on stdout (last line). Source that file in later steps.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"

require_uv

SKIP_INDEX=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-index) SKIP_INDEX=1 ;;
    -h | --help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *)
      echo "verify-ostra launch: unknown option: $1" >&2
      exit 2
      ;;
  esac
  shift
done

RUN_ID="$(date +%Y%m%d-%H%M%S)-$$"
SANDBOX="${OSTRA_VERIFY_ROOT}/ostra-verify-${RUN_ID}"
EVIDENCE="${OSTRA_VERIFY_ROOT}/ostra-verify-evidence/${RUN_ID}"
VERIFY_HOME="${SANDBOX}/home"
CORPUS="${SANDBOX}/corpus"
STATE_FILE="${SANDBOX}/verify.env"

mkdir -p "${VERIFY_HOME}" "${CORPUS}" "${EVIDENCE}" "${OSTRA_VERIFY_CACHE}"
cp -a "${FIXTURES_CORPUS}/." "${CORPUS}/"

{
  echo "RUN_ID=${RUN_ID}"
  echo "SANDBOX=${SANDBOX}"
  echo "EVIDENCE=${EVIDENCE}"
  echo "VERIFY_HOME=${VERIFY_HOME}"
  echo "CORPUS=${CORPUS}"
  echo "OSTRA_VERIFY_ROOT=${OSTRA_VERIFY_ROOT}"
  echo "OSTRA_VERIFY_CACHE=${OSTRA_VERIFY_CACHE}"
  echo "REPO_ROOT=${REPO_ROOT}"
} >"${STATE_FILE}"

export OSTRA_VERIFY_STATE="${STATE_FILE}"
# shellcheck disable=SC1090
source "${STATE_FILE}"

echo "verify-ostra: sandbox ${SANDBOX}" >&2
echo "verify-ostra: evidence ${EVIDENCE}" >&2
echo "verify-ostra: model cache ${OSTRA_VERIFY_CACHE}" >&2

# Reach a usable config from an empty home: no interactive prompts.
set +e
run_ostra config --defaults --directory "${CORPUS}" \
  >"${EVIDENCE}/00-config.stdout.txt" 2>"${EVIDENCE}/00-config.stderr.txt"
CONFIG_EXIT=$?
set -e
echo "exit:${CONFIG_EXIT}" >"${EVIDENCE}/00-config.exit.txt"
if [[ "${CONFIG_EXIT}" -ne 0 ]]; then
  echo "verify-ostra launch: config failed; see ${EVIDENCE}/00-config.*.txt" >&2
  exit "${CONFIG_EXIT}"
fi
cp -a "${VERIFY_HOME}/.config/ostra/config.json" "${EVIDENCE}/00-config.json"

if [[ "${SKIP_INDEX}" -eq 0 ]]; then
  # First index may download potion-multilingual-128m into OSTRA_VERIFY_CACHE (~500 MB, needs Hugging Face).
  set +e
  run_ostra index --directory "${CORPUS}" \
    >"${EVIDENCE}/01-index.stdout.txt" 2>"${EVIDENCE}/01-index.stderr.txt"
  INDEX_EXIT=$?
  set -e
  echo "exit:${INDEX_EXIT}" >"${EVIDENCE}/01-index.exit.txt"
  if [[ "${INDEX_EXIT}" -ne 0 ]]; then
    echo "verify-ostra launch: index failed; see ${EVIDENCE}/01-index.*.txt" >&2
    exit "${INDEX_EXIT}"
  fi
  # Summaries look like "Indexed 2 files." or "Indexed 3 files, 1 unchanged."
  if ! grep -qE 'Indexed [0-9]+ files?' "${EVIDENCE}/01-index.stdout.txt"; then
    echo "verify-ostra launch: index did not report Indexed N files; see ${EVIDENCE}/01-index.*.txt" >&2
    exit 1
  fi
fi


# Ready check: status JSON must name this sandbox config and at least one configured folder.
set +e
run_ostra status --json >"${EVIDENCE}/02-status-after-launch.json" 2>"${EVIDENCE}/02-status-after-launch.stderr.txt"
STATUS_EXIT=$?
set -e
echo "exit:${STATUS_EXIT}" >"${EVIDENCE}/02-status-after-launch.exit.txt"
if [[ "${STATUS_EXIT}" -ne 0 ]]; then
  echo "verify-ostra launch: status failed; see ${EVIDENCE}/02-status-after-launch.*" >&2
  exit "${STATUS_EXIT}"
fi

python3 - "${EVIDENCE}/02-status-after-launch.json" "${VERIFY_HOME}" "${CORPUS}" "${SKIP_INDEX}" <<'PY'
import json, sys

path, home, corpus, skip = sys.argv[1:5]
status = json.load(open(path))
assert status["config_exists"] is True, status
assert str(status["config_path"]).startswith(home), status["config_path"]
assert status["embedding_model"] == "potion-multilingual-128m", status["embedding_model"]
folders = [f["path"] for f in status["folders"]]
assert corpus in folders, folders
assert all(f["exists"] for f in status["folders"]), status["folders"]
if skip == "0":
    assert status["index"]["error"] is None, status["index"]
    assert status["coverage"] is not None and status["coverage"]["indexed"] >= 1, status["coverage"]
    assert any(i["chunks"] >= 1 for i in status["index"]["indexes"]), status["index"]
print("launch readiness ok", file=sys.stderr)
PY

echo "OSTRA_VERIFY_STATE=${STATE_FILE}"
