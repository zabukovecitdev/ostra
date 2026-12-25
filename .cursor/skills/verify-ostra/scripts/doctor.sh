#!/usr/bin/env bash
# Read-only check: is this verify-ostra sandbox worth driving?
#
# Usage:
#   OSTRA_VERIFY_STATE=/tmp/ostra-verify-.../verify.env \
#     .cursor/skills/verify-ostra/scripts/doctor.sh
#   OSTRA_VERIFY_STATE=... .cursor/skills/verify-ostra/scripts/doctor.sh --expect-indexed
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"

require_uv
require_state

EXPECT_INDEXED=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --expect-indexed) EXPECT_INDEXED=1 ;;
    -h | --help)
      sed -n '2,10p' "$0"
      exit 0
      ;;
    *)
      echo "verify-ostra doctor: unknown option: $1" >&2
      exit 2
      ;;
  esac
  shift
done

mkdir -p "${EVIDENCE}"
STATUS_JSON="${EVIDENCE}/doctor-status.json"
set +e
run_ostra status --json >"${STATUS_JSON}" 2>"${EVIDENCE}/doctor-status.stderr.txt"
STATUS_EXIT=$?
set -e
echo "exit:${STATUS_EXIT}" >"${EVIDENCE}/doctor-status.exit.txt"

if [[ "${STATUS_EXIT}" -ne 0 ]]; then
  echo "verify-ostra doctor: ostra status failed with exit ${STATUS_EXIT}" >&2
  exit 1
fi

python3 - "${STATUS_JSON}" "${VERIFY_HOME}" "${CORPUS}" "${EXPECT_INDEXED}" <<'PY'
import json, sys

path, home, corpus, expect_indexed = sys.argv[1:5]
status = json.load(open(path))

problems = []
if status.get("config_exists") is not True:
    problems.append("config_exists is not true")
config_path = str(status.get("config_path", ""))
if not config_path.startswith(home):
    problems.append(f"config_path {config_path!r} is outside sandbox home {home!r}")
if status.get("embedding_model") != "potion-multilingual-128m":
    problems.append(f"unexpected embedding_model {status.get('embedding_model')!r}")
folders = status.get("folders") or []
paths = [f.get("path") for f in folders]
if corpus not in paths:
    problems.append(f"corpus {corpus!r} missing from folders {paths!r}")
if any(not f.get("exists") for f in folders):
    problems.append("a configured folder does not exist")
if status.get("index", {}).get("error") is not None:
    problems.append(f"index error: {status['index']['error']}")

if expect_indexed == "1":
    coverage = status.get("coverage")
    if coverage is None or coverage.get("indexed", 0) < 1:
        problems.append(f"expected indexed files, coverage={coverage!r}")
    indexes = status.get("index", {}).get("indexes") or []
    if not any(i.get("chunks", 0) >= 1 for i in indexes):
        problems.append(f"expected chunks in indexes, got {indexes!r}")
    if status.get("ollama", {}).get("model") is not None:
        problems.append("default verify model should not require Ollama")

if problems:
    print("verify-ostra doctor: FAIL", file=sys.stderr)
    for problem in problems:
        print(f"  - {problem}", file=sys.stderr)
    raise SystemExit(1)

print("verify-ostra doctor: OK")
print(f"  config={config_path}")
print(f"  model={status['embedding_model']}")
print(f"  folders={paths}")
if status.get("coverage"):
    print(f"  coverage={status['coverage']}")
PY
