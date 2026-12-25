#!/usr/bin/env bash
# Drive the search-chunks feature: query the indexed corpus and prove ranking + JSON side effects.
#
# Usage:
#   OSTRA_VERIFY_STATE=/tmp/ostra-verify-.../verify.env \
#     .cursor/skills/verify-ostra/scripts/drive-search.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"

require_uv
require_state

mkdir -p "${EVIDENCE}/search"
QUERY="solar planets Earth Mars"
OUT="${EVIDENCE}/search/results.json"
ERR="${EVIDENCE}/search/results.stderr.txt"
EXIT_FILE="${EVIDENCE}/search/results.exit.txt"

set +e
run_ostra search "${QUERY}" --limit 3 --json --no-interactive >"${OUT}" 2>"${ERR}"
SEARCH_EXIT=$?
set -e
echo "exit:${SEARCH_EXIT}" >"${EXIT_FILE}"

if [[ "${SEARCH_EXIT}" -ne 0 ]]; then
  echo "verify-ostra drive-search: search failed with exit ${SEARCH_EXIT}" >&2
  exit "${SEARCH_EXIT}"
fi

# Side-effect check: the model database exists and the top hit is the solar-system fixture.
DB="$(find "${VERIFY_HOME}/.local/share/ostra" -maxdepth 1 -name 'ostra-*.db' -print -quit)"
if [[ -z "${DB}" || ! -s "${DB}" ]]; then
  echo "verify-ostra drive-search: missing model database under ${VERIFY_HOME}/.local/share/ostra" >&2
  exit 1
fi
cp -a "${DB}" "${EVIDENCE}/search/model-database.db"
ls -la "${DB}" >"${EVIDENCE}/search/model-database.stat.txt"

python3 - "${OUT}" "${CORPUS}" <<'PY'
import json, sys
from pathlib import Path

out, corpus = sys.argv[1], Path(sys.argv[2])
matches = json.load(open(out))
assert isinstance(matches, list) and matches, matches
top = matches[0]
expected = str(corpus / "solar-system.md")
assert top["document_id"] == expected or top["file_path"] == expected, top
assert "planet" in top["text"].lower() or "solar" in top["text"].lower(), top["text"]
assert top["similarity"] > matches[-1]["similarity"] or len(matches) == 1, matches
# Cooking notes should not outrank solar-system for this query.
cooking = str(corpus / "cooking.md")
if any(m["document_id"] == cooking for m in matches):
    cook_sim = next(m["similarity"] for m in matches if m["document_id"] == cooking)
    assert top["similarity"] > cook_sim, matches
print(f"drive-search ok: top={top['document_id']} similarity={top['similarity']}")
PY

echo "verify-ostra drive-search: evidence under ${EVIDENCE}/search/"
