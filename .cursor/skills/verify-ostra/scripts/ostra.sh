#!/usr/bin/env bash
# Run `ostra` inside the active verify sandbox (isolated HOME + shared model cache).
#
# Usage:
#   OSTRA_VERIFY_STATE=/tmp/ostra-verify-.../verify.env \
#     .cursor/skills/verify-ostra/scripts/ostra.sh status --json
#   OSTRA_VERIFY_STATE=... .cursor/skills/verify-ostra/scripts/ostra.sh search "solar planets" --json --no-interactive
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"

require_uv
require_state
run_ostra "$@"
