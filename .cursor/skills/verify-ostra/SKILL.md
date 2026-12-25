---
name: verify-ostra
description: "Drive ostra (local private semantic search CLI) end to end: isolated HOME sandbox, config/index/search/status via uv run ostra, JSON evidence. Use when proving ostra user-facing behavior, verifying CLI changes, or checking index/search regressions without touching the developer home config."
---

# Verify ostra

ostra is a **local CLI** (no web UI, no daemon in the current tree). Users run `ostra config`, `ostra index`, `ostra search`, and `ostra status`. The default embedding model `potion-multilingual-128m` runs in-process on CPU via FastEmbed; Ollama models are optional and not used by this skill's default recipes.

Agents drive ostra with the helpers under `.cursor/skills/verify-ostra/scripts/`. Prefer those over ad-hoc `HOME=` exports so evidence paths stay consistent.

## Interview summary

| Axis | Finding |
|---|---|
| **Surface** | CLI (`ostra`). Interactive search uses a Textual TUI in a real terminal; scripts use `--json --no-interactive`. |
| **Run** | `uv sync` once, then `ostra config --defaults --directory …` into an empty `HOME`, then `ostra index`. No ports, migrations beyond SQLite create-on-first-index, no auth. |
| **Drive** | Shell helpers wrapping `uv run ostra`. Pytest is unit-level with fakes (no HF/Ollama); do **not** treat pytest as the user-path proof. |
| **Observe** | stdout/stderr transcripts, exit codes, `status --json`, `search --json`, SQLite model DB under `~/.local/share/ostra/`. |
| **Isolate** | Yes. Set a disposable `HOME` per run (helpers do this). Two sandboxes can run side by side with different `HOME` values. Never drive the developer's real `~/.config/ostra`. |

## Launch

From the repository root (Python 3.14 via uv; `uv sync` if `.venv` is missing):

```bash
# One-time deps (already done in a prepared environment):
uv sync

# Create sandbox, seed fixtures, save config, index corpus:
STATE_LINE="$(.cursor/skills/verify-ostra/scripts/launch.sh)"
# launch prints diagnostics on stderr; last stdout line is:
# OSTRA_VERIFY_STATE=/tmp/ostra-verify-<id>/verify.env
export OSTRA_VERIFY_STATE="${STATE_LINE#OSTRA_VERIFY_STATE=}"
```

What launch does from an empty data dir:

1. Creates `/tmp/ostra-verify-<id>/` with `home/`, `corpus/` (copy of `fixtures/corpus/`), and a sibling evidence dir `/tmp/ostra-verify-evidence/<id>/`.
2. Runs `uv run ostra config --defaults --directory <corpus>` with `HOME=<sandbox>/home`.
3. Runs `uv run ostra index --directory <corpus>` (downloads `potion-multilingual-128m` into the shared cache on first use).
4. Readiness: `ostra status --json` must show `config_exists=true`, the sandbox config path, model `potion-multilingual-128m`, the corpus folder, and at least one indexed chunk.

Config-only launch (for proving setup without indexing):

```bash
STATE_LINE="$(.cursor/skills/verify-ostra/scripts/launch.sh --no-index)"
export OSTRA_VERIFY_STATE="${STATE_LINE#OSTRA_VERIFY_STATE=}"
```

Teardown is `cleanup.sh` (below). There is **no long-running server**; each `ostra` invocation is a short process.

Shared model cache (survives cleanup): `/tmp/ostra-verify-model-cache` via `XDG_CACHE_HOME`. Override with `OSTRA_VERIFY_CACHE`.

## Doctor

```bash
export OSTRA_VERIFY_STATE=/tmp/ostra-verify-<id>/verify.env
.cursor/skills/verify-ostra/scripts/doctor.sh
# After a full launch (with index), also require chunks:
.cursor/skills/verify-ostra/scripts/doctor.sh --expect-indexed
```

Doctor fails if the config is missing, points outside the sandbox home, the corpus folder is absent, the model is not the default CPU model, or (with `--expect-indexed`) coverage/chunks are empty. It writes `doctor-status.json` under the evidence dir.

## Drive

Always go through the sandbox wrapper so `HOME` stays isolated:

```bash
.cursor/skills/verify-ostra/scripts/ostra.sh status --json
.cursor/skills/verify-ostra/scripts/ostra.sh index --directory "$CORPUS"
.cursor/skills/verify-ostra/scripts/ostra.sh search "solar planets" --limit 3 --json --no-interactive
```

(`CORPUS` is set when you `source "$OSTRA_VERIFY_STATE"`.)

Mapped feature recipes live in `features/`. Default end-to-end proof for this skill:

```bash
.cursor/skills/verify-ostra/scripts/doctor.sh --expect-indexed
.cursor/skills/verify-ostra/scripts/drive-search.sh
```

Stable handles:

- Commands: `config`, `index`, `search`, `status` (and `init` alias for `config`).
- Flags: `--defaults`, `--directory PATH`, `--json`, `--no-interactive`, `--limit N`, `--all`, `--reindex`.
- Status JSON keys: `config_exists`, `config_path`, `embedding_model`, `folders[].path`, `index.indexes[].chunks`, `coverage.indexed`.
- Search JSON keys: `document_id`, `file_path`, `similarity`, `text`.

Do not use the interactive Textual browser for scripted proofs unless you intentionally attach a PTY/tmux session; default recipes stay on `--json --no-interactive`.

## Evidence

Proof artifacts go to **`/tmp/ostra-verify-evidence/<id>/`** (path also in `EVIDENCE` inside the state file). Cleanup must not delete this directory.

Minimum proof for a feature:

1. The exact command transcript (stdout, stderr, exit code file).
2. The user-visible result (`status --json` or `search --json`).
3. A side effect: config file bytes, index log showing `Indexed N files.`, or a non-empty `ostra-*.db` under the sandbox data dir.

`drive-search.sh` writes `search/results.json`, `search/results.exit.txt`, `search/model-database.db`, and asserts the top hit is `solar-system.md`.

## Cleanup

```bash
.cursor/skills/verify-ostra/scripts/cleanup.sh
```

Removes only the sandbox directory recorded in `OSTRA_VERIFY_STATE`. Does **not** kill processes by name (nothing is left running). Preserves `/tmp/ostra-verify-evidence/<id>/` and the shared model cache. After cleanup, confirm evidence still exists:

```bash
source /dev/null  # state file was inside sandbox; keep EVIDENCE path from earlier
ls "$EVIDENCE/search/results.json"
```

Before cleanup, copy `EVIDENCE=...` from the state file if you still need the path:

```bash
source "$OSTRA_VERIFY_STATE"
EVIDENCE_KEEP="$EVIDENCE"
.cursor/skills/verify-ostra/scripts/cleanup.sh
test -f "$EVIDENCE_KEEP/search/results.json"
```

## Helpers

All scripts are executable. Invoke them with a path from the repo root (or absolute path):

| Script | Invocation |
|---|---|
| Launch | `.cursor/skills/verify-ostra/scripts/launch.sh` optional `--no-index` |
| Doctor | `OSTRA_VERIFY_STATE=… .cursor/skills/verify-ostra/scripts/doctor.sh` optional `--expect-indexed` |
| Drive ostra | `OSTRA_VERIFY_STATE=… .cursor/skills/verify-ostra/scripts/ostra.sh status --json` |
| Prove search | `OSTRA_VERIFY_STATE=… .cursor/skills/verify-ostra/scripts/drive-search.sh` |
| Cleanup | `OSTRA_VERIFY_STATE=… .cursor/skills/verify-ostra/scripts/cleanup.sh` |

Shared internals: `.cursor/skills/verify-ostra/scripts/common.sh` (sourced; not run alone).

Environment knobs:

- `OSTRA_VERIFY_ROOT` — parent for sandboxes and evidence (default `/tmp`).
- `OSTRA_VERIFY_CACHE` — FastEmbed/HF cache (default `/tmp/ostra-verify-model-cache`).
- `OSTRA_VERIFY_STATE` — path to `verify.env` from launch (required by doctor/drive/cleanup).

## Feature map

See [features/README.md](features/README.md). Seeded features: config setup, indexing, search, status, near-duplicate skipping.

## Caveats

- First index on a machine needs network access to Hugging Face to download `potion-multilingual-128m` (~500 MB). Offline runs work only after that cache is warm.
- `HF_TOKEN` is optional; unauthenticated downloads work but may be rate-limited.
- Ollama-backed models (`mxbai-embed-large`, `bge-m3`) are out of scope for the default recipes; they need a reachable Ollama server and `ollama pull`.
- A legacy config at `~/ostra/config.json` would win over XDG paths; sandboxed `HOME` avoids that.
- Do not pipe `ostra` into `head`/`jq` when you need the real exit code; capture to a file first.
- Pytest under `tests/` uses fake embedders; passing unit tests does not prove Hugging Face download, SQLite-vec indexing, or real search ranking.
