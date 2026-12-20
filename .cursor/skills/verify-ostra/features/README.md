# ostra verification map

This directory is the maintained source for verifying user-facing behavior of the **ostra** CLI. Read this index before driving the app, then use the matching feature file as the recipe.

## Baseline preconditions

- Dependencies installed: from the repo root, `uv sync` (Python 3.14).
- Launch with `.cursor/skills/verify-ostra/scripts/launch.sh` so config and data live under a disposable `HOME`.
- Export `OSTRA_VERIFY_STATE` to the `verify.env` path printed by launch.
- Run `.cursor/skills/verify-ostra/scripts/doctor.sh` (add `--expect-indexed` when the feature needs chunks).
- Never drive the developer's real `~/.config/ostra` or `~/.local/share/ostra`.
- Prefer `--json` / `--no-interactive` over the Textual search browser for scripted proofs.

## Driving conventions

- Start every recipe from the baseline state unless its preconditions say otherwise.
- Run commands through `.cursor/skills/verify-ostra/scripts/ostra.sh` so isolation stays intact.
- Treat every command as literal. Keep quoted queries and flags unchanged.
- Capture stdout, stderr, and exit code to the evidence directory named in `EVIDENCE`.
- Restore or recreate the sandbox after a mutating proof if a later feature needs a clean index. Do not remove proof artifacts during cleanup.

## Proof and skip reporting

- Capture the user action and the resulting state (JSON body, index summary line, DB file).
- CLI proof includes the command, stdout, stderr, and exit code.
- Mutation proof includes a read-only second view (`status --json` or a second `search --json`).
- Record the feature file name and entry point with every artifact.
- Report an unreachable path with the attempted command and the unmet precondition.
- Do not report a skipped entry point as verified through a different path.

## Feature entry contract

Each feature file starts with an H1 title and one paragraph describing the user-visible behavior. It then uses exactly four H2 sections in this order.

1. `Sub-features` lists short IDs with one line for each behavior.
2. `How to get to it (user POV)` lists every user entry point.
3. `Driving it with verify-ostra` starts with `Preconditions:` and uses labeled bullets that pair each user action with an exact command and observable result.
4. `Gotchas` lists traps that can waste or invalidate a verification run.

Keep implementation details out of the map. Name only user paths, stable handles, required state, commands, and observable proof.

## Features

- [Config setup](./config-setup.md) covers first-time non-interactive setup and status confirmation.
- [Index files](./index-files.md) covers embedding the fixture corpus into the model database.
- [Search chunks](./search-chunks.md) covers JSON search ranking against the indexed corpus.
- [Status overview](./status-overview.md) covers read-only `ostra status` text and JSON.
- [Near-duplicate chunks](./near-duplicate-chunks.md) covers skipping near-duplicate text during index.
