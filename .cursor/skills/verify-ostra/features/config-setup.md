# Config setup

Config setup writes `config.json` with the embedding model, folders, chunk settings, and database path so later `index` and `search` commands know what to process.

## Sub-features

- `config-defaults` saves settings without questions via `ostra config --defaults`.
- `config-directory` adds a folder with `--directory PATH` during defaults setup.
- `config-status` shows the new config path and folders through `ostra status --json`.

## How to get to it (user POV)

- Run `ostra config` (or `ostra init`) in a terminal for the interactive walkthrough or settings menu.
- Run `ostra config --defaults --directory PATH` for a non-interactive first save.
- Shortcuts such as `ostra config model` jump to one setting when a config with folders already exists.

## Driving it with verify-ostra

Preconditions:

- `uv sync` has been run in the repo.
- No leftover `OSTRA_*` overrides from the shell.
- Prefer a fresh launch with `--no-index` so this feature owns the setup step.

- **Non-interactive first save.** Create a config-only sandbox. Run `.cursor/skills/verify-ostra/scripts/launch.sh --no-index` and export `OSTRA_VERIFY_STATE` from the printed line. Exit code `0`. Evidence `00-config.stdout.txt` contains `Settings saved to` and a path under the sandbox home.
- **Folder recorded.** Inspect the saved file. Run `cat "$EVIDENCE/00-config.json"` (or `jq . "$VERIFY_HOME/.config/ostra/config.json"` after `source "$OSTRA_VERIFY_STATE"`). `directories` contains the sandbox `CORPUS` path and `embedding_model` is `potion-multilingual-128m`.
- **Status sees config.** Confirm with status. Run `.cursor/skills/verify-ostra/scripts/doctor.sh`. Exit code `0` and stdout contain `verify-ostra doctor: OK` with `config_exists` implied by the printed config path under the sandbox home.
- **Proof.** Keep `00-config.json`, `00-config.stdout.txt`, `00-config.exit.txt`, and `doctor-status.json` under `$EVIDENCE`.

## Gotchas

- Without a TTY, interactive `ostra config` exits and tells you to use `--defaults`; scripted proofs must use `--defaults`.
- `ostra index` / `ostra search` without a prior config print that ostra is not set up (or create defaults via `load_config` on some paths); always run config first for a clean proof.
- Environment variables with the `OSTRA_` prefix override file values at runtime but are not written into the config file by `--defaults`.
- A legacy `~/ostra/config.json` would shadow XDG config; the sandbox `HOME` avoids that.
