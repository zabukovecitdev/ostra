# Status overview

Status prints a read-only overview of the config file, folders, per-model index sizes, folder coverage, and whether Ollama is needed or reachable. It changes nothing on disk.

## Sub-features

- `status-text` prints aligned human-readable sections.
- `status-json` prints the same overview as JSON for scripts.
- `status-coverage` reports indexed / not indexed / gone counts when an index exists.
- `status-ollama-skip` notes that the default CPU model does not need Ollama.

## How to get to it (user POV)

- Run `ostra status`.
- Run `ostra status --json`.
- Optional `--model` / `--database` overrides apply for one run.

## Driving it with verify-ostra

Preconditions:

- A sandbox from launch (with or without index).
- `OSTRA_VERIFY_STATE` exported.

- **JSON overview.** Run `.cursor/skills/verify-ostra/scripts/ostra.sh status --json` and capture stdout to `$EVIDENCE/status.json`. Exit code `0`. JSON includes `config_path` under the sandbox home, `embedding_model` of `potion-multilingual-128m`, and `folders` listing `CORPUS`.
- **Doctor wrapper.** Run `.cursor/skills/verify-ostra/scripts/doctor.sh`. Exit code `0` and message `verify-ostra doctor: OK`.
- **Indexed coverage.** After indexing, run `.cursor/skills/verify-ostra/scripts/doctor.sh --expect-indexed`. `coverage.indexed >= 1` and `index.error` is `null`.
- **Ollama not required.** In the same JSON, `ollama.model` is `null` and `ollama.status` is `null` for the default model.
- **Proof.** Keep `status.json` / `doctor-status.json` and the exit code files. Diff nothing against a pre-status database mtime if you want to prove read-only behavior: the model DB mtime should be unchanged by `status` alone.

## Gotchas

- Status does not create a missing config file when you call it through the status command path that only loads when the file exists; doctor expects launch to have created the file already.
- Text output formatting can change; assert on `--json` fields, not column layout.
- Checking Ollama reachability only happens for Ollama-backed models; a down Ollama server does not fail status for `potion-multilingual-128m`.
