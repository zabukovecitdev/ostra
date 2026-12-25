# Index files

Indexing reads configured folders, chunks supported files (`.txt`, `.md`, `.csv`, `.pdf` text layer), embeds new chunks with the selected model, and stores them in a per-model SQLite database.

## Sub-features

- `index-directory` indexes an explicit folder and adds it to the config directories list.
- `index-summary` prints `Indexed N files.` (or an up-to-date summary) when the run finishes.
- `index-database` creates `ostra-<model>.db` next to the configured database path.
- `index-idempotent` skips unchanged chunks on a second run.

## How to get to it (user POV)

- Run `ostra index` in a folder to index that folder.
- Run `ostra index --directory PATH` or `ostra index PATH` for an explicit folder.
- Run `ostra index --all` to index every configured folder.
- Run `ostra index --reindex` to embed every chunk again.

## Driving it with verify-ostra

Preconditions:

- Full launch completed: `.cursor/skills/verify-ostra/scripts/launch.sh` (indexes during launch) **or** config-only launch followed by an explicit index.
- `OSTRA_VERIFY_STATE` exported.
- Doctor passes: `.cursor/skills/verify-ostra/scripts/doctor.sh`.

- **Index the fixture corpus.** If launch used `--no-index`, index now. Run `.cursor/skills/verify-ostra/scripts/ostra.sh index --directory "$CORPUS"` after `source "$OSTRA_VERIFY_STATE"`. Exit code `0`. Stdout contains `Database ready.` and `Indexed` with a file count, plus check marks for fixture files such as `solar-system.md`.
- **Database created.** List the data dir. Run `ls -la "$VERIFY_HOME/.local/share/ostra/"`. A non-empty `ostra-potion-multilingual-128m.db` exists.
- **Coverage matches.** Re-check status. Run `.cursor/skills/verify-ostra/scripts/doctor.sh --expect-indexed`. Exit code `0`. `doctor-status.json` shows `coverage.indexed >= 1` and `index.indexes[0].chunks >= 1`. With the seeded meeting near-duplicate pair, expect about 3 indexed files of 4 in the folder (one file stores nothing because every chunk was skipped).
- **Second run is quiet.** Index again. Run `.cursor/skills/verify-ostra/scripts/ostra.sh index --directory "$CORPUS"`. Exit code `0`. Summary reports files up to date rather than re-embedding everything.
- **Proof.** Keep index stdout/stderr/exit files and `doctor-status.json` under `$EVIDENCE`. Copy or stat the model database into evidence when proving persistence.

## Gotchas

- First index downloads `potion-multilingual-128m` into the model cache (~500 MB, needs Hugging Face network). Warm `/tmp/ostra-verify-model-cache` across runs.
- Scanned or password-protected PDFs are skipped with a warning; do not treat a skipped PDF as an indexing failure unless the fixture is known to be readable text PDF.
- `ostra index` without folders and without `--all` when no directories are configured prints that no folders are configured and returns without error.
- Ctrl-C / SIGTERM finish the current file and exit 130 / 143; a stopped run is not a clean proof.
