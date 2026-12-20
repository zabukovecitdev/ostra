# Near-duplicate chunks

When near-duplicate detection is enabled (the default), indexing skips a new chunk that is almost the same as a stored chunk from another file, prints the skip under that file, and may mark the file with `≈` when nothing new was stored.

## Sub-features

- `near-dup-skip` prints a skipped chunk with a similarity and the matched file.
- `near-dup-mark` marks a file with `≈` when every new chunk was a near-duplicate.
- `near-dup-summary` prints `Skipped N near-duplicate chunk…` in the run summary.

## How to get to it (user POV)

- Keep `near_duplicate_detection` true in the config (default).
- Place two near-identical text files in a configured folder and run `ostra index`.
- Read the index transcript for `~ chunk` lines and the skip summary.

## Driving it with verify-ostra

Preconditions:

- Full launch already indexed the seeded corpus once (includes `meeting-notes.md` and `meeting-copy.md`).
- `OSTRA_VERIFY_STATE` exported.
- `.cursor/skills/verify-ostra/scripts/doctor.sh --expect-indexed` exits `0`.

- **Launch index transcript.** Open `$EVIDENCE/01-index.stdout.txt` from a full launch. Expect an `≈` line for one of the meeting fixtures, a `~ chunk … similarity 1.00` line naming the other meeting file, and `Skipped 1 near-duplicate chunk in 1 document.`
- **Clean near-dup proof (optional redo).** Reset only the index data (keep config): remove `"$VERIFY_HOME/.local/share/ostra"/ostra-*.db*`, then run `.cursor/skills/verify-ostra/scripts/ostra.sh index --directory "$CORPUS"` capturing stdout to `$EVIDENCE/near-dup/index.stdout.txt`. Exit code `0`. Stdout again contains the `≈` / `~ chunk` / `Skipped` near-duplicate evidence for the meeting fixtures.
- **Status still healthy.** Run `.cursor/skills/verify-ostra/scripts/doctor.sh --expect-indexed`. Coverage may show fewer stored files than folder files when a whole file was skipped; that is expected. Doctor still requires `chunks >= 1`.
- **Proof.** Keep the index transcript that shows the skip, plus `doctor-status.json`.

## Gotchas

- Near-duplicate detection compares chunks across files, not within the same file.
- Exact copies and near copies are both skipped; nothing is stored for a skipped chunk, so each later run can print the skip again.
- If you disable detection (`near_duplicate_detection: false`), this feature cannot pass; report the config value rather than weakening the journey.
- Order of embedding can change which file stores the chunk and which prints the skip; assert on the skip event and that both meeting paths appear in the transcript, not on which path was stored.
