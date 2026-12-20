# Search chunks

Search embeds a query with the same model used for indexing and returns the closest stored chunks, nearest first, with similarity scores and source file paths.

## Sub-features

- `search-json` prints a JSON list of matches with full chunk text.
- `search-rank` places the semantically closest fixture ahead of unrelated fixtures.
- `search-limit` respects `--limit`.
- `search-empty-index` errors when the selected model has no index yet.
- `search-interactive` opens the Textual result browser in a real terminal (manual / PTY only).

## How to get to it (user POV)

- Run `ostra search "query"` in a terminal to browse results and open files.
- Run `ostra search "query" --json --no-interactive` for scripted output.
- Add `--limit N`, `--max-distance D`, `--full`, or `--no-binary-search` as needed.

## Driving it with verify-ostra

Preconditions:

- Full launch with index: `.cursor/skills/verify-ostra/scripts/launch.sh`.
- `OSTRA_VERIFY_STATE` exported.
- `.cursor/skills/verify-ostra/scripts/doctor.sh --expect-indexed` exits `0`.

- **JSON search hit.** Query the solar-system fixture. Run `.cursor/skills/verify-ostra/scripts/drive-search.sh`. Exit code `0`. `$EVIDENCE/search/results.json` is a non-empty JSON array whose first `document_id` ends with `solar-system.md` and whose `text` mentions the solar system or planets.
- **Ranking.** Confirm cooking notes do not outrank solar-system for query `solar planets Earth Mars`. The drive script asserts `similarity` of the top hit is higher than any `cooking.md` hit in the same response.
- **Limit.** Search with a tight limit. Run `.cursor/skills/verify-ostra/scripts/ostra.sh search "solar planets" --limit 1 --json --no-interactive`. Exit code `0`. JSON array length is `1`.
- **Side effect / store intact.** After search, `$EVIDENCE/search/model-database.db` (copied by the drive script) is non-empty and `doctor.sh --expect-indexed` still passes.
- **Proof.** Keep `search/results.json`, `search/results.stderr.txt`, `search/results.exit.txt`, and `search/model-database.stat.txt`.

## Gotchas

- Without `--json` / `--no-interactive` in a TTY, search opens the Textual browser and blocks on keyboard input.
- Searching before any index for the model exits with `Error: No index exists for the model …`.
- Do not pipe search into `head` when asserting exit codes; write to a file first.
- Binary search reranking is on by default; `--no-binary-search` changes the candidate path but should still return the same top fixture for this small corpus.
- Interactive file opening needs a desktop/`xdg-open` and is not part of the default proof.
