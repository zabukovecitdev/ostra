# Code complexity

Keep functions simple. Both checks are configured in `pyproject.toml`:

- Cognitive complexity (complexipy), max 15 per function: `uv run complexipy`
- Cyclomatic complexity (ruff C901 / mccabe), max 10: `uv run ruff check`

When writing or changing code, run both on the touched files and keep every function under the limits.
Aim well below them (cognitive ≤ 8 is a good target). Reduce complexity with early returns, small
helper functions and flatter control flow. Do not use `# noqa` or `# complexipy: ignore` to silence them.
Show the worst offenders with `uv run complexipy --sort desc --top 10`.

# File layout and style

Every module in `src/`, `evals/` and `tests/` follows the same layout:

1. Imports. A module docstring is optional and goes before them; most modules have none, because each class and
   function explains itself in its own docstring.
2. Constants and type aliases, each explained by an attribute docstring on the line below it.
3. Public classes and functions, the most referenced first. Ties keep their order.
4. Private classes and functions (leading underscore), ordered the same way.
5. Constants that are built from functions or classes of the same module, such as `FILE_READERS` or
   `SETUP_STEPS`, go at the bottom, because Python needs those definitions first.
6. `if __name__ == "__main__":` last.

Inside a class: fields, then dunder methods (`__init__` first), then public methods, then private methods, each
group with the most used first. A definition that Python evaluates earlier (a base class, a decorator, a default
value, a dataclass default) still comes before what needs it.

- The only comments are docstrings. Explain a constant in an attribute docstring below it, a dataclass or settings
  field in the `Attributes:` section of the class docstring, and a non-obvious line in the function's docstring.
  No `#` comments, and no `# type: ignore` or `# noqa`.
- Every argument and every return value has a type. ruff's `ANN` rules and mypy's `disallow_untyped_defs` check it.
- No dict parameters. Pass a dataclass or another typed object, or explicit keyword arguments, instead of
  `dict`, `Mapping` or `**kwargs`. The one exception is a test fake that must accept the keyword arguments of the
  function it replaces, typed `**kwargs: object`.

# Branch names

Name a branch `<type>/<what-it-does>`, so that the name tells a reader what the branch changes:

- `<type>` is one of `feature`, `fix`, `refactor`, `docs`, `test` or `chore`.
- `<what-it-does>` is 2 to 5 lowercase words joined by hyphens, describing the change, not how it was made.
- No session IDs, random suffixes, dates or personal names.

Examples: `feature/pdf-indexing`, `fix/ollama-unavailable-message`, `refactor/file-layout`, `docs/branch-naming`.
