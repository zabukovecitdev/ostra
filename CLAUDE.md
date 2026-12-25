Run `make check` before committing. It runs ruff, mypy, complexipy and pytest, and
[tests/test_code_style.py](tests/test_code_style.py) and [tests/test_branch_name.py](tests/test_branch_name.py)
check the layout, comment and branch-name rules.

What the checks cannot judge:

- Complexity: aim for cognitive complexity ≤ 8, well below the limit of 15. Reduce it with early returns, small
  helpers and flatter control flow. `uv run complexipy --sort desc --top 10` shows the worst functions.
- Order public definitions, then private ones, each group with the most referenced first. Ties keep their order.
  Inside a class, order each group by use the same way. A definition that Python needs first (a base class, a
  decorator, a default value) still comes before what uses it.
- A branch name describes the change, not how it was made, and holds no personal names. Cursor cloud-agent
  branches use `cursor/<what-it-does>-<id>`; the check accepts that form.
